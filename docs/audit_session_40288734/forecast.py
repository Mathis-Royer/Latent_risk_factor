"""Re-score the frozen networks on 43 non-overlapping windows. Run from the repository root."""

import csv
from pathlib import Path

import numpy as np
import torch

from scripts.backtest_cash import load_padded
from scripts.evaluate_pretraining import Forecasts
from src.forecast_vae.cross import CrossConfig, CrossVAE, cross_batch, dense_nll
from src.forecast_vae.allocate import solve

ROOT = Path("results/fvae")
OUT = Path(__file__).parent
PANEL = "data/panels/top500.npz"


def contrast(a: np.ndarray) -> str:
    """Summarize paired losses. Bartlett HAC with a 4-quarter bandwidth and circular block sensitivity."""
    n = len(a)
    g = np.random.default_rng(42)
    idx = (g.integers(n, size=(10000, (n + 3) // 4, 1)) + np.arange(4)).reshape(10000, -1)[:, :n] % n
    lo, hi = np.quantile(a[idx].mean(1), [.025, .975])
    z = a - a.mean()
    lr = z @ z + 2 * sum((1 - lag / 5) * (z[lag:] @ z[:-lag]) for lag in range(1, 5))
    return (f"{a.mean():+.6f} t={a.mean()*np.sqrt(n)/a.std(ddof=1):+.2f} "
            f"HAC={a.sum()/np.sqrt(lr):+.2f} CI4=[{lo:+.6f},{hi:+.6f}] positive={sum(a > 0)}/{n}")


def load_model(stem: str) -> CrossVAE:
    """Load a single trained arm for a matched-seed comparison."""
    c = torch.load(ROOT / stem / "best.pt", weights_only=True, map_location="cpu")
    m = CrossVAE(CrossConfig(**c["cfg"]))
    m.load_state_dict(c["model"])
    return m.eval()


def score(c: torch.Tensor, x: torch.Tensor) -> tuple[float, float, float]:
    """Independent decomposition of mean Gaussian loss, omitting the same constant as the original."""
    n = len(c)
    chol = torch.linalg.cholesky(c.double() + 1e-6 * torch.eye(n, dtype=torch.float64))
    logdet = chol.diag().log().mean().item()
    white = torch.linalg.solve_triangular(chol, x.T.double(), upper=False)
    return logdet, .5 * white.square().mean().item(), float(white.square().mean())


@torch.no_grad()
def main() -> None:
    """Measure forecast, calibration, projected variance and dependence on future normalization."""
    torch.set_num_threads(3)
    p, length = load_padded(PANEL)
    f = Forecasts(p, str(ROOT), [0, 1, 2])
    direct = {fold: load_model(f"final/pilot_cross{fold}_direct_s0") for fold in (2014, 2016, 2018)}
    pre = [load_model(f"pre_real/pilot_cross2012_vaelocal_s{s}") for s in range(3)]
    unfilled = np.load(PANEL)["returns"]
    out = []
    for k in range(p.row("2016-01-01"), length - 62, 63):
        fold = max(y for y in direct if k >= p.row(f"{y+2}-01-01"))
        b = cross_batch(p, k, f.cfg, "cpu")
        u = p.members(k)
        obs = unfilled[k:k+63][:, u]
        clean = torch.tensor(np.isfinite(obs).all(0) & (np.abs(obs) <= .6).all(0))
        ret = torch.tensor(p.r[k:k+63][:, u]).double()
        raw = ret / b.vol
        future_scaled = raw / (raw.square().mean(0).sqrt() + 1e-3)
        m = f.matrices(k, True)
        m["direct"] = direct[fold].correlation(b, False)[0]
        m["real_only"] = torch.stack([model.correlation(b, False)[0] for model in pre]).mean(0)
        m["mix"] = (m["twin none"] + m["vaelocal none"]) / 2
        v = b.vol / b.vol.median()
        w = torch.stack([torch.ones_like(v), 1 / v,
                         solve(m["twin none"] * torch.outer(v, v), -v.log()),
                         solve(m["vaelocal none"] * torch.outer(v, v), -v.log())]).double().T
        w /= w.sum(0)
        realized = (ret @ w).square().mean(0)
        vw = w * b.vol[:, None]
        row = dict(day=str(p.dates[k]), last=str(p.dates[k+62]), fold=fold, missing=int(np.isnan(obs).sum()),
                   empty=int(np.isnan(obs).all(0).sum()), clipped=int((np.abs(obs) > .6).sum()),
                   weight_distance=float((w[:, 2] - w[:, 3]).abs().sum() / 2))
        for name in ("twin none", "vaelocal none", "vaelocal sim", "vaelocal real", "direct", "vaelocal none s0",
                     "real_only", "mix", "PCA"):
            c = m[name]
            det, quad, surprise = score(c, b.future)
            row[name] = det + quad
            if name in ("twin none", "vaelocal none", "vaelocal sim", "vaelocal real"):
                row[name + "_det"] = det
                row[name + "_ratio"] = surprise
                row[name + "_raw"] = dense_nll(c, raw).item()
                row[name + "_past_clip"] = dense_nll(c, raw.clamp(-5, 5)).item()
                row[name + "_future_uncapped"] = dense_nll(c, future_scaled).item()
                row[name + "_filtered"] = dense_nll(c[clean][:, clean], b.future[:, clean]).item()
                pred = (vw * (c.double() @ vw)).sum(0)
                for label, x in zip(("equal", "iv", "linear_w", "vae_w"), realized / pred):
                    row[name + "_" + label] = float(x - x.log() - 1)
        out.append(row)
    with (OUT / "quarters.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    data = {n: np.array([a[n] for a in out]) for n in out[0] if n not in ("day", "last")}
    t, v, s, r = "twin none", "vaelocal none", "vaelocal sim", "vaelocal real"
    print("first, last window", out[0]["day"], out[-1]["day"], out[-1]["last"])
    for n in ("missing", "empty", "clipped"):
        print(n, data[n].sum())
    for name in (t, v, s, r, "direct", v + " s0", "real_only", "mix", "PCA", "weight_distance"):
        print(name, round(data[name].mean(), 6))
    for a, b in ((t, v), (v, s), (v, r), (r, s), ("direct", v + " s0"), (t, "real_only"), (v, "mix")):
        diff = data[a] - data[b]
        print(a, "-", b, contrast(diff))
        if (a, b) in ((t, v), (v, s), (v, r), (r, s)):
            print("  lag 1 correlation", np.corrcoef(diff[1:], diff[:-1])[0, 1])
            print("  fold means", [round(float(diff[data["fold"] == fold].mean()), 6) for fold in direct])
            for suffix in ("_raw", "_past_clip", "_future_uncapped", "_filtered", "_equal", "_iv",
                           "_linear_w", "_vae_w"):
                print(" ", suffix, contrast(data[a + suffix] - data[b + suffix]))
    for n in (t, v, s, r):
        print(n, "half logdet, mean quadratic ratio", data[n+"_det"].mean(), data[n+"_ratio"].mean())


if __name__ == "__main__":
    main()
