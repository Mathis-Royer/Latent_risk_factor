"""Learn portfolios end to end, starting from the correlation models, and judge them on years used for nothing else.

Usage:
    python scripts/train_allocator.py --fold 2010 --panel data/panels/partial500.npz --out results/fvae/alloc_dev

Forecast models (twin, vaelocal) are trained first unless already present in --out. Then:
lin   linear covariance, volatility and holding cost, trained on the realised score of the portfolio
net   the same with the whole network
free  network that builds the weights itself, without any formula
The judge compares them with the same forecasts put into the classical solver, and swaps their parts one by one.
"""

import argparse
import json
import os
import sys
import time
from dataclasses import asdict, replace
from typing import Any

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train_forecast_vae import run_arm  # noqa: E402
from src.forecast_vae.allocate import Allocator, AllocBatch, alloc_batch, alloc_loss, risk_split, solve  # noqa: E402
from src.forecast_vae.cross import CrossConfig, CrossVAE, pca_correlation  # noqa: E402
from src.forecast_vae.data import Panel  # noqa: E402
from src.forecast_vae.train import TrainConfig, split_rows  # noqa: E402

KEYS = ("score", "log_var", "log_bets", "nll", "vol_error")


def half(panel: Panel, k: int, seed: int) -> np.ndarray:
    """A random half of the universe at row k."""
    u = panel.members(k)
    return np.sort(np.random.default_rng([k, seed]).permutation(u)[: len(u) // 2])


def fit(panel: Panel, cfg: CrossConfig, free: bool, tc: TrainConfig, start: str, out: str, device: str,
        help_weight: float) -> None:
    """Train one allocator; keeps the best checkpoint on the choice years, the untrained start included."""
    if os.path.exists(os.path.join(out, "done")):
        return
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(tc.seed)
    rng = np.random.default_rng(tc.seed)
    model = Allocator(cfg, free).to(device)
    model.base.load_state_dict(torch.load(start, map_location=device, weights_only=True)["model"])
    base = {id(p) for p in model.base.parameters()}
    opt = torch.optim.AdamW([{"params": list(model.base.parameters()), "lr": tc.lr},
                             {"params": [p for p in model.parameters() if id(p) not in base], "lr": tc.head_lr}],
                            weight_decay=tc.weight_decay)
    peak = [g["lr"] for g in opt.param_groups]
    rows, val_rows = split_rows(panel, cfg, tc)
    val = [alloc_batch(panel, int(k), cfg, device, half(panel, int(k), 0)) for k in val_rows]
    seen = [alloc_batch(panel, int(k), cfg, device, half(panel, int(k), 0))
            for k in np.linspace(rows[0], rows[-1], 16).astype(int)]

    def measure(batches: list[AllocBatch]) -> dict[str, float]:
        model.eval()
        with torch.no_grad():
            t = [alloc_loss(model, b) for b in batches]
        return {key: float(np.mean([float(x[key]) for x in t])) for key in KEYS}

    best, begin = float("inf"), time.time()
    for step in range(tc.steps + 1):
        if step % tc.eval_every == 0 or step == tc.steps:
            v, f = measure(val), measure(seen)
            better = v["score"] < best
            if better:
                best = v["score"]
                torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "free": free, "step": step},
                           os.path.join(out, "best.pt"))
            row: dict[str, Any] = {"step": step, "val_nll": v["score"], "train_nll": f["score"], "kl_dim": [0.0],
                                   "val": v, "train": f, "best": better, "seconds": time.time() - begin,
                                   "alpha": float(model.log_alpha.detach().exp())}
            with open(os.path.join(out, "history.jsonl"), "a") as fh:
                fh.write(json.dumps(row) + "\n")
            print(f"{os.path.basename(out)} {step:4d} new {v['score']:.4f} (bets {np.exp(v['log_bets']):.2f}, "
                  f"var {v['log_var']:.3f}) seen {f['score']:.4f} {row['seconds']:.0f}s {'best' if better else ''}",
                  flush=True)
        if step == tc.steps:
            break
        for g, p in zip(opt.param_groups, peak):
            g["lr"] = p * min(1.0, (step + 1) / 20) * (1 - 0.9 * step / tc.steps)
        model.train()
        opt.zero_grad()
        for k in rng.choice(rows, tc.dates_per_step, replace=False):
            u = panel.members(int(k))
            u = np.sort(rng.choice(u, min(tc.stocks_per_date, len(u)), replace=False))
            (alloc_loss(model, alloc_batch(panel, int(k), cfg, device, u), help_weight)["loss"]
             / tc.dates_per_step).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    open(os.path.join(out, "done"), "w").close()


def load_allocator(path: str, device: str) -> Allocator:
    """Read a saved allocator."""
    s = torch.load(path, map_location=device, weights_only=True)
    m = Allocator(CrossConfig(**s["cfg"]), s["free"]).to(device)
    m.load_state_dict(s["model"])
    return m.eval()


def portfolios(panel: Panel, k: int, u: np.ndarray, b: AllocBatch, forecasts: dict[str, CrossVAE],
               learned: dict[str, Allocator]) -> dict[str, torch.Tensor]:
    """Weights of every method on the same stocks, including the learned ones with one part at a time."""
    vol, n = b.known.vol, len(u)

    def classic(C: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor | float = 1.0,
                cost: torch.Tensor | None = None) -> torch.Tensor:
        rel = v / v.median()
        return solve(C * torch.outer(rel, rel), -rel.log(), alpha, cost)

    w = {"equal weight": torch.full((n,), 1 / n, device=vol.device), "inverse vol": (1 / vol) / (1 / vol).sum()}
    C = {name: m.correlation(b.known, False)[0] for name, m in forecasts.items()}
    C["mix"] = 0.5 * (C["twin"] + C["vaelocal"])
    C["pca"] = pca_correlation(panel, k, next(iter(forecasts.values())).cfg, stocks=u).float().to(vol.device)
    C["same link for all"] = 0.3 + 0.7 * torch.eye(n, device=vol.device)
    w.update({f"classic {name}": classic(c, vol) for name, c in C.items()})
    w["minimum variance twin"] = classic(C["twin"], vol, 0.0)
    for name, m in learned.items():
        o = m(b.known)
        w[name] = o["w"]
        if name in ("lin", "net"):
            w[f"{name}: its volatility only"] = classic(C["twin"], o["vol"])
            w[f"{name}: its links only"] = classic(o["C"], vol)
            w[f"{name}: without holding cost"] = classic(o["C"], o["vol"], m.log_alpha.exp())
    return w


def judge(panel: Panel, forecasts: dict[str, CrossVAE], learned: dict[str, Allocator], start: int, end: int,
          device: str, groups: int = 5) -> dict[str, Any]:
    """Realised risk of every method on separate quarters, on several random halves of the universe."""
    cfg = next(iter(forecasts.values())).cfg
    out: dict[str, Any] = {"row": list(range(start, end - cfg.horizon + 1, cfg.horizon)), "risk": {}, "daily": {}}
    with torch.no_grad():
        for k in out["row"]:
            risk: dict[str, list[list[float]]] = {}
            daily: dict[str, list[list[float]]] = {}
            for g in range(groups):
                u = half(panel, k, 1 + g)
                b = alloc_batch(panel, k, cfg, device, u)
                for name, w in portfolios(panel, k, u, b, forecasts, learned).items():
                    lv, lb = risk_split(w, b.lam, b.vec)
                    first = float(b.lam[0] * (b.vec[:, 0] @ w) ** 2 / lv.exp())
                    risk.setdefault(name, []).append([float(lv - lb), float(lv), float(lb), first,
                                                      float(1 / (w ** 2).sum())])
                    daily.setdefault(name, []).append((b.returns @ w).tolist())
            for name in risk:
                out["risk"].setdefault(name, []).append(np.mean(risk[name], 0).tolist())
                out["daily"].setdefault(name, []).append(daily[name])
    return out


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panel", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fold", type=int, required=True, help="First year not used for fitting")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--forecast-steps", type=int, default=1500)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--head-lr", type=float, default=2e-3)
    p.add_argument("--dates", type=int, default=4)
    p.add_argument("--help-weight", type=float, default=1.0)
    p.add_argument("--arms", nargs="+", default=["lin", "net", "free"])
    p.add_argument("--tag", default="", help="Added to the names of the allocators, to compare settings")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--fit-device", default="cpu", help="The allocators are small: a processor is faster")
    a = p.parse_args()
    panel = Panel.load(a.panel)
    tc = TrainConfig(train_start="2004-01-01", val_start=f"{a.fold}-01-01", test_start=f"{a.fold + 2}-01-01",
                     steps=a.forecast_steps, lr=1e-3, head_lr=5e-3, beta_kl=0.01, seed=a.seed, max_hours=1.0,
                     dates_per_step=2, eval_every=max(25, a.forecast_steps // 20), eval_dates=16)
    linear = CrossConfig(use_encoder=False)
    net = CrossConfig(stock_latent=False, bottleneck=20, local_links=True)
    base = os.path.join(a.out, f"pilot_cross{a.fold}")
    paths = {arm: f"{base}_{arm}_s{a.seed}" for arm in ("twin", "vaelocal")}
    run_arm(panel, linear, replace(tc, steps=2 * tc.steps), paths["twin"], a.device, None)
    warm = os.path.join(paths["twin"], "best.pt")
    run_arm(panel, net, tc, paths["vaelocal"], a.device, None, warm)
    forecasts = {}
    for arm, path in paths.items():
        s = torch.load(os.path.join(path, "best.pt"), map_location=a.fit_device, weights_only=True)
        forecasts[arm] = CrossVAE(CrossConfig(**s["cfg"])).to(a.fit_device).eval()
        forecasts[arm].load_state_dict(s["model"])
    fit_tc = replace(tc, steps=a.steps, lr=a.lr, head_lr=a.head_lr, dates_per_step=a.dates, stocks_per_date=250,
                     eval_every=max(5, a.steps // 16), eval_dates=24)
    learned = {}
    for arm in a.arms:
        out = f"{base}_{arm}{a.tag}_s{a.seed}"
        start = os.path.join(paths["twin" if arm == "lin" else "vaelocal"], "best.pt")
        fit(panel, linear if arm == "lin" else net, arm == "free", fit_tc, start, out, a.fit_device, a.help_weight)
        learned[arm] = load_allocator(os.path.join(out, "best.pt"), a.fit_device)
    score = judge(panel, forecasts, learned, panel.row(tc.test_start), panel.row(f"{a.fold + 4}-01-01"), a.fit_device)
    with open(f"{base}_alloc{a.tag}_s{a.seed}.json", "w") as f:
        json.dump(score, f)
    ref = np.array(score["risk"]["classic twin"])
    for name, x in score["risk"].items():
        d = np.array(x)[:, 0] - ref[:, 0]
        print(f"  {name:32s} score vs classic twin {d.mean():+.4f}, better in {(d < 0).sum()}/{len(d)}", flush=True)


if __name__ == "__main__":
    main()
