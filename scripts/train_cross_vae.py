"""Train the cross-sectional VAE next to its control arms, and judge all on years used for neither fit nor choice.

Usage:
    python scripts/train_cross_vae.py --stage preflight --out results/fvae
    python scripts/train_cross_vae.py --stage pilot --fold 2012 --panel data/panels/old500.npz --out results/fvae

preflight  synthetic hidden sectors, partly erased by noise. The model must close MIN_CLOSED of the gap between its
           linear twin and the true matrix, on dates used for neither fit nor choice.
pilot      one fold: fit before the fold year, choose on the next two years, judge on the two after.
"""

import argparse
import json
import os
import sys
from dataclasses import replace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.train_forecast_vae import run_arm  # noqa: E402
from src.forecast_vae.cross import CrossConfig, CrossVAE, cross_batch, dense_nll, pca_correlation  # noqa: E402
from src.forecast_vae.data import Panel  # noqa: E402
from src.forecast_vae.train import TrainConfig  # noqa: E402

MIN_CLOSED = 0.2  # fixed before the first run


def sector_panel(T: int = 3600, n: int = 240, seed: int = 0) -> tuple[Panel, np.ndarray]:
    """
    Synthetic market with 24 hidden sectors of 10 stocks, redrawn every 900 days.

    Pairwise correlations are noisy; averaging over a stock's true neighbours recovers its sector. A stock keeps no
    label across redraws, so remembering names does not help.

    :param T (int): Days
    :param n (int): Stocks
    :param seed (int): Random seed

    :return panel (Panel): Synthetic panel
    :return sector (np.ndarray): Sector of each stock on each day (T, n)
    """
    g = np.random.default_rng(seed)
    blocks = [np.tile(g.permutation(np.arange(n) % (n // 10)), (900, 1)) for _ in range(T // 900)]
    sector = np.concatenate(blocks)
    shocks = g.normal(size=(T, n // 10)) * 0.006
    r = g.normal(size=(T, 1)) * 0.008 + np.take_along_axis(shocks, sector, 1) + g.normal(size=(T, n)) * 0.014
    dates = np.arange(np.datetime64("2005-01-01"), np.datetime64("2005-01-01") + T)
    reb = np.arange(504, T, 21)
    return Panel(r.astype(np.float32), dates, reb, np.tile(np.arange(n), (len(reb), 1))), sector


def true_correlation(sector: np.ndarray) -> torch.Tensor:
    """Correlation that generated the synthetic returns."""
    S = 0.008 ** 2 + 0.006 ** 2 * (sector[:, None] == sector[None]) + 0.014 ** 2 * np.eye(len(sector))
    return torch.tensor(S / S[0, 0])


def judge(panel: Panel, runs: dict[str, str], start: int, end: int, device: str) -> dict[str, list[float]]:
    """Error of each saved model on separate quarters, start <= date, targets ending before `end`."""
    models = {}
    for name, path in runs.items():
        s = torch.load(os.path.join(path, "best.pt"), map_location=device, weights_only=True)
        m = CrossVAE(CrossConfig(**s["cfg"])).to(device)
        m.load_state_dict(s["model"])
        models[name] = m.eval()
    out: dict[str, list[float]] = {"row": []}
    cfg = next(iter(models.values())).cfg
    for k in range(start, end - cfg.horizon + 1, cfg.horizon):
        b = cross_batch(panel, k, cfg, device)
        out["row"].append(k)
        out.setdefault("pca", []).append(dense_nll(pca_correlation(panel, k, cfg), b.future.cpu()).item())
        for name, m in models.items():
            with torch.no_grad():
                out.setdefault(name, []).append(dense_nll(m.correlation(b, False)[0], b.future).item())
    return out


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panel")
    p.add_argument("--out", default="results/fvae")
    p.add_argument("--stage", choices=["preflight", "pilot"], default="pilot")
    p.add_argument("--fold", type=int, default=2012, help="First year not used for fitting")
    p.add_argument("--train-start", default="2004-01-01", help="First date learned from")
    p.add_argument("--start-from", help="Folder and name of pretrained runs, e.g. out/pre_real/pilot_cross2012")
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--beta-kl", type=float, default=0.01)  # 0.1 erased the synthetic sectors
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--arms", nargs="+", default=["direct", "linlat", "vae"], help="Arms compared with the twin")
    p.add_argument("--latents", type=int, default=32, help="Latent risks available to the model")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfg = CrossConfig(dropout=a.dropout)
    tc = TrainConfig(steps=a.steps, lr=a.lr, head_lr=5e-3, beta_kl=a.beta_kl, seed=a.seed, max_hours=1.0,
                     dates_per_step=2, eval_every=max(25, a.steps // 20), eval_dates=16)
    if a.stage == "preflight":
        panel, sector = sector_panel()
        tc = replace(tc, train_start="2006-06-01", val_start="2011-01-01", test_start="2012-06-01",
                     stocks_per_date=240, eval_dates=8)
        end, base = panel.T, os.path.join(a.out, "preflight_cross")
    else:
        panel, sector = Panel.load(a.panel), None
        tc = replace(tc, train_start=a.train_start, val_start=f"{a.fold}-01-01", test_start=f"{a.fold + 2}-01-01")
        end, base = panel.row(f"{a.fold + 4}-01-01"), os.path.join(a.out, f"pilot_cross{a.fold}")
    linear, plain = replace(cfg, use_encoder=False), replace(cfg, stock_latent=False)
    # twin: linear, no latent. direct: network, no latent. linlat: linear, through the latent. vae: both.
    # vaelocal: the VAE plus the small links its latent risks leave out.
    arms = {"twin": linear, "direct": plain, "linlat": replace(linear, bottleneck=a.latents),
            "vae": replace(plain, bottleneck=a.latents),
            "vaelocal": replace(plain, bottleneck=a.latents, local_links=True)}
    arms = {arm: c for arm, c in arms.items() if arm == "twin" or arm in a.arms}
    runs = {arm: f"{base}_{arm}_s{a.seed}" for arm in arms}
    # The other arms start from the twin, so the twin gets as many steps as both together.
    run_arm(panel, linear, replace(tc, steps=2 * tc.steps), runs["twin"], a.device, None,
            f"{a.start_from}_twin_s{a.seed}/best.pt" if a.start_from else None)
    warm = os.path.join(runs["twin"], "best.pt")
    for arm in [x for x in arms if x != "twin"]:
        begin = f"{a.start_from}_{arm}_s{a.seed}/best.pt" if a.start_from else warm
        run_arm(panel, arms[arm], tc, runs[arm], a.device, None, begin)
    score = judge(panel, runs, panel.row(tc.test_start), end, a.device)
    if sector is not None:
        rows = range(panel.row(tc.test_start), end - cfg.horizon + 1, cfg.horizon)
        score["truth"] = [dense_nll(true_correlation(sector[k]), cross_batch(panel, k, cfg, "cpu").future).item()
                          for k in rows]
    with open(f"{base}_judge_s{a.seed}.json", "w") as f:
        json.dump(score, f, indent=1)
    mean = {k: float(np.mean(v)) for k, v in score.items() if k != "row"}
    print("JUDGE", json.dumps(mean), flush=True)
    for arm in [x for x in arms if x != "twin"]:
        d = np.array(score["twin"]) - np.array(score[arm])
        print(f"  {arm}: gain over twin {d.mean():+.5f}, better in {(d > 0).sum()}/{len(d)} quarters", flush=True)
    if sector is not None:
        closed = (mean["twin"] - mean["vae"]) / (mean["twin"] - mean["truth"])
        print(f"PREFLIGHT {'PASSED' if closed >= MIN_CLOSED else 'FAILED'}: {closed:.0%} of the gap closed", flush=True)
        sys.exit(0 if closed >= MIN_CLOSED else 1)


if __name__ == "__main__":
    main()
