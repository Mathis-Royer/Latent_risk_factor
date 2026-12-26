"""Train the arms of the forecast-VAE experiment, one after the other, on any machine (Colab included).

Usage:
    python scripts/train_forecast_vae.py --panel panel.npz --out results/fvae --stage preflight
    python scripts/train_forecast_vae.py --panel panel.npz --out results/fvae --stage pilot
    python scripts/train_forecast_vae.py --panel panel.npz --out results/fvae --stage full

Stages, each a gate for the next one:
    preflight  synthetic data with a known hidden pattern: the VAE must find it, or the code or the size is wrong
    pilot      one seed, small budget: linear twin, then VAE and untrained VAE; gives time per step
    full       three seeds, full budget
"""

import argparse
import json
import os
import sys
from dataclasses import replace

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.forecast_vae.cross import CrossConfig  # noqa: E402
from src.forecast_vae.data import Panel  # noqa: E402
from src.forecast_vae.model import ForecastVAEConfig  # noqa: E402
from src.forecast_vae.monitor import MonitorConfig  # noqa: E402
from src.forecast_vae.train import TrainConfig, train  # noqa: E402


# Runs that found the planted pattern gained 0.055 or more over the twin, stuck runs 0.03 or less.
PREFLIGHT_GAIN = 0.05


def planted_panel(T: int = 2600, n_val: int = 160, n_train: int = 160, seed: int = 0,
                  val_start: str = "2013-01-01") -> Panel:
    """
    Synthetic market where the exposure to a hidden factor is only visible in the shape of the price path.

    The volatility of each stock oscillates at its own speed, and that speed sets its exposure through a
    non-monotonic function. The scalar features do not carry it, so the linear twin cannot use it. The stocks of
    the validation period never appear in training: remembering names does not help. They stay the same whatever
    n_train is, so scores can be compared.

    :param T (int): Days
    :param n_val (int): Stocks of the validation period
    :param n_train (int): Stocks of the training period
    :param seed (int): Random seed
    :param val_start (str): Date from which the validation stocks are used

    :return panel (Panel): Synthetic panel
    """
    g = np.random.default_rng([seed, 0])
    market, hidden = g.normal(size=(T, 1)) * 0.008, g.normal(size=(T, 1)) * 0.012
    blocks = []
    for i, n in enumerate((n_val, n_train)):
        g = np.random.default_rng([seed, i + 1])
        speed = g.uniform(0, 1, n)
        phase = np.arange(T)[:, None] / (10 + 50 * speed) + g.uniform(0, 1, n)
        vol = 0.010 * np.exp(0.9 * np.sin(2 * np.pi * phase))
        blocks.append(market + hidden * np.cos(3 * np.pi * speed) + g.normal(size=(T, n)) * vol)
    dates = np.arange(np.datetime64("2008-01-01"), np.datetime64("2008-01-01") + T)
    reb = np.arange(504, T, 21)
    late = dates[reb] >= np.datetime64(val_start)
    universe = np.full((len(reb), max(n_val, n_train)), -1)
    universe[late, :n_val] = np.arange(n_val)
    universe[~late, :n_train] = n_val + np.arange(n_train)
    return Panel(np.hstack(blocks).astype(np.float32), dates, reb, universe)


def run_arm(panel: Panel, cfg: ForecastVAEConfig | CrossConfig, tc: TrainConfig, out: str, device: str,
            reference: list[tuple[float, float]] | None, start_from: str | None = None) -> dict:
    """Train one arm unless it is already finished, and return its status."""
    path = os.path.join(out, "status.json")
    if os.path.exists(path):
        with open(path) as f:
            status = json.load(f)
        if status["finished"]:
            print(f"{out}: already finished ({status['reason']})", flush=True)
            return status
    print(f"=== {out}", flush=True)
    # A model that starts as its twin may take a while to improve on it.
    rules = MonitorConfig(min_gain=-1.0) if start_from else MonitorConfig()
    return train(panel, cfg, tc, out, device, rules, reference, start_from)


def learning_curve(run: str) -> list[tuple[float, float]]:
    """(progress, best validation NLL so far) of a finished run."""
    with open(os.path.join(run, "history.jsonl")) as f:
        rows = [json.loads(x) for x in f]
    with open(os.path.join(run, "status.json")) as f:
        steps = json.load(f)["train"]["steps"]
    best = np.minimum.accumulate([r["val_nll"] for r in rows])
    return [(r["step"] / steps, float(b)) for r, b in zip(rows, best)]


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panel")
    p.add_argument("--out", default="results/fvae")
    p.add_argument("--stage", choices=["preflight", "pilot", "full"], default="pilot")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--names", type=int, default=640, help="Training stocks of the preflight")
    p.add_argument("--seed", type=int, default=0, help="First seed")
    p.add_argument("--beta-kl", type=float, default=TrainConfig.beta_kl)
    p.add_argument("--lr", type=float, default=TrainConfig.lr)
    p.add_argument("--n-pca", type=int, default=0, help="0 = pure VAE factors; 10 = hybrid with PCA factors")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfg = ForecastVAEConfig(width=a.width, dropout=a.dropout, n_pca=a.n_pca)
    if a.stage == "preflight":
        panel = planted_panel(n_train=a.names)
        cfg = replace(cfg, horizon=21, n_factors=3, n_latent=8)
        tc = TrainConfig(train_start="2008-01-01", val_start="2013-01-01", test_start="2015-01-01",
                         steps=a.steps or 1200, eval_every=50, eval_dates=12, stocks_per_date=160, max_hours=0.5)
        seeds = [a.seed]
    else:
        panel = Panel.load(a.panel)
        steps = a.steps or (2000 if a.stage == "pilot" else 6000)
        tc = TrainConfig(steps=steps, eval_every=100 if a.stage == "pilot" else 150,
                         max_hours=1.5 if a.stage == "pilot" else 6.0)
        seeds = [a.seed] if a.stage == "pilot" else [a.seed, a.seed + 1, a.seed + 2]
    tc = replace(tc, beta_kl=a.beta_kl, lr=a.lr)
    summary = {}
    for seed in seeds:
        t = replace(tc, seed=seed)
        base = os.path.join(a.out, f"{a.stage}_pca{a.n_pca}")
        twin = run_arm(panel, replace(cfg, use_encoder=False), t, f"{base}_twin_s{seed}", a.device, None)
        ref = twin["best_nll"]
        vae = run_arm(panel, cfg, t, f"{base}_vae_s{seed}", a.device, learning_curve(f"{base}_twin_s{seed}"))
        blank = run_arm(panel, replace(cfg, freeze_encoder=True), t, f"{base}_untrained_s{seed}", a.device, None)
        summary[seed] = {"pca": twin["pca_nll"], "twin": ref, "vae": vae["best_nll"], "untrained": blank["best_nll"],
                         "vae_reason": vae["reason"], "vae_seconds_per_step": vae["seconds_per_step"]}
        with open(os.path.join(a.out, f"summary_{a.stage}_pca{a.n_pca}.json"), "w") as f:
            json.dump(summary, f, indent=1)
        if a.stage == "preflight":
            ok = vae["best_nll"] < ref - PREFLIGHT_GAIN
            print("PREFLIGHT", "PASSED" if ok else "FAILED: do not train on real data", flush=True)
            sys.exit(0 if ok else 1)
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
