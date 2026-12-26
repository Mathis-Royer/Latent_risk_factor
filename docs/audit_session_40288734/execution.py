"""Replay the released backtest, then change only the information cutoff and audit aggregate costs."""

import json
from pathlib import Path

import numpy as np
import torch

from scripts.backtest_cash import COST, HOLD, SLEEVES, Methods, bill_rate, cash_rule, compare, load_padded, sharpe
from scripts.compare_styles import load_factors
from src.forecast_vae.data import Panel

PANEL = "data/panels/top500.npz"
BASE = Path("results/fvae")


def replay(panel: Panel, methods: Methods, start: int, end: int, lag: int, missing: np.ndarray,
           ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Use prices through k-1-lag to choose positions earning close k-1 to close k. Track sleeve drift."""
    n = panel.r.shape[1]
    step = HOLD // SLEEVES
    positions: dict[str, np.ndarray] = {}
    gross: dict[str, np.ndarray] = {}
    traded: dict[str, np.ndarray] = {}
    targets: dict[str, np.ndarray] = {}
    for j, k in enumerate(range(start - step * (SLEEVES - 1), end, step)):
        u, ws = methods.weights(k - lag)
        for name, x in ws.items():
            w = np.zeros(n)
            w[u] = x
            assert np.isclose(w.sum(), 1, atol=1e-5) and w.min() >= 0 and w.max() <= .050001
            sleeve = j % SLEEVES
            book = positions.setdefault(name, np.zeros((SLEEVES, n)))
            turn = np.abs(w - book[sleeve]).sum()
            turns = traded.setdefault(name, np.zeros(end - start))
            r = gross.setdefault(name, np.zeros(end - start))
            target = targets.setdefault(name, np.zeros((end - start, n), dtype=np.float32))
            if k >= start:
                turns[k - start] = turn / SLEEVES
            for day in range(k, min(k + HOLD, end)):
                pnl = w @ panel.r[day]
                if day >= start:
                    r[day - start] += pnl / SLEEVES
                    target[day - start] += w / SLEEVES
                w = w * (1 + panel.r[day]) / (1 + pnl)
            book[sleeve] = w
    net = {name: x - COST * traded[name] for name, x in gross.items()}
    managed = {}
    rf = bill_rate("data/external", panel.dates)[start:end]
    before = .7 * panel.market[start - 63:start].astype(float)
    print("lag", lag, "name | Sharpe full, cash | staged costs vs aggregate (bp/yr) | days >1% in missing names")
    for name, x in net.items():
        managed[name], _ = cash_rule(x, rf, .08, before)
        w = targets[name]
        drift = w[:-1] * (1 + panel.r[start:end-1]) / (1 + gross[name][:-1, None])
        aggregate = np.abs(w[1:] - drift).sum(1)
        unavailable = (missing[start:end] * w).sum(1)
        print(f"{name:26} {sharpe(x-rf):+.4f} {sharpe(managed[name]-rf):+.4f} "
              f"{2520*traded[name][1:].mean():.2f} {2520*aggregate.mean():.2f} "
              f"{(unavailable > .01).sum():3} max={unavailable.max():.2%}")
    return net, managed


def main() -> None:
    """Verify every archived series and compute all three prespecified paired comparisons."""
    torch.set_num_threads(3)
    p, length = load_padded(PANEL)
    m = Methods(p, str(BASE / "final"), load_factors("data/external", p.dates))
    s = p.row("2023-01-01")
    missing = ~np.isfinite(np.load(PANEL)["returns"])
    saved = json.loads((BASE / "holdout_2023.json").read_text())
    rf = bill_rate("data/external", p.dates)[s:length]
    assert np.array_equal(saved["bill"], rf)
    assert np.array_equal(np.array(saved["dates"], dtype="datetime64[D]"), p.dates[s:length])
    print("days", length - s, "mean annual bill", rf.mean() * 252)
    for lag in (0, 1):
        net, managed = replay(p, m, s, length, lag, missing)
        if lag == 0:
            errors = {name + tag: np.max(np.abs(x - rf - saved["excess"][name + tag]))
                      for tag, data in [("", net), (" + cash", managed)] for name, x in data.items()}
            print("max absolute difference from archive across all daily series", max(errors.values()))
            print("largest difference by series", {k: round(float(x), 8) for k, x in errors.items()})
        for i, (x, y) in enumerate(((managed["linear"], net["linear"]), (managed["VAE"], managed["linear"]),
                                   (managed["linear"], net["equal weight"]), (net["VAE"], net["linear"]))):
            for block in (21, 63):
                print("test", i + 1, "block", block, np.round(compare(x - rf, y - rf, block=block), 4))


if __name__ == "__main__":
    main()
