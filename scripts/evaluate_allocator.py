"""Pool the judged quarters of scripts/train_allocator.py over folds and seeds.

Usage:
    python scripts/evaluate_allocator.py --runs results/fvae/alloc_dev [--tag b] [--seeds 0 1 2]

One observation per quarter (seeds averaged first). Every figure is compared with the classical solver fed with the
linear twin. Negative differences in score and volatility are improvements, positive ones in bets.
"""

import argparse
import glob
import json
import os

import numpy as np


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True)
    p.add_argument("--tag", default="")
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    a = p.parse_args()
    risk: dict[str, list[np.ndarray]] = {}
    daily: dict[str, list[np.ndarray]] = {}
    for path in sorted(glob.glob(os.path.join(a.runs, f"pilot_cross????_alloc{a.tag}_s{a.seeds[0]}.json"))):
        runs = []
        for seed in a.seeds:
            with open(path.replace(f"_s{a.seeds[0]}.json", f"_s{seed}.json")) as f:
                runs.append(json.load(f))
        for name in runs[0]["risk"]:
            risk.setdefault(name, []).append(np.mean([r["risk"][name] for r in runs], 0))
            x = np.concatenate([np.array(r["daily"][name]) for r in runs], 1)  # quarter, portfolio, day
            daily.setdefault(name, []).append(x.transpose(1, 0, 2).reshape(x.shape[1], -1))
    ref = np.concatenate(risk["classic twin"])
    print(f"{len(ref)} quarters; (t) against classic twin")
    print(f"{'':32s}{'score':>16s}{'bets':>14s}{'yearly vol':>16s}{'1st risk':>10s}{'stocks':>8s}{'wins':>6s}"
          f"{'loss':>8s}{'sharpe':>8s}")
    for name, parts in risk.items():
        x = np.concatenate(parts)

        def compare(y: np.ndarray, z: np.ndarray) -> float:
            return float((y - z).mean() / ((y - z).std(ddof=1) / len(y) ** 0.5 + 1e-12))

        vol, vol_ref = np.sqrt(252 * np.exp(x[:, 1])), np.sqrt(252 * np.exp(ref[:, 1]))
        bets, bets_ref = np.exp(x[:, 2]), np.exp(ref[:, 2])
        r = np.concatenate(daily[name], 1)
        nav = np.cumprod(1 + r, 1)
        loss = (1 - nav / np.maximum.accumulate(nav, 1)).max(1).mean()
        sharpe = (r.mean(1) / r.std(1)).mean() * 252 ** 0.5
        print(f"{name:32s}{x[:, 0].mean():9.3f} ({compare(x[:, 0], ref[:, 0]):+4.1f}){bets.mean():7.2f} "
              f"({compare(bets, bets_ref):+4.1f}){vol.mean():9.2%} ({compare(vol, vol_ref):+4.1f})"
              f"{x[:, 3].mean():10.0%}"
              f"{x[:, 4].mean():8.0f}{int((x[:, 0] < ref[:, 0]).sum()):6d}{loss:8.1%}{sharpe:8.2f}")


if __name__ == "__main__":
    main()
