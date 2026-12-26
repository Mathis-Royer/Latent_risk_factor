"""Same question as books.py for a fund that cannot sell short: long only, judged against the equal-weight index.

    python docs/audit_session_40288734_claude/index_fund.py FOLDER_OF_MATRICES [PART PARTS OUT.npz]   (then: show OUT*)

At most 3 % per stock, same views for all. The linear model first builds funds with a forecast gap to the index of 4 % a
year; every other model must then reach the same expected gain. Reported: realised gap for the same expected gain.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from books import usable  # noqa: E402
from shared import compare, files, read  # noqa: E402

CAP, GAP = 0.03, 0.04
MODELS = ("linear", "pca", "qis", "neighbours", "no_latent", "network", "network_simulated", "control")


def funds(S: np.ndarray, views: np.ndarray, aversion: np.ndarray, steps: int) -> np.ndarray:
    """Weights minus index weights, one fund per column: between -1/n and CAP - 1/n, sum 0."""
    n, size = len(S), np.linalg.eigvalsh(S)[-1]
    low_w, high_w = -1 / n, CAP - 1 / n
    x = v = np.zeros_like(views)
    t = 1.0
    for _ in range(steps):
        g = v + (views / aversion - S @ v) / size
        low, high = g.min(0) - high_w, g.max(0) - low_w
        for _ in range(35):
            mid = (low + high) / 2
            up = np.clip(g - mid, low_w, high_w).sum(0) > 0
            low, high = np.where(up, mid, low), np.where(up, high, mid)
        new = np.clip(g - (low + high) / 2, low_w, high_w)
        t_new = (1 + (1 + 4 * t * t) ** 0.5) / 2
        v, x, t = new + (t - 1) / t_new * (new - x), new, t_new
    return x


def main() -> None:
    """Command-line entry point."""
    if sys.argv[1] == "show":
        parts = [np.load(p) for p in sys.argv[2:]]
        order = np.argsort(np.concatenate([p["row"] for p in parts]))
        out = {m: np.concatenate([p[m] for p in parts])[order] for m in parts[0].files if m != "row"}
        for m in out:
            if m != "linear":
                d = out[m] - out["linear"]
                print(f"  {m:20s}{100 * (np.exp(d.mean() / 2) - 1):+6.1f} %  {compare(d)}")
        return
    part, parts_n = (int(a) for a in sys.argv[2:4]) if len(sys.argv) > 3 else (0, 1)
    row, result = [], {}
    for i, f in enumerate(files(sys.argv[1])):
        if i % parts_n != part:
            continue
        row.append(i)
        z = read(f)
        ok = usable(z["year_before"])
        r, vol, s = z["returns"][:, ok].astype(float), z["vol"][ok].astype(float), z["scalars"][ok].astype(float)
        views = np.stack([s[:, 6], -s[:, 7], -s[:, 5], -s[:, 9]], 1)
        views = (views - views.mean(0)) * vol[:, None]
        goal, first = np.zeros(4), np.full(4, 40.0)
        for m in MODELS:
            if "C_" + m not in z:
                continue
            S = z["C_" + m][np.ix_(ok, ok)].astype(float) * np.outer(vol, vol)
            aversion = first.copy()
            for _ in range(13):  # search of the aversion that gives the wanted gap (linear) or expected gain (others)
                x = funds(S, views, aversion, 50)
                if m == "linear":
                    aversion *= ((252 * (x * (S @ x)).sum(0)) ** 0.5 / GAP) ** 1.2
                else:
                    aversion *= ((views * x).sum(0) / goal) ** 1.5
            x = funds(S, views, aversion, 200)
            if m == "linear":
                goal, first = (views * x).sum(0), aversion
            gap = np.log(((r @ x) ** 2).mean(0) / (views * x).sum(0) ** 2)
            result.setdefault(m, []).append(float(gap.mean()))
    np.savez(sys.argv[4], row=row, **{m: np.array(v) for m, v in result.items()})  # type: ignore[arg-type]


if __name__ == "__main__":
    main()
