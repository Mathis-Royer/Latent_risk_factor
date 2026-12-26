"""The index less its common risks, 1973-2025, every company that disappeared included.

    python docs/gap/century.py                # results/gap/century.npz and docs/gap/century.txt

Monthly file, 500 largest companies, links of the last 60 months seen through 10 hidden risks (the settings of
the balance study, none searched), 5 % at most, a third of the way each month, costs paid. Same portfolios as
tilt.py.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path[:0] = [os.getcwd(), os.path.join(os.getcwd(), "docs/balance")]
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "2")

from docs.gap.common import capped, solve  # noqa: E402
from src.returns.monthly import LEARN, Base, month  # noqa: E402
from study import FALLS, FIRST, HIDDEN, LARGE, LEAST, PAST, SPEED, figures, follow, principal  # noqa: E402

PULLS = (0, 0.5, 1, 2, 4, 8)


def weigh(job: tuple) -> dict[str, np.ndarray]:
    """Portfolios of one month."""
    r, index = job
    b, rest = principal(r, HIDDEN)
    S = b @ b.T + np.diag(rest.var(0) + 1e-6)
    market = S @ index / (index @ S @ index) ** 0.5
    out, inside = {}, S - np.outer(market, market)
    for kind, base in (("whole", S), ("common", inside)):
        for pull in PULLS:
            out[f"{kind}, pull {pull}"] = solve(1e3 * (base + pull * S), 1e3 * pull * (S @ index), 0.05,
                                                capped(index, 0.05))
    return out


def main() -> None:
    """Accounts and table."""
    base = Base("data/panels/monthly.npz")
    end = base.n_months - 2
    ret = np.vstack([np.zeros((1, base.n_stocks), np.float32), base.next[:-1]])
    traded, jobs, who, olds, sizes = np.isfinite(base.value), [], [], [], []
    for k in range(FIRST, end):
        s = np.arange(base.start[k], base.start[k + 1])
        j = base.stock[s[np.argsort(-base.value[k, base.stock[s]])[:LARGE]]]
        months = np.arange(max(LEARN + 1, k + 1 - PAST), k + 1)
        known = traded[months - 1][:, j]
        old = known.sum(0) >= min(LEAST, len(months) - 2)
        r = np.where(known, np.clip(ret[months][:, j], -0.6, 0.6), np.nan)[:, old]
        r = np.nan_to_num(r - np.nanmean(r, 0)) / np.maximum(known[:, old].mean(0), 0.3) ** 0.5
        size = base.value[k, j].astype(float)
        jobs.append((r, size[old] / size[old].sum()))
        who.append(j)
        olds.append(old)
        sizes.append(size / size.sum())
    with ProcessPoolExecutor(4) as pool:
        made = list(pool.map(weigh, jobs, chunksize=8))
    asked: dict[str, list] = {"index": sizes, "equal parts": [np.full(len(j), 1 / len(j)) for j in who]}
    for old, table in zip(olds, made):
        for n, w in table.items():
            full = np.zeros(len(old))
            full[old] = w
            asked.setdefault(n, []).append(full)
    done = {n: follow(base, w, who, 1.0 if n == "index" else SPEED) for n, w in asked.items()}
    bill, m = base.next_bill[FIRST:end], done["index"]["ret"]
    np.savez_compressed("results/gap/century.npz", bill=bill, first=FIRST, **{n: o["ret"] for n, o in done.items()})
    text = []
    for y0, y1 in ((1973, 2026), (1973, 1994), (1994, 2014), (2014, 2026)):
        part = slice(month(y0) - 1 - FIRST, min(month(y1) - 1, end) - FIRST)
        text.append(f"\n{y0}-{y1 - 1} | return | volatility | Sharpe | worst fall | "
                    f"index and bills at the same volatility, fall | "
                    "share of rises | share of falls | gain at equal volatility (t) | bets | stocks | traded | costs")
        text += [f"{n} | {figures(o, m, bill, part)}" for n, o in done.items()]
    text.append("\nfalls | " + " | ".join(FALLS))
    spans = [slice(month(*x) - 1 - FIRST, month(*y) - FIRST) for x, y in FALLS.values()]
    text += [f"{n} | " + " | ".join(f"{100 * (np.prod(1 + o['ret'][s]) - 1):.0f}" for s in spans) for n,
             o in done.items()]
    print("\n".join(text))
    with open("docs/gap/century.txt", "w") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
