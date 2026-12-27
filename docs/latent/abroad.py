"""Does a network that learned on America only find real risks in China?

    python docs/latent/abroad.py            # 1,000 most traded Chinese stocks (all of them before 2018), 2012-2026

Same test as "one map" of identity.py: 60 risks drawn from the links of each model, then the companies cut in two;
a risk is seen again if both halves tell the same daily move over the next 126 days, more than 99 % of the pairs of
different risks. The networks never saw a Chinese price. The links are computed once and kept in results/gap/china.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.getcwd())
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "2")

from docs.latent.common import Stocks, without_market  # noqa: E402
from docs.latent.identity import beyond_luck, corr, exposures, scaled  # noqa: E402

FILE, KEPT, PAST, NEXT, RISKS = "data/panels/china.npz", "results/gap/china", 504, 126, 60
MODELS = [m for m in ("linear", "attention", "attentionlong", "attentionlong_s1", "attentionlong_s2",
                      "risks250long", "risks64linkslong", "widelong", "attentioncrowd")
          if os.path.exists(f"results/risknet/pilot/cross2010_{m if '_s' in m else m + '_s0'}/model.pt")]


def links() -> list[int]:
    """Links of every model at each date, twice a year; rows of the dates."""
    import torch
    from src.risknet.data import Market
    from src.risknet.model import fixed_kernels
    from src.risknet.train import load
    market, rows = Market(FILE, "cpu"), []
    models = {n: load(f"results/risknet/pilot/cross2010_{n if '_s' in n else n + '_s0'}/model.pt") for n in MODELS}
    for g in market.grid("2012-01-01", "2027-01-01", horizon=NEXT)[::25]:
        k = int(market.reb[g])
        rows.append(k)
        todo = [n for n in MODELS if not os.path.exists(f"{KEPT}/{n}/{k}.npy")]
        if todo:
            with torch.no_grad():
                b = market.batch(np.array([g]), [np.arange(min(1000, len(market.members(g))))])
                seen = fixed_kernels(b, ("daily", "night", "intraday"))
                for n in todo:
                    os.makedirs(f"{KEPT}/{n}", exist_ok=True)
                    np.save(f"{KEPT}/{n}/{k}.npy", models[n](b, seen=seen).C[0].half().numpy())
    return rows


def one(k: int) -> dict[str, int]:
    """Risks seen again at one date, for each model."""
    m = one.data = getattr(one, "data", None) or Stocks(FILE)  # type: ignore[attr-defined]
    s, g, out = m.held(k, 1000), np.random.default_rng(k), {"stocks": 0}
    raw = m.window(max(0, k - 1260), k + NEXT, s)
    z, cut = without_market(raw[-PAST - NEXT:], PAST), g.permutation(len(s))
    out["stocks"] = len(s)
    for name in ["pca", "pca scaled", *MODELS]:
        past = scaled(raw[:-NEXT]) if name == "pca scaled" else raw[:-NEXT]
        C = (np.corrcoef(past.T + 1e-6 * g.normal(size=past.T.shape)) if name.startswith("pca") else
             np.load(f"{KEPT}/{name}/{k}.npy").astype(np.float64))
        b = exposures(C, RISKS, True)
        a, c = (z[:, h] @ np.linalg.solve(b[h].T @ b[h] + 0.05 * (b ** 2).sum() / RISKS / 2 * np.eye(RISKS), b[h].T).T
                for h in (cut[:len(s) // 2], cut[len(s) // 2:]))
        out[name] = int((np.diag(corr(a[PAST:], c[PAST:])) > beyond_luck(a[PAST:], c[PAST:], np.arange(RISKS))).sum())
    return out


def main() -> None:
    """Averages, and differences date by date."""
    rows, m = links(), Stocks(FILE)
    with ProcessPoolExecutor(4) as pool:
        found = list(pool.map(one, rows))
    print(f"China, {len(rows)} dates, {m.dates[rows[0]]} to {m.dates[rows[-1]]}, "
          f"{found[0]['stocks']} to {found[-1]['stocks']} stocks")
    print("model | risks seen again among 60 | less PCA scaled (t) | less linear (t)")
    v = {n: np.array([f[n] for f in found], float) for n in ["pca", "pca scaled", *MODELS]}
    for n, x in v.items():
        cells = []
        for other in ("pca scaled", "linear"):
            d = x - v[other]
            cells.append("" if n == other else f"{d.mean():+.1f} ({d.mean() / d.std(ddof=1) * len(d) ** 0.5:+.1f})")
        print(f"{n} | {x.mean():.1f} | " + " | ".join(cells))
    print("KEY In China, never seen by the networks (2012-2026, half years), risks seen again among 60: "
          + ", ".join(f"{n} {x.mean():.0f}" for n, x in v.items()))


if __name__ == "__main__":
    main()
