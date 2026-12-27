"""Are the risks found real? Two maps drawn on two separate halves of the companies must show the same risks
afterwards.

    python docs/latent/identity.py            # models whose links are kept in results/gap, and PCA; 2010-2026

At each date the 1,000 most traded American stocks are cut in two at random. Each half gives its own map, from
its own links and its own market. A risk of the first half is paired with the risk of the second one that moved
most like it over the PAST year. It is confirmed if both still move together over the NEXT 126 days, which
neither map has seen, more than 99 % of the risks that are not paired, and than 99 % of what shifted days give.
It holds something unknown if what 49 industries, market, size, value, volatility, momentum of the year and of
the month, beta and trading leave of the two (fitted on the past two years) still moves together over these days; it is
mostly unknown if at least half of the common movement is of this kind.

"Two maps" is the severe question: would other companies have shown the same risk? But the networks read all the
stocks before the cut, PCA only its half. "One map" is fair to all: a single map of all the stocks, whose risks are
then followed through each half apart, nothing being paired. "PCA scaled" reads returns divided by their expected
volatility, as the networks do: the fair rival.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.getcwd())
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "2")

from docs.gap.common import LINKS  # noqa: E402
from docs.latent.common import Stocks, baskets, turn, without_market  # noqa: E402

PAST, NEXT, SIZES = 504, 126, (15, 30, 60, 120)
MODELS = [m for m in ("linear", "attention", "attention_s1", "attention_s2", "risks250", "attentionlong",
                      "attentionlong_s1", "attentionlong_s2", "attentionlong_mean", "risks250long", "risks64linkslong",
                      "widelong", "attentioncrowd")
          if os.path.exists(f"{LINKS}/{m}")]


def exposures(C: np.ndarray, n: int, turned: bool) -> np.ndarray:
    """Map of n risks: main movements of the links once the market of these stocks is removed."""
    beta = C.sum(1) / C.sum() ** 0.5
    s = (1 - beta ** 2).clip(0.05) ** 0.5
    size, axes = np.linalg.eigh((C - np.outer(beta, beta)) / np.outer(s, s))
    b = axes[:, -n:] * size[-n:].clip(1e-3) ** 0.5
    return b @ turn(b, 40) if turned else b


def scaled(r: np.ndarray, half: int = 21) -> np.ndarray:
    """Returns divided by the volatility expected the day before (fading, half after 21 days), as the networks read."""
    keep, seen, out = 0.5 ** (1 / half), (r[:63] ** 2).mean(0), np.empty_like(r)
    for t, x in enumerate(r):
        out[t] = x / (seen ** 0.5 + 1e-3)
        seen = keep * seen + (1 - keep) * x ** 2
    return out.clip(-5, 5)


def corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Correlations between the columns of a and of b."""
    a, b = ((x - x.mean(0)) / (x.std(0) + 1e-12) for x in (a, b))
    return a.T @ b / len(a)


def beyond_luck(a: np.ndarray, b: np.ndarray, pair: np.ndarray) -> float:
    """
    Link that two risks must exceed to be the same one: 99 % of what shifted days give, and 99 % of what two risks
    that are not paired give on the same days. Without the second, one wide movement would confirm all the risks.
    """
    shifted = np.concatenate([np.diag(corr(a, np.roll(b, d, 0))) for d in range(10, 116, 5)])
    others = np.abs(corr(a, b))[pair[:, None] != pair[None]]
    return max(np.quantile(shifted, 0.99), np.quantile(others, 0.99))


def one(k: int) -> list[tuple]:
    """Counts at one date: model, size, turned or not, confirmed, latent and confirmed, share of movement confirmed."""
    m = one.data = getattr(one, "data", None) or (Stocks(), baskets(("industry", "factor"),
                                                                    "2005-01-01"))  # type: ignore
    stocks, (days, _, group) = m
    s = stocks.held(k, 1000)
    g, out = np.random.default_rng(k), []
    cut = g.permutation(len(s))
    halves = [np.sort(cut[:len(s) // 2]), np.sort(cut[len(s) // 2:])]
    raw = stocks.window(k - 1260, k + NEXT, s)
    z = [without_market(raw[-PAST - NEXT:][:, h], PAST) for h in halves]
    at = np.searchsorted(days, stocks.dates[k - PAST:k + NEXT]).clip(max=len(days) - 1)
    clean = raw[-PAST - NEXT:]
    year, vol = clean[PAST - 252:PAST], clean[PAST - 252:PAST].std(0)
    ranks = [vol, year[:-21].sum(0), year[-21:].sum(0), corr(year, year.mean(1, keepdims=True))[:, 0] * vol,
             -np.arange(len(s))]
    styles = [clean[:, v >= np.quantile(v, 0.8)].mean(1) - clean[:, v <= np.quantile(v, 0.2)].mean(1) for v in ranks]
    known = np.column_stack([np.nan_to_num(group[at]), clean.mean(1), *styles])  # 59 columns
    for name in ["pca", "pca scaled", *MODELS]:
        if name.startswith("pca"):
            past = scaled(raw[:1260]) if "scaled" in name else raw[:1260]
            C = np.corrcoef(past.T + 1e-6 * g.normal(size=(len(s), 1260)))
        else:
            C = np.load(f"{LINKS}/{name}/{k}.npy").astype(np.float64)
        for n in SIZES:
            for turned, whole in ((True, False), (False, False), (True, True)):
                every, moves = exposures(C, n, turned) if whole else None, []
                for h, r in zip(halves, z):
                    b = exposures(C[np.ix_(h, h)], n, turned) if every is None else every[h]
                    ridge = (0.05 * (b ** 2).sum() / n if whole else 1e-6) * np.eye(n)
                    moves.append(r @ np.linalg.solve(b.T @ b + ridge, b.T).T)
                a, b_ = moves
                near = np.eye(n) if whole else corr(a[PAST - 252:PAST], b_[PAST - 252:PAST])
                pair = np.abs(near).argmax(1)
                sign = np.sign(near[np.arange(n), pair])
                after = np.diag(corr(a[PAST:], b_[PAST:][:, pair] * sign))
                real = after > beyond_luck(a[PAST:], b_[PAST:][:, pair] * sign, pair)
                # Latent: what 59 known groups leave of the two risks still moves together afterwards.
                x = np.column_stack([np.ones(PAST + NEXT), known])
                left = [v - x @ np.linalg.lstsq(x[:PAST], v[:PAST], rcond=None)[0] for v in (a, b_[:, pair] * sign)]
                rest = np.diag(corr(left[0][PAST:], left[1][PAST:]))
                named = 1 - (left[0][:PAST].var(0) / a[:PAST].var(0)) * (PAST - 1) / (PAST - x.shape[1])
                hidden = real & (rest > beyond_luck(left[0][PAST:], left[1][PAST:], pair))
                strong = len(set(pair[hidden & (rest ** 2 > 0.5 * after.clip(0) ** 2)]))
                same = len(set(pair[real]))
                kind = "one map" if whole else "two maps, axes turned" if turned else "two maps, axes as they come"
                out.append((name, n, kind, real.sum(), len(set(pair[hidden])), strong, same, after.mean(),
                            named.mean()))
    return out


def main() -> None:
    """Average over the dates."""
    stocks = Stocks()
    rows = sorted(int(f[:-4]) for f in os.listdir(f"{LINKS}/linear"))
    rows = [k for k in rows if stocks.dates[k] >= np.datetime64("2010-01-01") and k + NEXT < len(stocks.dates)][::5]
    with ProcessPoolExecutor(4) as pool:
        found = [x for part in pool.map(one, rows) for x in part]
    print(f"{len(rows)} dates, {stocks.dates[rows[0]]} to {stocks.dates[rows[-1]]}")
    print("model | risks drawn | test | confirmed | different risks | "
          "still there without the known groups | mostly unknown | mean link later | share named")
    keys = list(dict.fromkeys(x[:3] for x in found))
    table = {q: np.mean([x[3:] for x in found if x[:3] == q], 0) for q in keys}
    for q, v in table.items():
        print(f"{q[0]} | {q[1]} | {q[2]} | {v[0]:.1f} | {v[3]:.1f} | {v[1]:.1f} | {v[2]:.1f} | "
              f"{v[4]:.2f} | {v[5]:.2f}")
    lead = "; ".join(f"{m} {table[m, 60, 'two maps, axes turned'][3]:.0f} and {table[m, 60, 'one map'][3]:.0f}, "
                     f"{table[m, 60, 'one map'][1]:.0f} beyond known groups" for m in ["pca", "pca scaled", *MODELS])
    print(f"KEY Of 60 risks, different ones seen again on later days in two maps of 500 stocks each, then through the "
          f"two halves of one map of 1,000 (2010-2026): {lead}")
    # Date by date against the linear model.
    for kind in ("two maps, axes turned", "one map"):
        base = np.array([x[6] for x in found if x[:3] == ("linear", 60, kind)], float)
        for m in ["pca", "pca scaled", *MODELS[1:]]:
            d = np.array([x[6] for x in found if x[:3] == (m, 60, kind)], float) - base
            early = np.array([stocks.dates[k] < np.datetime64("2014-01-01") for k in rows])
            print(f"{kind}, 60 risks, {m} less linear: {d.mean():+.1f} "
                  f"(t {d.mean() / d.std(ddof=1) * len(d) ** .5:+.1f}); 2010-2013 {d[early].mean():+.1f}, "
                  f"2014-2026 {d[~early].mean():+.1f}; better on {(d > 0).sum()} dates of {len(d)}")


if __name__ == "__main__":
    main()
