"""G14: can tomorrow's giants be held while they are small? All American shares by month, dead ones included.

    python docs/gap/small.py            # under a minute; writes docs/gap/small.txt

Size classes: fifths by company value among the shares that can be bought: at least 0.3 million dollars traded a day in
money of 2025, less before in proportion to the wealth given by the market.
A company that disappears is paid at its last return (the file holds the loss of failures), then held in the market.
"""

import numpy as np

COST = 0.01  # to buy or sell a small company, each way


def main() -> None:
    """What became of the small, where the giants came from, three baskets."""
    with np.load("data/panels/monthly.npz") as z:
        ret, value, dollars, market, bill = (z[k] for k in ("ret", "value", "dollars", "market", "bill"))
    n_m, text = len(market), []
    market, bill = np.nan_to_num(market), np.nan_to_num(bill)  # the last month is not known yet
    # Month t: value known at the end of t; returns ret[t + 1] on follow.
    year = 1963 + np.arange(n_m) / 12
    rich = np.cumprod(1 + market) / np.prod(1 + market)

    def tradable(t: int) -> np.ndarray:
        ok = np.isfinite(value[t]) & (value[t] > 0)
        d = np.nan_to_num(np.nanmedian(np.where(np.isfinite(dollars[t - 5:t + 1]), dollars[t - 5:t + 1], np.nan), 0))
        return np.flatnonzero(ok & (d > 3e5 * rich[t]))
    np.seterr(all="ignore")
    import warnings
    warnings.simplefilter("ignore")

    def path(t: int, s: np.ndarray, months: int) -> np.ndarray:
        """Wealth of one dollar in each share, then in the market once it is gone (months + 1, shares)."""
        r = ret[t + 1:t + 1 + months, s]
        gone = ~np.isfinite(r)
        return np.vstack([np.ones(len(s)), np.cumprod(1 + np.where(gone, market[t + 1:t + 1 + months, None], r), 0)])
    # 1. Ten years after, by fifth of size.
    rows: dict[int, list] = {q: [] for q in range(5)}
    starts = list(range(12 * 5 + 5, n_m - 121, 12))
    for t in starts:
        s = tradable(t)
        if len(s) < 300:  # volumes are unknown
            continue
        rank = np.argsort(np.argsort(value[t, s])) * 5 // len(s)
        end, whole = path(t, s, 120)[-1], np.prod(1 + market[t + 1:t + 121])
        safe = np.prod(1 + bill[t + 1:t + 121])
        for q in range(5):
            e = end[rank == q]
            best = np.sort(e)[::-1]
            rows[q].append((e.mean() / whole, np.median(e) / whole, (e > whole).mean(), (e < safe).mean(),
                            (e < 0.2).mean(), (e > 10).mean(), best[:max(1, len(e) // 50)].sum() / e.sum(),
                            best[max(1, len(e) // 50):].mean() / whole))
    text.append(f"\nten years after, {len(rows[0])} starts {year[starts[0]]:.0f}-{year[starts[-1]]:.0f} | "
                "mean, market = 1 | median | beat the market | worse than bills | lose 80 % | multiply by ten | "
                "share of the final money in the best 2 % | mean without this best 2 %")
    for q, name in enumerate(("smallest fifth", "second", "third", "fourth", "largest fifth")):
        v = np.mean(rows[q], 0)
        text.append(f"{name} | {v[0]:.2f} | {v[1]:.2f} | " + " | ".join(f"{100 * x:.0f} %" for x in v[2:7])
                    + f" | {v[7]:.2f}")
    # 2. Where the 20 largest came from.
    text.append("\nthe 20 largest companies, where they were before | not yet listed | median rank then, "
                "in hundredths (100 = largest) | in the smallest half | already in the first tenth")
    for lag in (10, 20):
        got = []
        for t in range(12 * lag + 65, n_m - 1, 60):
            big = np.argsort(-np.nan_to_num(value[t]))[:20]
            old = value[t - 12 * lag]
            known, listed = np.sort(old[np.isfinite(old) & (old > 0)]), np.isfinite(old[big])
            r = 100 * np.searchsorted(known, old[big][listed]) / len(known)
            got.append((1 - listed.mean(), np.median(r), (r < 50).sum() / 20, (r >= 90).sum() / 20))
        v = np.mean(got, 0)
        text.append(f"{lag} years earlier, {len(got)} dates | {100 * v[0]:.0f} % | {v[1]:.0f} | {100 * v[2]:.0f} % | "
                    f"{100 * v[3]:.0f} %")
    # 2b. G20: the giants on their first month in the file, against every other newcomer.
    ok = np.isfinite(value) & (value > 0)
    rank, giant = np.full(value.shape, np.nan, np.float32), np.zeros(value.shape[1], bool)
    for t in range(n_m):
        s = np.flatnonzero(ok[t])
        if len(s) >= 300:
            order = np.argsort(np.argsort(value[t, s]))
            rank[t, s] = 100 * (order + 1) / len(s)
            giant[s[order >= len(s) - 20]] = True
    first_month, born = np.where(ok.any(0), ok.argmax(0), -1), np.isfinite(ret).argmax(0)
    # Left out: present from the start; months when a whole market enters (2,585 at once at the end of 1972);
    # companies whose value is known more than a year after their first return (many before 1983).
    crowd = np.bincount(born, minlength=n_m)
    new = np.flatnonzero((born >= 36) & (crowd[born] < 400) & (first_month >= 0) & (first_month - born <= 12))
    r0 = rank[first_month[new], new]
    new, r0 = new[np.isfinite(r0)], r0[np.isfinite(r0)]
    big = r0[giant[new]]
    text.append(f"\nfirst known value, companies that entered from 1966: {len(big)} became one of the 20 largest "
                f"| median rank {np.median(big):.0f} | in the largest tenth {100 * (big > 90).mean():.0f} % | "
                f"between the middle and it {100 * ((big > 50) & (big <= 90)).mean():.0f} % | "
                f"below the middle {100 * (big <= 50).mean():.0f} %")
    old = first_month[new] < n_m - 180  # fifteen years at least to grow
    text.append("the same, those with at least fifteen years to grow")
    new, r0 = new[old], r0[old]
    for name, k in (("below the middle", r0 <= 50), ("middle to the largest tenth", (r0 > 50) & (r0 <= 90)),
                    ("largest tenth", r0 > 90)):
        text.append(f"entered {name}: {k.sum()} companies, {giant[new][k].sum()} giants "
                    f"({100 * giant[new][k].mean():.2f} %)")
    # 3. Baskets followed from 1968, ten parts, one renewed every year, so that a share is kept ten years if never sold.
    first = 65
    cost = {True: 0.001, False: COST}

    def basket(kind: str) -> np.ndarray:
        """Monthly returns after costs, from month first + 120."""
        parts = []
        for t in range(first, n_m - 1, 12):
            s = tradable(t)
            if len(s) < 300:  # volumes are unknown
                continue
            v = value[t, s]
            rank = np.argsort(np.argsort(v)) / len(s)
            if kind.startswith("largest"):
                s = s[rank >= 0.9]
            else:
                s = s[(rank >= 0.2) & (rank < 0.6)]
            if "rise" in kind:
                m = np.nan_to_num(np.prod(1 + np.nan_to_num(ret[t - 11:t, s]), 0))
                s = s[m >= np.quantile(m, 0.8)]
            keep = 12 if "renewed" in kind else 120
            w = path(t, s, min(keep, n_m - 1 - t)).mean(1)
            w[1:] *= 1 - cost["largest" in kind]  # bought, then sold
            w[-1] *= 1 - cost["largest" in kind]
            parts.append((t, w))
        out = np.full(n_m, np.nan)
        for t in range(first + 120, n_m):
            live = [(w[t - a - 1], w[t - a]) for a, w in parts if 0 < t - a < len(w)]
            out[t] = sum(b for _, b in live) / sum(a for a, _ in live) - 1
        return out
    text.append("\nbaskets by months, after 1 % per trade (0.1 % for the largest) | return | volatility | Sharpe | "
                "largest fall | points a year above the market at equal volatility (t) | link with the market")
    kinds = ("largest tenth, never sold", "small, renewed each year", "small, never sold ten years",
             "small that rise, renewed each year", "small that rise, never sold ten years")
    made = {k: basket(k) for k in kinds}
    for a, b in ((1978, 2026), (1978, 2000), (2000, 2014), (2014, 2026)):
        text.append(f"{a}-{b - 1}")
        ok = (year >= a) & (year < b) & np.isfinite(made[kinds[0]])
        for name, r in ({"market": market} | made).items():
            x, m = (r - bill)[ok], (market - bill)[ok]
            gap, w = x - m * x.std() / m.std(), np.cumprod(1 + r[ok])
            text.append(f"  {name} | {100 * (w[-1] ** (12 / ok.sum()) - 1):.1f} | {100 * x.std() * 12 ** .5:.1f} | "
                        f"{x.mean() / x.std() * 12 ** .5:.2f} | {100 * (1 - w / np.maximum.accumulate(w)).max():.0f} | "
                        f"{1200 * gap.mean():+.1f} ({gap.mean() / gap.std() * len(gap) ** .5:+.1f}) | "
                        f"{np.corrcoef(x, m)[0, 1]:.2f}")
    print("\n".join(text))
    with open("docs/gap/small.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
