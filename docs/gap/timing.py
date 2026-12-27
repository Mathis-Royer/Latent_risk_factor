"""G25: move the share of stocks without a delay that sells low and misses rebounds? 1937-2026.

    python docs/gap/timing.py            # writes docs/gap/timing.txt

Shares are set each day from what is known the day before; a trade costs 0.05 %; shares move beyond a gap of 5 points.
Caught: log gain of the rule above bills, over that of stocks above bills, on the same days.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

from docs.gap.stage2 import YEAR, century, fading, line, run  # noqa: E402


def falls(level: np.ndarray, size: float = 0.2) -> list[tuple[int, int, int]]:
    """Peak, trough and return to the peak of each fall deeper than size."""
    out, peak, low = [], 0, 0
    for t in range(len(level)):
        if level[t] >= level[peak] or t == len(level) - 1:
            if level[low] < (1 - size) * level[peak]:
                out.append((peak, low, t))
            peak = low = t
        elif level[t] < level[low]:
            low = t
    return out


def main() -> None:
    """Clairvoyant and late, best days, rules."""
    days, stock, bill = century()
    years, text = days.astype("datetime64[Y]").astype(int) + 1970, []
    two, ok = np.column_stack([stock, bill]), years >= 1937
    level = np.cumprod(np.where(ok, 1 + stock, 1.0))  # peaks since 1937: that of 1929 would hide the fall of 1937
    all_falls = falls(level)
    text.append(f"{len(all_falls)} falls beyond 20 % since 1937: " + ", ".join(
        f"{days[a]} to {days[b]} ({100 * (level[b] / level[a] - 1):.0f} %)" for a, b, _ in all_falls))
    text.append("\nclairvoyant: out from each peak to each trough, both N days late | return | "
                "volatility | Sharpe | fall")
    for late in (0, 5, 10, 21, 42, 63, 126):
        w = np.ones(len(stock))
        for a, b, _ in all_falls:
            w[min(a + 1 + late, b + 1 + late):b + 1 + late] = 0
        r = run(np.column_stack([w, 1 - w]), two)[0][ok]
        text.append(f"{late} days late | " + " | ".join(line(r, bill[ok], stock[ok]).split(" | ")[:4]))
    text.append("stocks | " + " | ".join(line(stock[ok], bill[ok], stock[ok]).split(" | ")[:4]))
    best, worst = (np.argsort(s * np.where(ok, stock, 0))[:100] for s in (-1, 1))
    under = level / np.maximum.accumulate(level) - 1
    near = np.mean([np.abs(worst - d).min() <= 21 for d in best])
    text.append(f"\nthe 100 best days since 1937: {100 * near:.0f} % less than a month from one of the 100 worst; "
                f"{100 * (under[best - 1] < -0.1).mean():.0f} % while stocks are more than 10 % under their peak "
                f"({100 * (under[ok] < -0.1).mean():.0f} % of all days)")
    whole = {n: np.where(ok, stock, 0) for n in ("best", "worst")}
    whole["best"][best], whole["worst"][worst] = 0, 0
    text.append("a year, all days: {:.1f} %; without the 100 best: {:.1f} %; without the 100 worst: {:.1f} %".format(*(
        100 * (np.prod(1 + r) ** (YEAR / ok.sum()) - 1) for r in (np.where(ok, stock, 0), *whole.values()))))

    vol = {h: fading(stock ** 2, h) ** 0.5 * YEAR ** 0.5 for h in (5, 10, 42, 63, 252)}
    usual_risk = 0.5 * vol[10] + 0.3 * vol[42] + 0.2 * vol[252]
    rows = [x.split(",") for x in open("data/external/cboe/VIXCLS.csv", encoding="utf-8").read().split()[1:]]
    d = np.array([x[0] for x in rows], "datetime64[D]")
    v = np.array([float(x[1]) if len(x) > 1 and x[1] not in (".", "") else np.nan for x in rows]) / 100
    keep = np.isfinite(v)
    at = np.searchsorted(d[keep], days, "left") - 1  # the last close strictly before the day
    vix = np.where(at >= 0, v[keep][at.clip(0)], np.nan)

    def share(risk: np.ndarray, floor: float = 0.0) -> np.ndarray:
        """Usual risk over present risk, at most 1; usual: median of the past thirty years."""
        good = np.isfinite(risk)
        mid, last = np.full(len(risk), np.nan), np.nan
        for t in range(len(risk)):
            if t % 21 == 0 and good[max(0, t - 7560):t + 1].sum() > YEAR:
                last = np.nanmedian(risk[max(0, t - 7560):t + 1])
            mid[t] = last
        return np.nan_to_num(np.maximum(floor, np.minimum(1, mid / risk)), nan=1.0)
    rules = {"slow (half-life 63 days)": share(vol[63]), "usual (10, 42 and 252 days)": share(usual_risk),
             "fast (5 days)": share(vol[5]),
             "fast to come back (least of 5 and 63 days)": share(np.minimum(vol[5], vol[63])),
             "usual, floor of 50 %": share(usual_risk, 0.5), "VIX": share(vix)}
    x = np.log1p(stock) - np.log1p(bill)
    for a, b in ((1937, 2027), (1937, 1982), (1982, 2027), (1992, 2027)):
        s = (years >= a) & (years < b)
        inside, after = np.zeros(len(stock), bool), np.zeros(len(stock), bool)
        for p, q, _ in all_falls:
            inside[p + 1:q + 1], after[q + 1:q + 64] = True, True
        parts = {"falls": s & inside, "63 days after the trough": s & after, "the rest": s & ~inside & ~after}
        text.append(f"\n{a}-{b - 1} | stocks held | return | volatility | Sharpe | largest fall | Sharpe less that of "
                    "fixed shares of the same average, 95 % | " + " | ".join(f"caught in {n}" for n in parts)
                    + " | the same, fixed shares: " + ", ".join(parts))
        for name, w in rules.items():
            if name == "VIX" and a < 1992:
                continue
            r, kept = run(np.column_stack([w, 1 - w])[s], two[s])
            twin = run(np.tile(kept.mean(0), (s.sum(), 1)), two[s])[0]
            got = [[(np.log1p(y) - np.log1p(bill[s]))[k[s]].sum() / x[k].sum() for k in parts.values()]
                   for y in (r, twin)]
            text.append(f"{name} | {100 * kept[:, 0].mean():.0f} % | {line(r, bill[s], twin)} | "
                        + " | ".join(f"{100 * g:.0f} %" for g in got[0]) + " | "
                        + ", ".join(f"{100 * g:.0f}" for g in got[1]))
    print("\n".join(text))
    with open("docs/gap/timing.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
