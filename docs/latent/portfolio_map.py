"""The map of the stocks, the portfolio built on it, and the map of that portfolio, at the time and afterwards.

    python docs/latent/portfolio_map.py          # writes docs/latent/portfolio_map.png

America, three draws of 500 stocks among the 1,000 most traded, rebuilt every 63 days from 2003 to 2026, buy only, no
costs. The map: 30
risks of PCA over two years, market apart, turned so that each touches few stocks. Weights are in units of volatility.
equal      the same risk money in each stock
neutral    the found risks weigh as little as possible together (sum of the squared exposures)
even       each found risk weighs the same: what "balanced on every risk" says word for word
with market  "even", the market counted as one risk among the others
decoration "even" on the same map turned at random: same links, other names of the axes. If it does as well, the map
is not used
least      least movement of the whole, market included
Balance: number of risks that weigh (exponential of the entropy of their shares), when built, then with the moves of
the next
63 days. The market is given apart, since buying alone cannot remove it.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib
import numpy as np

sys.path.insert(0, os.getcwd())

from docs.latent.common import Stocks, baskets, risks, without_market  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PAST, STEP, RISKS, CAP = 504, 63, 30, 0.05
RULES = ("equal", "neutral", "even", "with market", "decoration", "least")
FALLS = (("2007-07-01", "2009-12-31"), ("2020-01-01", "2020-12-31"), ("2022-01-01", "2022-12-31"))


def project(v: np.ndarray) -> np.ndarray:
    """Nearest weights between 0 and CAP that add up to one."""
    low, high = v.min() - 1, v.max()
    for _ in range(40):
        mid = (low + high) / 2
        low, high = (mid, high) if np.clip(v - mid, 0, CAP).sum() > 1 else (low, mid)
    return np.clip(v - high, 0, CAP)


def shares(b: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Part of each risk in what the found risks weigh together."""
    c = (b.T @ x) ** 2
    return c / c.sum()


def count(q: np.ndarray) -> float:
    """Number of risks that weigh: exponential of the entropy."""
    return float(np.exp(-(q * np.log(q + 1e-12)).sum()))


def quadratic(b: np.ndarray, own: np.ndarray, rounds: int = 400) -> np.ndarray:
    """Least x'(bb' + own)x."""
    x = y = np.full(len(b), 1 / len(b))
    pace, t = 1 / (2.1 * (np.linalg.eigvalsh(b.T @ b)[-1] + own.max())), 1.0
    for _ in range(rounds):
        new, t0 = project(y - pace * 2 * (b @ (b.T @ y) + own * y)), t
        t = (1 + (1 + 4 * t * t) ** 0.5) / 2
        x, y = new, new + (t0 - 1) / t * (new - x)
    return x


def even(b: np.ndarray, own: np.ndarray, x: np.ndarray, rounds: int = 400, aim: np.ndarray | None = None) -> np.ndarray:
    """Shares nearest to `aim` (default: all equal, the highest entropy), starting from x."""
    aim = np.full(b.shape[1], 1 / b.shape[1]) if aim is None else aim / aim.sum()
    best, high = x, -1.0
    for i in range(rounds):
        e = b.T @ x
        c = e ** 2 + 1e-12
        q = c / c.sum()
        h = -(q * np.log(q / aim)).sum()
        if h > high:
            best, high = x, h
        slope = -(b @ (2 * e * (np.log(q / aim) + h))) / c.sum() - 2 * own * x / (own @ x ** 2) * 0.05
        x = project(x + 0.02 * (1 - 0.9 * i / rounds) * slope / (np.abs(slope).max() + 1e-12) * CAP * 4)
    return best


def draw(m: Stocks, k: int, s: np.ndarray, b: np.ndarray, x: dict[str, np.ndarray], later: np.ndarray,
         path: str = "docs/latent/portfolio_map.png", title: str = "") -> None:
    """Picture: forty stocks and their risks, then the portfolios seen on the same risks."""
    days, names, group = baskets(("industry",), "2005-01-01")
    z = without_market(m.window(k - PAST, k, s), PAST)
    move = z @ np.linalg.solve(b.T @ b, b.T).T
    g = without_market(np.nan_to_num(group[np.searchsorted(days, m.dates[k - PAST:k]).clip(max=len(days) - 1)]), PAST)
    c = np.corrcoef(move.T, g.T)[:RISKS, RISKS:]
    near, order = np.abs(c).argmax(1), np.argsort(-np.abs(c).max(1))
    sign = np.sign(c[np.arange(RISKS), near])
    label = [f"{names[near[j]][9:]} {abs(c[j, near[j]]):.0%}" for j in order]
    shown = np.argsort(-(np.abs(b) > 0.3).sum(1), kind="stable")[:40]
    shown = shown[np.argsort(np.abs(b[shown][:, order]).argmax(1))]
    fig, (up, low) = plt.subplots(2, 1, figsize=(13, 13), height_ratios=(40, 9), constrained_layout=True)
    fig.suptitle(f"{title}America, {m.dates[k]}: stocks, then portfolios, on 30 risks found without label",
                 fontsize=13)
    up.imshow((b * sign)[shown][:, order], cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
    up.set_yticks(range(40), m.ticker[s][shown], fontsize=7)
    up.set_xticks(range(RISKS), label, rotation=60, ha="right", fontsize=7)
    up.set_title("40 stocks among 500. Colour: link between the stock and the risk. Under each risk, the nearest "
                 "industry and its link: a low figure means a risk that looks like no single industry", fontsize=8)
    lines = [100 * shares(b, v)[order] for v in x.values()] + [100 * later[order]]
    text = [*x, "even, 3 months later"]
    low.imshow(np.array(lines), cmap="Greens", vmin=0, vmax=15, aspect="auto")
    for i, row in enumerate(lines):
        for j, v in enumerate(row):
            low.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 9 else "black")
    low.set_yticks(range(len(text)), text, fontsize=8)
    low.set_xticks([])
    low.set_title("Portfolios: share of each risk, in % of what the 30 risks weigh together (3.3 everywhere = even)",
                  fontsize=8)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def follow(seed: int) -> tuple[dict[str, list], np.ndarray]:
    """One draw of stocks: for each rule, what the map promised, what happened, and the daily returns."""
    m, g = Stocks(), np.random.default_rng(seed)
    first, last = m.row("2003-01-01"), len(m.dates) - STEP
    seen: dict[str, list] = {r: [] for r in RULES}
    path: dict[str, list] = {r: [] for r in RULES}
    for k in range(first, last, STEP):
        s = np.sort(g.choice(m.held(k, 1000), 500, False))
        r = m.window(k - PAST, k + STEP, s)
        vol = r[PAST - 252:PAST].std(0) + 1e-3
        z = r / (r[:PAST].std(0) + 1e-4)
        f = z[:PAST].mean(1)
        beta = z[:PAST].T @ (f - f.mean()) / PAST / f.var() * f.std()  # link with the market
        rest = without_market(r, PAST)
        b = risks(rest[:PAST], RISKS) * (1 - beta ** 2).clip(0.05)[:, None] ** 0.5
        own = (1 - beta ** 2 - (b ** 2).sum(1)).clip(0.05)
        spin = np.linalg.qr(g.standard_normal((RISKS, RISKS)))[0]
        x = {"equal": np.full(500, 1 / 500), "neutral": quadratic(b, own)}
        x["least"] = quadratic(np.hstack([beta[:, None], b]), own)
        x["with market"] = even(np.hstack([beta[:, None], b]), own, x["least"], 1500)
        x["even"], x["decoration"] = even(b, own, x["equal"]), even(b @ spin, own, x["equal"])
        move = rest @ np.linalg.solve(b.T @ b, b.T).T  # daily moves of the risks
        after = {}
        for name, v in x.items():
            now = (move[PAST:] * (b.T @ v)).var(0)
            after[name] = now / now.sum()
            weight = v / vol / (v / vol).sum()
            ahead = r[PAST:] @ weight
            total = (own * v ** 2).sum()
            c = (b.T @ v) ** 2
            whole = (beta @ v) ** 2 + c.sum() + total
            seen[name].append([100 * (beta @ v) ** 2 / whole, 100 * c.sum() / whole, count(c / c.sum()),
                               count(after[name]), 100 * after[name].max(), 1 / (weight ** 2).sum()])
            path[name].append(ahead)
        kept = k, s, b, x, after["even"]
    if seed == 0:
        k, s, b, x, later = kept
        draw(m, k, s, b, {n: x[n] for n in ("equal", "neutral", "even")}, later)
    days, row = m.dates[first:first + STEP * len(path["equal"])], {}
    for name in RULES:
        p = np.concatenate(path[name])
        level = np.cumprod(1 + p)
        fall = []
        for a, b_ in FALLS:
            part = level[(days >= np.datetime64(a)) & (days <= np.datetime64(b_))]
            fall.append(100 * (1 - part / np.maximum.accumulate(part)).max())
        row[name] = [*np.mean(seen[name], 0), 100 * p.std() * 252 ** 0.5, p.mean() / p.std() * 252 ** 0.5, *fall]
    return row, np.array([np.concatenate(path[n]) for n in RULES])


def main() -> None:
    """Follow the rules on three draws of stocks and print the means."""
    with ProcessPoolExecutor(3) as pool:
        runs = list(pool.map(follow, range(3)))
    print("rule | market % of risk | found risks % | risks that weigh, when built | next 3 months "
          "| largest risk then % | stocks that count | volatility % | return over volatility | fall 2008 | 2020 | 2022")
    key = {n: np.mean([row[n] for row, _ in runs], 0) for n in RULES}
    for name, row in key.items():
        print(name, "|", " | ".join(f"{v:.2f}" if i == 7 else f"{v:.1f}" for i, v in enumerate(row)))
    print("return over volatility of each draw: " + "; ".join(
        f"{n} " + ", ".join(f"{row[n][7]:.2f}" for row, _ in runs) for n in RULES))
    # Paired by month against equal: same volatility, mean gap in % a year and its t.
    for n in RULES[1:]:
        gap = np.mean([p[RULES.index(n)] / p[RULES.index(n)].std() - p[0] / p[0].std() for _, p in runs], 0)
        gap = gap[:len(gap) // 21 * 21].reshape(-1, 21).sum(1)
        t = gap.mean() / gap.std() * len(gap) ** 0.5
        print(f"{n} against equal, at equal volatility: t of the mean gap {t:.1f}")
    print("KEY risks that weigh when built, then after, volatility, fall of 2008: " + "; ".join(
        f"{n} {v[2]:.0f}, {v[3]:.0f}, {v[6]:.1f} %, {v[8]:.0f} %" for n, v in key.items()))


if __name__ == "__main__":
    main()
