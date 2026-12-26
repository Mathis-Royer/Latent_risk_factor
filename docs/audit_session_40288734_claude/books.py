"""Does a better forecast lower the risk of a book that follows views and hedges the rest?

    python docs/audit_session_40288734_claude/books.py FOLDER_OF_MATRICES [PANEL LEARNING_PANEL]

Each quarter, every model builds the same long-short books: dollar neutral, 200 % gross, at most 2 % per stock, held
63 days. All models get the same views and the same stock volatilities; only the correlation matrix differs. Reported:
realised risk for the same expected gain, before costs, and number of independent bets really held (exponential of the
entropy of the risk over the principal directions of the quarter, as in the audited score). Stocks frozen by a bid and
near-duplicates are left out. With the two panels: only the stocks the models never met while learning.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from shared import compare, files, read, unknown  # noqa: E402

CAP, GROSS = float(os.environ.get("CAP", 0.02)), 2.0
VIEWS = ("momentum 12-1", "reversal 1 month", "low risk", "reversal year 2")
MODELS = ("pca", "qis", "linear", "neighbours", "no_latent", "network", "network_simulated", "control")


def books(S: np.ndarray, views: np.ndarray, steps: int = 200) -> np.ndarray:
    """
    Most risk-efficient books a covariance matrix allows (accelerated projected gradient).

    :param S (np.ndarray): Forecast covariance (n, n)
    :param views (np.ndarray): Expected gains, one book per column (n, m)
    :param steps (int): Iterations

    :return w (np.ndarray): Weights (n, m), sum 0, gross GROSS
    """
    inv = np.linalg.inv(S)
    w = inv @ views
    w -= np.outer(inv.sum(1), w.sum(0) / inv.sum())
    w *= GROSS / np.abs(w).sum(0)
    aversion = (views * w).sum(0) / (w * (S @ w)).sum(0)
    size = np.linalg.eigvalsh(S)[-1]
    x = v = np.clip(w, -CAP, CAP)
    t = 1.0
    for _ in range(steps):
        g = v + (views / aversion - S @ v) / size
        low, high = g.min(0) - CAP, g.max(0) + CAP
        for _ in range(35):  # shift that brings the sum of the weights to zero
            mid = (low + high) / 2
            up = np.clip(g - mid, -CAP, CAP).sum(0) > 0
            low, high = np.where(up, mid, low), np.where(up, high, mid)
        new = np.clip(g - (low + high) / 2, -CAP, CAP)
        t_new = (1 + (1 + 4 * t * t) ** 0.5) / 2
        v, x, t = new + (t - 1) / t_new * (new - x), new, t_new
    return x * GROSS / np.abs(x).sum(0)


def usable(past: np.ndarray) -> np.ndarray:
    """Stocks still trading and not frozen by a bid, one line per company; past is one year of returns."""
    c = np.corrcoef((past - past.mean(1, keepdims=True)).T)
    copy = np.array([(c[j, :j] > 0.9).any() for j in range(len(c))])
    recent = past[-21:].std(0)
    traded = np.abs(past[-3:]).sum(0) > 0  # the audited universe is up to 20 days old and keeps companies already gone
    return np.flatnonzero((recent >= 0.35 * past.std(0)) & traded & ~copy)


def log_bets(w: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Entropy of the realised risk of each book (columns of w) over the principal directions of r (days, n)."""
    _, s, vt = np.linalg.svd(r - r.mean(0), full_matrices=False)
    c = (s[:, None] * (vt @ w)) ** 2
    q = c / c.sum(0) + 1e-15
    return -(q * np.log(q)).sum(0)


def main() -> None:
    """Command-line entry point."""
    bets: dict[str, list[float]] = {}
    risk: dict[tuple[str, str], list[np.ndarray]] = {}
    years = []
    for i, f in enumerate(files(sys.argv[1])):
        z = read(f)
        years.append(int(str(z["date"])[:4]))
        ok = usable(z["year_before"])
        if len(sys.argv) > 3:
            ok = ok[unknown(z, *sys.argv[2:4])[ok]]
        r, vol, s = z["returns"][:, ok].astype(float), z["vol"][ok].astype(float), z["scalars"][ok].astype(float)
        noise = np.random.default_rng(77 + i).normal(size=(4, len(ok))) * 0.58
        views = np.stack([s[:, 6], -s[:, 7], -s[:, 5], -s[:, 9], *noise], 1)
        views = (views - views.mean(0)) * vol[:, None]
        for m in MODELS:
            if "C_" + m not in z:
                continue
            w = books(z["C_" + m][np.ix_(ok, ok)].astype(float) * np.outer(vol, vol) + 1e-9 * np.eye(len(ok)), views)
            x = np.log(((r @ w) ** 2).mean(0) / (views * w).sum(0) ** 2)
            bets.setdefault(m, []).append(float(log_bets(w, r)[:4].mean()))
            groups = {"four known signals": x[:4].mean(), "random views": x[4:].mean(), **dict(zip(VIEWS, x[:4]))}
            for g, value in groups.items():
                risk.setdefault((g, m), []).append(value)
    out = {a: np.array(v) for a, v in risk.items()}
    year = np.array(years)

    def percent(d: np.ndarray) -> float:
        return 100 * (np.exp(d.mean() / 2) - 1)
    for g in ("four known signals", "random views", *VIEWS):
        print(f"\n{g}: realised volatility for the same expected gain, against the linear model")
        for m in MODELS:
            if (g, m) in out and m != "linear":
                d = out[g, m] - out[g, "linear"]
                print(f"  {m:20s}{percent(d):+6.1f} %  {compare(d)}")
    print("\nindependent bets held, four known signals (log difference: negative = more bets than the linear model)")
    b = {m: np.array(v) for m, v in bets.items()}
    for m, x in b.items():
        print(f"  {m:20s}{np.exp(x.mean()):5.1f}  {compare(b['linear'] - x) if m != 'linear' else ''}")
    periods = {"2016-17": year < 2018, "2018-19": (year > 2017) & (year < 2020),
               "2020-21": (year > 2019) & (year < 2022), "2022-26": year > 2021}
    if ("four known signals", "control") in out:
        print("\ncontrol against the other networks, four known signals")
        for m in ("network", "network_simulated"):
            d = out["four known signals", "control"] - out["four known signals", m]
            print(f"  {m:20s}{percent(d):+6.1f} %  {compare(d)}")
    d = out["four known signals", "network"] - out["four known signals", "linear"]
    print("\nnetwork by period:",
          {p: f"{percent(d[a]):+.1f} % ({(d[a] < 0).sum()}/{a.sum()})" for p, a in periods.items()})


if __name__ == "__main__":
    main()
