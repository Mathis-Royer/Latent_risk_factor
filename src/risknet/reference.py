"""Check the vendor's prices against a reference: the returns of every company, dead ones included.

The reference is the monthly file of scripts/build_monthly.py, computed from the CRSP database. It serves three purposes
here: say which company is behind each price series and when, find the wrong returns, count the companies that the
files miss.
"""

import numpy as np

UNKNOWN, AGREES, REPAIRED, DOUBTFUL = 0, 1, 2, 3  # what the reference says of one month of one stock
CLOSE = 0.005  # two monthly returns are the same within half a point
FAR = 0.7  # a daily move that doubles the price or halves it


def link(own: np.ndarray, ref: np.ndarray, reach: int = 12) -> np.ndarray:
    """
    Which company of the reference is behind each stock, month by month: the one whose returns are the same.

    :param own, ref (np.ndarray): Monthly log returns (months, stocks) and (months, P)
    :param reach (int): Months looked at on each side; a symbol can change hands, a company can change number

    :return who (np.ndarray): (months, stocks), column of ref, -1 when unknown
    """
    n_m, n, p = len(own), own.shape[1], ref.shape[1]
    told = np.zeros((n_m, n), bool)  # a month says something when the price moved and the reference exists
    pairs = []
    for m in range(min(n_m, len(ref))):
        known = np.flatnonzero(np.isfinite(ref[m]))
        known = known[np.argsort(ref[m, known])]
        told[m] = np.isfinite(own[m]) & (np.abs(own[m]) > 1e-9) & (len(known) > 0)
        j = np.flatnonzero(told[m])
        a, b = (np.searchsorted(ref[m, known], own[m, j] + d) for d in (-4e-4, 4e-4))
        size = b - a
        place = np.repeat(a - np.append(0, np.cumsum(size)[:-1]), size) + np.arange(size.sum())
        pairs.append(np.stack([np.repeat(j, size) * p + known[place], np.full(size.sum(), m)]))
    key, month = np.concatenate(pairs, 1)
    order = np.argsort(key, kind="stable")
    key, month = key[order], month[order]
    cut = np.append(np.flatnonzero(np.diff(key, prepend=-1)), len(key))

    def around(x: np.ndarray) -> np.ndarray:
        s = np.pad(np.cumsum(x, 0), ((1, 0), *[(0, 0)] * (x.ndim - 1)))
        return s[np.minimum(np.arange(n_m) + reach + 1, n_m)] - s[np.maximum(np.arange(n_m) - reach, 0)]
    base, best, who = np.maximum(around(told), 1), np.zeros((n_m, n)), np.full((n_m, n), -1)
    for a, b in zip(cut[:-1], cut[1:]):
        if b - a >= 6:
            j, hit = int(key[a] // p), np.zeros(n_m)
            hit[month[a:b]] = 1
            hits = around(hit)
            share = np.where(hits >= 4, hits / base[:, j], 0)
            better = share > np.maximum(best[:, j], 0.4)
            who[better, j], best[better, j] = key[a] % p, share[better]
    return who


def reconcile(move: np.ndarray, raw: np.ndarray, month: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """
    Compare each month with the reference and repair `move` in place.

    When the vendor's own figures agree and ours do not, a correction made by rule was wrong: it is undone, except that
    a price that goes far away and comes back the next day keeps only the sum of the two moves. Otherwise the difference
    goes to the day that it explains best, provided that this makes the day more ordinary. A series that is wrong most
    of the time, or a difference that no single day explains, is only marked as doubtful: the reference has its own
    errors (it ignores what XPO distributed in November 2022).

    :param move (np.ndarray): Daily log returns (days, stocks), NaN when not traded
    :param raw (np.ndarray): The same as the vendor gives them
    :param month (np.ndarray): Month of each day (days,), 0 for the first
    :param truth (np.ndarray): Monthly log returns of the company behind each stock (months, stocks), NaN when unknown

    :return state (np.ndarray): (months, stocks), UNKNOWN, AGREES, REPAIRED or DOUBTFUL
    """
    first = np.searchsorted(month, np.arange(month[-1] + 2))
    state, gaps = np.zeros((month[-1] + 1, move.shape[1]), np.int8), np.full((month[-1] + 1, move.shape[1]), np.nan)
    for m in range(min(len(state), len(truth))):
        days, vendor = move[first[m]:first[m + 1]], raw[first[m]:first[m + 1]]
        whole = (np.isfinite(days).sum(0) >= 0.8 * len(days)) & np.isfinite(days[0])
        gap, other = (np.where(whole, truth[m] - np.nansum(x, 0), np.nan) for x in (days, vendor))
        undo = (np.abs(gap) > CLOSE) & (np.abs(other) <= CLOSE)
        days[:, undo], gaps[m] = vendor[:, undo], np.where(undo, other, gap)
        for d, j in zip(*np.nonzero(undo & (np.abs(days[:-1]) > FAR))):
            if abs(days[d, j] + days[d + 1, j]) < abs(days[d, j]) / 3:
                days[d + 1, j], days[d, j] = days[d, j] + days[d + 1, j], 0.0
    known, wrong = np.isfinite(gaps), np.abs(gaps) > CLOSE
    state[known] = AGREES
    for m, j in zip(*np.nonzero(wrong)):
        near, days, gap = slice(max(0, m - 6), m + 7), move[first[m]:first[m + 1], j], gaps[m, j]
        left = np.abs(days + gap)
        d = int(np.nanargmin(left))
        lost = wrong[near, j].sum() > 0.5 * known[near, j].sum()
        if lost or left[d] > 0.35 or (abs(gap) > 0.1 and left[d] > abs(days[d])):
            state[m, j] = DOUBTFUL
        else:
            state[m, j], days[d] = REPAIRED, days[d] + gap
    return state


def coverage(row: np.ndarray, listed: np.ndarray, last: np.ndarray, failed: np.ndarray, who: np.ndarray, start: int,
             first: int) -> np.ndarray:
    """
    Companies that the price files miss, year by year: a file without its dead flatters every risky portfolio.

    :param row, listed (np.ndarray): Month and company of every line of the reference: ordinary shares worth trading
    :param last, failed (np.ndarray): Last month of each company, and whether it had failed
    :param who (np.ndarray): Company behind each stock (months, stocks), -1 when unknown
    :param start (int): Month of the reference that is the first one of `who`
    :param first (int): Year of that month, a January

    :return table (np.ndarray): Situation in June, one row per year: year, companies, % present in the files; companies
        that stop trading within twelve months, % present; those of them that failed, % present
    """
    out = []
    for k in range(17, min(len(who), row.max() - start - 11), 12):
        here = listed[row == start + k]
        present, gone = np.isin(here, who[k]), last[here] < start + k + 12
        dead = gone & failed[here]
        out.append([first + k // 12, *(x for g in (np.ones(len(here), bool), gone, dead)
                                       for x in (g.sum(), 100 * present[g].mean() if g.any() else np.nan))])
    return np.array(out)
