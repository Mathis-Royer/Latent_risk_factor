"""Every ordinary share listed in America since 1963, month by month, dead ones included, with 209 published signals.

The daily files of the vendor lack most of the companies that failed, which flatters whoever buys fallen stocks. The
public library of Chen and Zimmermann (openassetpricing.com, computed from CRSP and Compustat) keeps them. It gives no
return and no company value as such; both are deduced here from signals that are made of them:

return of a month   route 1: what MomSeasonShort says eleven months later (return of the same month one year before);
                    route 2, for dead companies and the last year: the change of the sum given by Mom6m; route 3, for
                    the last month of a dead company: the change of its distance to its yearly high, approximate
company value       dollars traded divided by the share of the company that changes hands
"""

import csv
from typing import Any

import numpy as np
import pyarrow.parquet as pq

START = 1963
LEARN = 84  # first month used, January 1970
AHEAD = 11  # months between a return and the signal that gives it exactly
FAILED = 0.35  # a company that disappears under 35 % of its yearly high had failed; the others were bought
LOSS = -0.3  # what the holder of a failed company still loses when it disappears (Shumway, 1997)
FLOOR = 1e6  # dollars traded a day that make a stock tradable, in the market of 2014-2015


def month(year: Any, m: Any = 1) -> Any:
    """Row of a month, or of each month of an array."""
    return (year - START) * 12 + m - 1


def _table(path: str, columns: list[str], first: int = START) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    t = pq.read_table(path, columns=["permno", "yyyymm", *columns], filters=[("yyyymm", ">=", first * 100 + 1)])
    date = t["yyyymm"].to_numpy()
    return t["permno"].to_numpy(), month(date // 100, date % 100), [t[c].to_numpy() for c in columns]


def build(path: str, doc: str, end: int) -> dict[str, np.ndarray]:
    """
    Read the library and deduce returns, values, tradable stocks and ranked signals.

    :param path (str): signed_predictors_dl_wide.parquet
    :param doc (str): SignalDoc.csv, which says what each signal is made of
    :param end (int): Last year

    :return base (dict): Arrays saved by scripts/build_monthly.py, read by Base
    """
    n_m = month(end + 1)
    company, when, x = _table(path, ["MomSeasonShort", "Mom6m", "Mom12m", "High52", "DolVol", "VolMkt"])
    ids, col = np.unique(company, return_inverse=True)
    ok = when < n_m + AHEAD
    grid = np.full((len(x), n_m + AHEAD, len(ids)), np.nan, np.float32)
    for g, v in zip(grid, x):
        g[when[ok], col[ok]] = v[ok]
    year_ago, half_year, year, high, traded, share = grid
    log, five = (np.log1p(np.maximum(v, -0.9999)) for v in (year_ago[AHEAD:], half_year))
    route = np.isfinite(log).astype(np.int8)
    for k in range(5, n_m - 1):
        other = five[k + 1] - log[k - 4:k].sum(0)
        fill = np.isnan(log[k]) & np.isfinite(other)
        log[k, fill], route[k, fill] = other[fill], 2
    ordinary = (route > 0).any(0)  # funds and certificates of foreign shares have none
    alive = (np.isfinite(traded[:n_m]) | np.isfinite(half_year[:n_m])) & ordinary
    last = np.where(alive.any(0), n_m - 1 - alive[::-1].argmax(0), -1)
    # The last month of the file stays unknown: its return can only be read in signals that are not published yet.
    step = np.log(np.maximum(high[1:n_m - 1], 1e-6) / np.maximum(high[:n_m - 2], 1e-6))
    k, j = np.nonzero(np.isnan(log[1:-1]) & alive[1:-1] & np.isfinite(step))
    log[k + 1, j], route[k + 1, j] = step[k, j], 3

    dollars = np.exp(-traded.astype(np.float64) + 13.82)  # DolVol is minus the log of the dollars of two months before
    seen, known = np.full((n_m, len(ids)), np.nan), np.full((n_m, len(ids)), np.nan)
    seen[:], known[:] = dollars[:n_m], dollars[2:n_m + 2]
    total = np.vstack([np.zeros(len(ids)), np.nancumsum(known, 0)])
    count = np.vstack([np.zeros(len(ids)), np.isfinite(known).cumsum(0)])
    value = np.full((n_m, len(ids)), np.nan)
    value[11:] = (total[12:] - total[:-12]) / np.maximum(count[12:] - count[:-12], 1)
    value /= np.maximum(-share[:n_m], 1e-9)

    market = np.nansum(np.where(alive, seen, 0), 1)
    floor = 21 * FLOOR * np.minimum(market / market[month(2014):month(2016)].mean(), 1)
    good = alive & (seen > floor[:, None]) & np.isfinite(year[:n_m]) & np.isfinite(value)
    good[:LEARN] = False
    names = [c for c in pq.ParquetFile(path).schema_arrow.names if c not in ("permno", "yyyymm")]
    with open(doc, newline="", encoding="utf-8") as f:
        about = {r["Acronym"]: r for r in csv.DictReader(f)}
    rows, stocks = np.nonzero(good)
    failed = (last >= 0) & (last < n_m - 1) & (high[last, np.arange(len(ids))] < FAILED)
    return dict(permno=ids, ret=np.expm1(log), route=route, value=value.astype(np.float32), last=last, failed=failed,
                dollars=(seen / 21).astype(np.float32), row=rows.astype(np.int16), stock=stocks.astype(np.int32),
                signals=_ranks(path, names, good, ids), names=np.array(names),
                kind=np.array([about[c]["Cat.Data"] if c in about else "" for c in names]),
                published=np.array([int(about[c]["Year"]) if c in about else 0 for c in names]))


def _ranks(path: str, names: list[str], good: np.ndarray, ids: np.ndarray, at_once: int = 12) -> np.ndarray:
    """Rank of each signal among the tradable stocks of the month, from -127 to 127; unknown = the middle."""
    place = np.full(good.shape, -1, np.int32)
    place[good] = np.arange(good.sum())
    start = np.append(0, np.cumsum(good.sum(1)))
    out = np.zeros((start[-1], len(names)), np.int8)
    for a in range(0, len(names), at_once):
        company, when, x = _table(path, names[a:a + at_once], START + LEARN // 12)
        ok = when < len(good)
        spot = place[when[ok], np.searchsorted(ids, company[ok])]
        for i, v in enumerate(x):
            column = np.full(start[-1], np.nan, np.float32)
            column[spot[spot >= 0]] = v[ok][spot >= 0]
            for s in map(slice, start[LEARN:-1], start[LEARN + 1:]):
                f = np.isfinite(column[s])
                if f.sum() > 30:
                    _, tie, n = np.unique(column[s][f], return_inverse=True, return_counts=True)
                    middle = (np.cumsum(n) - n / 2) / f.sum()
                    out[s, a + i][f] = np.round((middle[tie] * 2 - 1) * 127)
    return out


class Base:
    """The file written by scripts/build_monthly.py."""

    def __init__(self, path: str) -> None:
        """
        :param path (str): Monthly file
        """
        with np.load(path) as z:
            self.permno, ret, self.value, self.dollars = z["permno"], z["ret"], z["value"], z["dollars"]
            self.last, self.failed, self.stock, self.signals = z["last"], z["failed"], z["stock"], z["signals"]
            self.names, self.kind, self.published = z["names"], z["kind"], z["published"]
            self.bill, self.market, row = z["bill"], z["market"], z["row"]
        self.n_months, self.n_stocks = ret.shape
        self.start = np.searchsorted(row, np.arange(self.n_months + 1))
        # What is earned between the end of a month and the end of the next one.
        self.next = np.zeros_like(ret)
        self.next[:-1] = np.nan_to_num(ret[1:])
        gone = np.flatnonzero((self.last >= 0) & (self.last < self.n_months - 1))
        self.next[self.last[gone], gone] = np.where(self.failed[gone], LOSS, 0)
        self.next_bill = np.append(self.bill[1:], 0)

    def rows(self, k: int) -> slice:
        """Lines of the tradable stocks of a month."""
        return slice(self.start[k], self.start[k + 1])

    def weights(self, k: int, power: float = 1.0) -> np.ndarray:
        """Share of each tradable stock, in proportion to its company value to this power (1 = the index)."""
        w = self.value[k, self.stock[self.rows(k)]].astype(np.float64) ** power
        return w / w.sum()

    def target(self) -> np.ndarray:
        """Coming return of every line, minus the mean of its month, cut at 50 %."""
        out = np.zeros(len(self.stock), np.float32)
        for k in range(LEARN, self.n_months - 1):
            y = self.next[k, self.stock[self.rows(k)]]
            out[self.rows(k)] = np.clip(y - y.mean(), -0.5, 0.5) if len(y) else y
        return out
