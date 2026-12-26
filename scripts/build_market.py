"""Build the market file, the one data file that every study reads: every stock, every day, from the raw Tiingo files.

Usage:
    python scripts/build_market.py --output data/panels/market.npz

Everything ever found out about the data is applied here and written in the file itself (REMEMBERED below, and the text
of data/findings.md): a study cannot forget it. Needs the monthly file (scripts/build_monthly.py), where dead companies
are kept, as a reference.

Unlike the merged file, nothing is removed for its price: a stock that falls under 1 dollar keeps its returns, and one
that later merges its shares keeps its past (both removals hid losses). The list of stocks that may be held is renewed
every 5 days from earlier rows only. A stock is on it when it
- traded on 95 % of the last 504 days and on each of the last 5, at least MIN_DOLLARS a day (median of 63 days);
- is as volatile as a stock: 30 % of the median volatility at least (listed bonds, bond funds and shells are not);
- does not move against the market, as an inverse fund does;
- still moves: a stock whose usual daily move falls under 20 % of last year's is waiting for an agreed takeover;
- is not a second share class of a more traded line (correlation above 0.95), nor the same company under another symbol.
Funds, notes and preferred shares that Tiingo files as stocks are left out (data/not_companies.txt). The large moves
that are errors of the vendor count as zero (misread), then every monthly return is compared with the reference and
repaired when it is wrong; last come the corrections made by hand (data/corrections.txt).

REMEMBERED, next to the prices:
- months, company: number of the company in the CRSP database, month by month (0 = unknown: foreign, fund, partnership);
- value: what the company is worth at the end of each month, in dollars, for the known ones;
- checked: what the reference says of each month of each stock (UNKNOWN, AGREES, REPAIRED, DOUBTFUL);
- fixes: row, column, return of the vendor, return kept, for every day that was changed;
- left_out: instruments refused, with the reason;
- coverage: for each year, the companies of America that are missing from this file, dead ones first;
- findings: the text of data/findings.md.
"""

import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.build_panel import TEST_SYMBOL  # noqa: E402
from src.returns.monthly import START  # noqa: E402
from src.risknet.reference import coverage, link, reconcile  # noqa: E402

RAW, META = "data/tiingo_v2/tiingo_raw", "data/tiingo_v2/tiingo_meta/ticker_to_permno.json"
NOT_COMPANIES, CORRECTIONS, FINDINGS = "data/not_companies.txt", "data/corrections.txt", "data/findings.md"
REFERENCE = "data/panels/monthly.npz"
COLUMNS = ["date", "close", "volume", "adjClose", "adjOpen", "adjHigh", "adjLow", "adjVolume", "splitFactor"]
FIRST_DAY, HISTORY, REFRESH, MIN_DOLLARS = np.datetime64("1995-01-01"), 504, 5, 1e6


def misread(price: np.ndarray, quote: np.ndarray, shares: np.ndarray) -> np.ndarray:
    """
    Rows whose move, beyond +50 % or -33 %, is an error of the vendor and not a gain or a loss.

    Two signs. The adjusted price jumps and the quoted one does not: a split or a distribution was counted twice or on
    the wrong day, and the opposite jump, when there is one within 15 days, is the other half of the same error. Or the
    price more than doubles, or loses 60 %, while few shares change hands: another security under the same symbol,
    shares merged without a word, a new company after a bankruptcy.

    :param price (np.ndarray): Closes adjusted for splits and distributions
    :param quote (np.ndarray): Daily growth of the quoted price, splits undone (the first value is not read)
    :param shares (np.ndarray): Shares traded, splits undone

    :return wrong (np.ndarray): True on the rows to ignore
    """
    move, wrong = np.diff(np.log(price), prepend=np.log(price[0])), np.zeros(len(price), bool)
    for i in np.flatnonzero(np.abs(move) > np.log(1.5)):
        usual, gap = np.median(shares[max(0, i - 63):i]), move[i] - np.log(quote[i])
        if abs(gap) > 0.2:
            near = np.arange(max(1, i - 15), min(len(price), i + 16))
            other = near[np.abs(move[near] + gap).argmin()]
            wrong[i], wrong[other] = True, wrong[other] or abs(move[other] + gap) < 0.35
        elif (move[i] > np.log(2) and shares[i] < usual) or (move[i] < np.log(0.4) and shares[i] < usual / 4):
            wrong[i] = True
    return wrong


def read_file(path: str) -> tuple[str, dict[str, np.ndarray]]:
    """One stock: days, close-to-close and overnight returns, variance of the day from its range, dollars traded."""
    t = pq.read_table(path, columns=COLUMNS)
    day = np.array(t["date"].to_pylist(), dtype="datetime64[D]")
    order = np.unique(day, return_index=True)[1]
    c, o, h, low, raw, vol, shares, split = (t[x].to_numpy().astype(float)[order] for x in (
        "adjClose", "adjOpen", "adjHigh", "adjLow", "close", "volume", "adjVolume", "splitFactor"))
    ok = (c > 0) & (o > 0) & (h > 0) & (low > 0) & (raw > 0) & (day[order] >= FIRST_DAY)
    day, c, o, h, low, raw, vol, shares, split = (x[ok] for x in (day[order], c, o, h, low, raw, vol, shares, split))
    if len(c) < HISTORY:
        return path, {}
    ret, night = np.full(len(c), np.nan), np.full(len(c), np.nan)
    ret[1:], night[1:] = c[1:] / c[:-1] - 1, o[1:] / c[:-1] - 1
    vendor, vendor_night = ret.copy(), night.copy()
    # A price that jumps by half and comes back the next day is a typing error: the two days become one.
    back = np.append(c[2:] / c[:-2] - 1, np.nan)
    for i in np.flatnonzero((np.abs(ret[1:]) > 0.5) & (np.abs(back) < 0.1)) + 1:
        ret[i], ret[i + 1], night[i], night[i + 1] = 0.0, c[i + 1] / c[i - 1] - 1, 0.0, 0.0
    wrong = misread(c, np.append(1.0, raw[1:] / raw[:-1]) * np.where(split > 0, split, 1.0), shares)
    ret[wrong] = night[wrong] = 0.0
    span = 0.5 * np.log(h / low) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    return path, {"day": day, "ret": ret, "night": night, "span": np.maximum(span, 0), "price": raw,
                  "dollars": raw * vol, "vendor": vendor, "vendor_night": vendor_night}


def choose(ret: np.ndarray, dollars: np.ndarray, k: int, floor: float) -> np.ndarray:
    """Stocks that may be held from row k on, most traded first, from rows < k only."""
    past = ret[k - HISTORY:k]
    listed = np.isfinite(past).sum(0) >= 0.95 * HISTORY
    alive = np.isfinite(ret[k - 5:k]).all(0) & (dollars[k - 5:k] > 0).any(0)
    size = np.median(np.nan_to_num(dollars[k - 63:k]), 0)
    order = np.flatnonzero(listed & alive & (size >= floor))
    order = order[np.argsort(-size[order], kind="stable")]
    z = np.clip(np.nan_to_num(past[:, order]), -0.3, 0.3)
    vol, move = z[-252:].std(0), np.abs(z[-252:])
    share = (vol >= 0.3 * np.median(vol)) & (np.median(move[-15:], 0) >= 0.2 * np.median(move, 0))
    order, z = order[share], z[:, share]
    z = (z - z.mean(0)) / (z.std(0) * HISTORY ** 0.5 + 1e-9)
    twin = np.triu(z.T @ z > 0.95, 1).any(0)
    market = z.mean(1)
    return order[~twin & (market @ z > -0.3 * np.linalg.norm(market))]


def once(stocks: np.ndarray, company: np.ndarray) -> np.ndarray:
    """Keep the first line of each company (0 = unknown, always kept): its old and new symbols can both have a file."""
    first = np.unique(company, return_index=True)[1]
    return stocks[(company == 0) | np.isin(np.arange(len(stocks)), first)]


@np.errstate(divide="ignore", invalid="ignore")
def check(wide: dict[str, np.ndarray], days: np.ndarray, path: str) -> dict[str, np.ndarray]:
    """
    Compare every month with the reference and repair the returns of `wide` in place.

    :param wide (dict): Arrays (days, stocks): ret, night, and vendor, vendor_night as the vendor gives them
    :param days (np.ndarray): Trading days
    :param path (str): File of the reference

    :return known (dict): months, company, value, checked and coverage, as described at the top
    """
    month = days.astype("datetime64[M]")
    count, start = (month - month[0]).astype(int), int((month[0] - np.datetime64(f"{START}-01")).astype(int))
    with np.load(path) as z:
        ids, last, failed, row, listed, worth = (z[x] for x in ("permno", "last", "failed", "row", "stock", "value"))
        ref = np.where(np.isin(z["route"], (1, 2)), np.log1p(z["ret"]), np.nan)[start:]  # exact returns only
    move, raw = np.log1p(wide["ret"]), np.log1p(wide["vendor"])
    first = np.searchsorted(count, np.arange(count[-1] + 2))
    own = np.stack([np.where(np.isfinite(move[a:b]).sum(0) >= 0.8 * (b - a), np.nansum(move[a:b], 0), np.nan)
                    for a, b in zip(first[:-1], first[1:])])
    who = link(own, ref)
    truth = np.full(own.shape, np.nan)
    m, j = np.nonzero(who[:len(ref)] >= 0)
    truth[m, j] = ref[m, who[m, j]]
    ours = move.copy()
    state = reconcile(move, raw, count, truth)
    d, j = np.nonzero(np.abs(move - ours) > 1e-9)
    back = np.abs(move[d, j] - raw[d, j]) < 1e-9  # our own correction was wrong
    shift = np.expm1(np.log1p(wide["night"][d, j]) + move[d, j] - ours[d, j])  # splits and dividends act overnight
    wide["night"][d, j] = np.where(back, wide["vendor_night"][d, j], shift)
    wide["ret"][d, j] = np.expm1(move[d, j])
    value = np.full(own.shape, np.nan, np.float32)
    m, j = np.nonzero(who[:len(ref)] >= 0)
    value[m, j] = worth[start:][m, who[m, j]]
    return {"months": np.unique(month), "company": np.where(who >= 0, ids[who], 0).astype(np.int32), "value": value,
            "checked": state, "coverage": coverage(row, listed, last, failed, who, start, int(str(month[0])[:4]))}


def by_hand(wide: dict[str, np.ndarray], days: np.ndarray, symbols: list[str], lines: list[str]) -> None:
    """Write the returns of data/corrections.txt over those of the vendor."""
    for symbol, day, true in (x.split(" | ")[:3] for x in lines):
        d, j = int(np.searchsorted(days, np.datetime64(day))), symbols.index(symbol)
        wide["night"][d, j] = (1 + wide["night"][d, j]) * (1 + float(true)) / (1 + wide["ret"][d, j]) - 1
        wide["ret"][d, j] = float(true)


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", default="data/panels/market.npz")
    p.add_argument("--floor", type=float, default=MIN_DOLLARS, help="Dollars traded a day, median of 63 days")
    p.add_argument("--reference", default=REFERENCE)
    a = p.parse_args()
    with open(META) as f:
        ident = json.load(f)
    with open(FINDINGS) as f:
        findings = f.read()
    left_out, corrections = ([x.strip() for x in open(f) if not x.startswith("#")]
                             for f in (NOT_COMPANIES, CORRECTIONS))
    out = {line.split(" | ")[0] for line in left_out}
    paths = [x for x in sorted(glob.glob(os.path.join(RAW, "*.parquet")))
             if os.path.basename(x)[:-8] not in out and not TEST_SYMBOL.match(os.path.basename(x)[:-8].upper())]
    with ProcessPoolExecutor(6) as pool:
        data = {x: d for x, d in pool.map(read_file, paths, chunksize=50) if d}
    days, count = np.unique(np.concatenate([d["day"] for d in data.values()]), return_counts=True)
    usual = np.array([np.median(count[max(0, i - 20):i + 21]) for i in range(len(count))])
    days = days[count >= 0.6 * usual]  # rows the vendor dates on market holidays are dropped
    names = sorted(data, key=lambda x: int(ident[os.path.basename(x)[:-8]]))
    wide = {c: np.full((len(days), len(names)), np.nan, np.float32) for c in (
        "ret", "night", "span", "price", "dollars", "vendor", "vendor_night")}
    for j, x in enumerate(names):
        d = data.pop(x)
        row = np.searchsorted(days, d["day"])
        ok = (row < len(days)) & (days[np.minimum(row, len(days) - 1)] == d["day"])
        for c in wide:
            wide[c][row[ok], j] = d[c][ok]
    known = check(wide, days, a.reference)
    by_hand(wide, days, [os.path.basename(x)[:-8] for x in names], corrections)
    d, j = np.nonzero(np.abs(wide["ret"] - wide["vendor"]) > 1e-4)
    fixes = np.stack([d, j, wide["vendor"][d, j], wide["ret"][d, j]], 1)
    del wide["vendor"], wide["vendor_night"]
    wide["span"] += np.log1p(np.maximum(wide["night"], -0.9999)) ** 2
    reb = np.arange(HISTORY + 1, len(days), REFRESH)
    with ThreadPoolExecutor(4) as pool:
        sets = list(pool.map(lambda k: choose(wide["ret"], wide["dollars"], int(k), a.floor), reb))
    month = np.searchsorted(known["months"], days[reb - 1].astype("datetime64[M]"))
    sets = [once(s, known["company"][m, s]) for s, m in zip(sets, month)]
    used = np.unique(np.concatenate(sets))
    universe = np.full((len(reb), max(map(len, sets))), -1, np.int32)
    for i, s in enumerate(sets):
        universe[i, : len(s)] = np.searchsorted(used, s)
    kept = {c: v[:, used] for c, v in wide.items()}
    fixes = fixes[np.isin(fixes[:, 1], used)]
    fixes[:, 1] = np.searchsorted(used, fixes[:, 1])
    known |= {"fixes": fixes, **{x: known[x][:, used] for x in ("company", "value", "checked")}}
    np.savez(a.output, dates=days, reb=reb, universe=universe, left_out=np.array(left_out), findings=np.array(findings),
             permno=np.array([int(ident[os.path.basename(names[j])[:-8]]) for j in used]),
             ticker=np.array([os.path.basename(names[j])[:-8] for j in used]),
             **known, **kept)  # type: ignore[arg-type]
    last = len(days) - 1 - np.isfinite(kept["ret"][::-1]).argmax(0)
    print(f"{a.output}: {len(days)} days from {days[0]}, {len(used)} stocks ever tradable, "
          f"{(last < len(days) - 10).sum()} gone before the end, {os.path.getsize(a.output) / 1e6:.0f} MB")
    print(f"{len(fixes)} daily returns changed; months checked: " + ", ".join(
        f"{(known['checked'] == v).sum()} {w}" for v, w in ((1, "right"), (2, "repaired"), (3, "doubtful"))))
    for y in range(1998, 2027, 4):
        i = int(np.searchsorted(days[reb], np.datetime64(f"{y}-01-01")))
        print(y, "tradable:", (universe[min(i, len(reb) - 1)] >= 0).sum())
    print("year | companies worth trading, % here | gone within a year, % here | failed, % here")
    for x in known["coverage"]:
        print("%d | %d %.0f | %d %.0f | %d %.0f" % tuple(np.nan_to_num(x)))


if __name__ == "__main__":
    main()
