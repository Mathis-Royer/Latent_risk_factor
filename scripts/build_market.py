"""Build the market file used by the risk models: every stock, every day, from the raw Tiingo files.

Usage:
    python scripts/build_market.py --output data/panels/market.npz

Unlike the merged file, nothing is removed for its price: a stock that falls under 1 dollar keeps its returns, and one
that later merges its shares keeps its past (both removals hid losses). The list of stocks that may be held is renewed
every 5 days from earlier rows only. A stock is on it when it
- traded on 95 % of the last 504 days and on each of the last 5, at least MIN_DOLLARS a day (median of 63 days);
- is as volatile as a stock: 30 % of the median volatility at least (listed bonds, bond funds and shells are not);
- does not move against the market, as an inverse fund does;
- still moves: a stock whose usual daily move falls under 20 % of last year's is waiting for an agreed takeover;
- is not a second share class of a more traded line (correlation above 0.95).
Funds, notes and preferred shares that Tiingo files as stocks are left out (data/not_companies.txt), and the large moves
that are errors of the vendor count as zero (misread).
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

RAW, META = "data/tiingo_v2/tiingo_raw", "data/tiingo_v2/tiingo_meta/ticker_to_permno.json"
NOT_COMPANIES = "data/not_companies.txt"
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
    # A price that jumps by half and comes back the next day is a typing error: the two days become one.
    back = np.append(c[2:] / c[:-2] - 1, np.nan)
    for i in np.flatnonzero((np.abs(ret[1:]) > 0.5) & (np.abs(back) < 0.1)) + 1:
        ret[i], ret[i + 1], night[i], night[i + 1] = 0.0, c[i + 1] / c[i - 1] - 1, 0.0, 0.0
    wrong = misread(c, np.append(1.0, raw[1:] / raw[:-1]) * np.where(split > 0, split, 1.0), shares)
    ret[wrong] = night[wrong] = 0.0
    span = 0.5 * np.log(h / low) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    return path, {"day": day, "ret": ret, "night": night, "span": np.maximum(span, 0) + np.log1p(night) ** 2,
                  "price": raw, "dollars": raw * vol}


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


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", default="data/panels/market.npz")
    p.add_argument("--floor", type=float, default=MIN_DOLLARS, help="Dollars traded a day, median of 63 days")
    a = p.parse_args()
    with open(META) as f:
        ident = json.load(f)
    with open(NOT_COMPANIES) as f:
        out = {line.split(" | ")[0] for line in f if not line.startswith("#")}
    paths = [x for x in sorted(glob.glob(os.path.join(RAW, "*.parquet")))
             if os.path.basename(x)[:-8] not in out and not TEST_SYMBOL.match(os.path.basename(x)[:-8].upper())]
    with ProcessPoolExecutor(6) as pool:
        data = {x: d for x, d in pool.map(read_file, paths, chunksize=50) if d}
    days, count = np.unique(np.concatenate([d["day"] for d in data.values()]), return_counts=True)
    usual = np.array([np.median(count[max(0, i - 20):i + 21]) for i in range(len(count))])
    days = days[count >= 0.6 * usual]  # rows the vendor dates on market holidays are dropped
    names = sorted(data, key=lambda x: int(ident[os.path.basename(x)[:-8]]))
    wide = {c: np.full((len(days), len(names)), np.nan, np.float32) for c in ("ret", "night", "span", "price",
                                                                              "dollars")}
    for j, x in enumerate(names):
        d = data.pop(x)
        row = np.searchsorted(days, d["day"])
        ok = (row < len(days)) & (days[np.minimum(row, len(days) - 1)] == d["day"])
        for c in wide:
            wide[c][row[ok], j] = d[c][ok]
    reb = np.arange(HISTORY + 1, len(days), REFRESH)
    with ThreadPoolExecutor(4) as pool:
        sets = list(pool.map(lambda k: choose(wide["ret"], wide["dollars"], int(k), a.floor), reb))
    used = np.unique(np.concatenate(sets))
    universe = np.full((len(reb), max(map(len, sets))), -1, np.int32)
    for i, s in enumerate(sets):
        universe[i, : len(s)] = np.searchsorted(used, s)
    kept = {c: v[:, used] for c, v in wide.items()}
    np.savez(a.output, dates=days, reb=reb, universe=universe,
             permno=np.array([int(ident[os.path.basename(names[j])[:-8]]) for j in used]),
             ticker=np.array([os.path.basename(names[j])[:-8] for j in used]), **kept)  # type: ignore[arg-type]
    last = len(days) - 1 - np.isfinite(kept["ret"][::-1]).argmax(0)
    print(f"{a.output}: {len(days)} days from {days[0]}, {len(used)} stocks ever tradable, "
          f"{(last < len(days) - 10).sum()} gone before the end, {os.path.getsize(a.output) / 1e6:.0f} MB")
    for y in range(1998, 2027, 4):
        i = int(np.searchsorted(days[reb], np.datetime64(f"{y}-01-01")))
        print(y, "tradable:", (universe[min(i, len(reb) - 1)] >= 0).sum())


if __name__ == "__main__":
    main()
