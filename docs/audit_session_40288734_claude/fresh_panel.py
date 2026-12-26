"""Panel of the stocks ranked 501 to 1000 by traded value at each refresh: same rules as the audited panel.

    python docs/audit_session_40288734_claude/fresh_panel.py OUT.npz

Nobody had looked at these stocks before this audit. Reads the merged Tiingo file (about 3 GB of memory).
"""

import os
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.getcwd())

from scripts.build_panel import exchange_test_ids, select_universe  # noqa: E402

SOURCE, TICKERS = "data/tiingo_v2/tiingo_us_equities_v2.parquet", "data/tiingo_v2/tiingo_meta/ticker_to_permno.json"


def main() -> None:
    """Command-line entry point."""
    cols = ["permno", "date", "adj_price", "volume", "raw_close"]
    t = pq.read_table(SOURCE, columns=cols, filters=[("date", ">=", pd.Timestamp("2010-06-01"))])
    dates, row = np.unique(t["date"].to_numpy().astype("datetime64[D]"), return_inverse=True)
    stocks, col = np.unique(t["permno"].to_numpy(), return_inverse=True)
    count = pd.Series(np.bincount(row))
    open_day = np.asarray(count >= 0.6 * count.rolling(41, center=True, min_periods=1).median())
    keep = open_day[row] & ~np.isin(stocks[col], exchange_test_ids(TICKERS))
    row, col, dates = (np.cumsum(open_day) - 1)[row[keep]], col[keep], dates[open_day]

    def wide(name: str) -> np.ndarray:
        a = np.full((len(dates), len(stocks)), np.nan, np.float32)
        a[row, col] = t[name].to_numpy()[keep]
        return a

    price = wide("adj_price")
    ret = np.full_like(price, np.nan)
    with np.errstate(all="ignore"):
        ret[1:] = price[1:] / price[:-1] - 1
    ret[~np.isfinite(ret)] = np.nan
    price = wide("raw_close")
    dollar = price * wide("volume")
    reb = np.arange(504, len(dates), 21)
    sets = [select_universe(ret, price, dollar, int(k), 1000)[500:] for k in reb]
    used = np.unique(np.concatenate(sets))
    universe = np.full((len(reb), 500), -1, np.int32)
    for i, s in enumerate(sets):
        universe[i, : len(s)] = np.searchsorted(used, s)
    np.savez(sys.argv[1], returns=ret[:, used], dates=dates, reb=reb, universe=universe, permno=stocks[used])


if __name__ == "__main__":
    main()
