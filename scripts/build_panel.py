"""Build the compact, point-in-time panel used by the forecast VAE from a merged Tiingo Parquet file.

Usage:
    python scripts/build_panel.py --input data/tiingo_v2/tiingo_us_equities_v2.parquet --output data/panels/top500.npz

At each refresh (every 21 days) the universe holds the most traded stocks, using rows before the refresh only:
listed for two years, still trading, price of the day at least $1, one share class per company.
"""

import argparse
import json
import os
import re

import numpy as np
import pandas as pd


# Symbols the exchanges use to test their systems: random prices, heavy volume, no company behind.
TEST_SYMBOL = re.compile(r"^(Z[A-Z]ZZT|[ACMNP]TEST(-\w+)?|TEST\d*|ZTE?ST|ZBZX|ZXYZ(-\w+)?|CB[OX]|IGZ)$")


def exchange_test_ids(path: str) -> list[int]:
    """Identifiers of the exchange test symbols listed in a ticker -> permno file."""
    with open(path) as f:
        return [int(v) for k, v in json.load(f).items() if TEST_SYMBOL.match(k.upper())]


def select_universe(returns: np.ndarray, price: np.ndarray, dollar: np.ndarray, k: int, n: int,
                    min_price: float = 1.0, history: int = 504) -> np.ndarray:
    """
    Stocks held in the universe from row k on, from rows < k only.

    :param returns (np.ndarray): Daily returns (T, n_all), NaN when not traded
    :param price (np.ndarray): Raw close of the day (T, n_all)
    :param dollar (np.ndarray): Dollar volume of the day (T, n_all), NaN when not traded
    :param k (int): Refresh row
    :param n (int): Universe size
    :param min_price (float): Minimum raw close at k - 1
    :param history (int): Rows of history required

    :return stocks (np.ndarray): Selected columns, most traded first
    """
    past = returns[k - history:k]
    listed = np.isfinite(past).sum(0) >= 0.95 * history
    alive = np.isfinite(returns[k - 5:k]).all(0)
    liquid = np.nan_to_num(dollar[k - 63:k]).mean(0)
    score = np.where(listed & alive & (np.nan_to_num(price[k - 1]) >= min_price), liquid, 0.0)
    order = np.argsort(-score, kind="stable")[: n + n // 4 + 10]  # margin for the lines dropped below
    order = order[score[order] > 0]
    z = np.clip(np.nan_to_num(past[:, order]), -0.3, 0.3)
    moving = z.std(0) > 0.002  # pending cash deals have no risk left to model
    order, z = order[moving], z[:, moving]
    twin = np.triu(np.corrcoef(z.T) > 0.95, 1).any(0)  # second share class of a more traded line
    return order[~twin][:n]


def build(df: pd.DataFrame, n: int, refresh: int = 21) -> dict[str, np.ndarray]:
    """
    Turn long price rows into arrays restricted to stocks that enter the universe at least once.

    :param df (pd.DataFrame): Columns permno, date, adj_price, volume, raw_close (or market_cap for old files)
    :param n (int): Universe size
    :param refresh (int): Rows between two universe refreshes

    :return arrays (dict): returns, dates, reb, universe, permno
    """
    old_file = "raw_close" not in df.columns
    if old_file:
        print("WARNING: no raw_close; the $1 rule is already applied on adjusted prices (look-ahead).")
        df = df.assign(raw_close=df["adj_price"])
    count = df.groupby("date").size()
    usual = count.rolling(41, center=True, min_periods=1).median()
    df = df[df["date"].isin(count.index[count >= 0.6 * usual])]  # drops vendor rows on market holidays

    def wide(col: str) -> pd.DataFrame:
        return df.pivot(index="date", columns="permno", values=col).astype(np.float32)

    adj = wide("adj_price")
    with np.errstate(divide="ignore", invalid="ignore"):
        ret = (adj / adj.shift(1) - 1).to_numpy(np.float32, copy=True)
    ret[~np.isfinite(ret)] = np.nan
    price = wide("raw_close").to_numpy()
    if old_file:
        dollar = wide("market_cap").to_numpy()
    else:
        dollar = price * wide("volume").to_numpy()
    reb = np.arange(504, len(adj), refresh)
    sets = [select_universe(ret, price, dollar, int(k), n) for k in reb]
    used = np.unique(np.concatenate(sets))
    universe = np.full((len(reb), n), -1, np.int32)
    for i, s in enumerate(sets):
        universe[i, : len(s)] = np.searchsorted(used, s)
    return {"returns": ret[:, used], "dates": adj.index.to_numpy().astype("datetime64[D]"), "reb": reb,
            "universe": universe, "permno": adj.columns.to_numpy()[used]}


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default="data/tiingo_v2/tiingo_us_equities_v2.parquet")
    p.add_argument("--output", default="data/panels/top500.npz")
    p.add_argument("--n-stocks", type=int, default=500)
    p.add_argument("--start", default="2002-01-01", help="First price row kept")
    p.add_argument("--tickers", default="data/tiingo_v2/tiingo_meta/ticker_to_permno.json")
    a = p.parse_args()
    cols = ["permno", "date", "adj_price", "volume", "market_cap"]
    try:
        df = pd.read_parquet(a.input, columns=[*cols, "raw_close"], filters=[("date", ">=", pd.Timestamp(a.start))])
    except (KeyError, ValueError):  # older file
        df = pd.read_parquet(a.input, columns=cols, filters=[("date", ">=", pd.Timestamp(a.start))])
    fake = df["permno"].isin(exchange_test_ids(a.tickers))
    print(f"{df.loc[fake, 'permno'].nunique()} exchange test symbols removed")
    out = build(df[~fake], a.n_stocks)
    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True)
    np.savez_compressed(a.output, **out)
    filled = (out["universe"] >= 0).sum(1)
    last = np.array([np.flatnonzero(np.isfinite(c))[-1] for c in out["returns"].T])
    print(f"{a.output}: {out['returns'].shape[0]} days, {out['returns'].shape[1]} stocks ever in universe, "
          f"{(last < len(out['dates']) - 30).sum()} of them dead before the end, "
          f"universe size {filled.min()}-{filled.max()}, {os.path.getsize(a.output) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
