"""Do returns within the day announce future links better than daily returns? Nothing is trained.

    python docs/latent/hourly.py download     # 120 requests to Tiingo: 10,000 hours per stock, from August 2020
    python docs/latent/hourly.py

120 stocks drawn among the 500 most traded. The links of the last 21, 63 or 252 days, measured on returns of several
lengths, are compared with the links of the next 126 days, measured on daily returns. The night is one return.
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.getcwd())

FOLDER = "data/tiingo_world/hourly"


def sample() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Days since August 2020, symbols drawn, their daily and night returns, and the daily returns before."""
    with np.load("data/panels/market.npz") as z:
        i = int(np.searchsorted(z["dates"], np.datetime64("2020-08-06")))
        ret, days, ticker = z["ret"][i:], z["dates"][i:], z["ticker"]
        order = np.argsort(-np.nan_to_num(np.nanmedian(z["dollars"][i:], 0)))
        order = order[np.isfinite(ret[:, order]).all(0)][:500]
        pick = np.sort(np.random.default_rng(0).choice(order, 120, False))
        return days, ticker[pick], {"ret": ret[:, pick], "night": z["night"][i:][:, pick],
                                    "before": z["ret"][:i][:, pick]}


def download() -> None:
    """One file per stock; at most four requests per key."""
    from src.data_pipeline.tiingo_keys import load_tiingo_keys  # pylint: disable=import-outside-toplevel
    keys = load_tiingo_keys()
    os.makedirs(FOLDER, exist_ok=True)

    def one(job: tuple[int, str]) -> str:
        i, symbol = job
        path = f"{FOLDER}/{symbol}.parquet"
        for k in range(3):
            if os.path.exists(path):
                break
            r = requests.get(f"https://api.tiingo.com/iex/{symbol}/prices", timeout=90, headers={
                "Authorization": f"Token {keys[(i + 11 * k) % len(keys)]}"}, params={
                "startDate": "2017-01-01", "endDate": "2026-12-24", "resampleFreq": "1hour",
                "columns": "open,high,low,close,volume"})
            if r.ok and r.text.startswith("[{"):
                pd.DataFrame(r.json()).to_parquet(path, index=False)
        return symbol if os.path.exists(path) else ""
    with ThreadPoolExecutor(8) as pool:
        print("files:", sum(bool(x) for x in pool.map(one, enumerate(sample()[1]))))


def main() -> None:
    """Print the agreement of past and future links for each length of return and each memory."""
    days, symbols, daily = sample()
    here = [j for j, s in enumerate(symbols) if os.path.exists(f"{FOLDER}/{s}.parquet")]
    n, slots = len(here), 7
    price = np.full((len(days), slots, n), np.nan)
    for c, j in enumerate(here):
        d = pd.read_parquet(f"{FOLDER}/{symbols[j]}.parquet")
        when = pd.to_datetime(d["date"], utc=True).dt.tz_convert("America/New_York")
        row = np.searchsorted(days, when.dt.tz_localize(None).dt.normalize().to_numpy().astype("datetime64[D]"))
        slot = when.dt.hour.to_numpy() - 9  # bars from 9:30 to 15:00
        ok = (slot >= 0) & (slot < slots) & (row < len(days))
        price[row[ok], slot[ok], c] = d["close"].to_numpy()[ok]
    whole = (np.isfinite(price).sum(1) > 0).mean(1) > 0.9
    long = np.nan_to_num(np.concatenate([daily["before"], daily["ret"][whole]])[:, here])
    start = len(daily["before"])
    price, night = price[whole], daily["night"][whole][:, here]
    ret, inside = daily["ret"][whole][:, here], (1 + daily["ret"][whole][:, here]) / (1 + night) - 1
    step = np.zeros((len(price), slots, n))  # what the day made, hour by hour; a missing hour is a still one
    last = np.nan_to_num(price[:, 0], nan=np.nan)
    for h in range(1, slots):
        now = np.where(np.isfinite(price[:, h]), price[:, h], last)
        step[:, h] = np.nan_to_num(np.clip(now / last - 1, -0.3, 0.3))
        last = now
    step[:, 0] = np.clip(inside - step.sum(1), -0.3, 0.3)  # the first hour: the rest of the day
    print(f"{n} stocks, {len(ret)} days from {days[whole][0]}; hours filled: {np.isfinite(price).mean():.0%}")

    def view(length: str, a: int, b: int) -> np.ndarray:
        if length == "week":
            return np.log1p(ret[a:b][(b - a) % 5:]).reshape(-1, 5, n).sum(1)
        if length == "day":
            return ret[a:b]
        parts = {"half day": [slice(0, slots)], "2-3 hours": [slice(0, 2), slice(2, 4), slice(4, 7)],
                 "hour": [slice(h, h + 1) for h in range(slots)]}[length]
        return np.concatenate([night[a:b], *(step[a:b, p].sum(1) for p in parts)])

    def links(x: np.ndarray) -> np.ndarray:
        x = x - x.mean(0)
        return np.corrcoef(np.clip(x / x.std(0), -5, 5).T)
    off = ~np.eye(n, dtype=bool)

    def bare(c: np.ndarray) -> np.ndarray:  # market removed: what is left between two stocks
        w, v = np.linalg.eigh(c)
        return (c - w[-1] * np.outer(v[:, -1], v[:, -1]))[off]
    print("memory in days | length | agreement with the next 126 days | market removed | better than daily")
    best = {}
    for memory in (504, 1260):  # daily returns over a longer past: do they replace the hours?
        x = np.array([(np.corrcoef(a[off], b[off])[0, 1], np.corrcoef(bare(a), bare(b))[0, 1]) for a, b in (
            (links(long[start + k - memory:start + k]), links(ret[k:k + 126]))
            for k in range(252, len(ret) - 126, 63))])
        print(f"{memory} | day | {x[:, 0].mean():.3f} | {x[:, 1].mean():.3f} |")
    for memory in (21, 63, 252):
        base = None
        for length in ("day", "week", "half day", "2-3 hours", "hour"):
            if length == "week" and memory < 63:
                continue
            rows = []
            for k in range(252, len(ret) - 126, 63):
                now, then = links(view(length, k - memory, k)), links(ret[k:k + 126])
                rows.append((np.corrcoef(now[off], then[off])[0, 1], np.corrcoef(bare(now), bare(then))[0, 1]))
            x = np.array(rows)
            base = x if base is None else base
            best[memory, length] = x[:, 1].mean()
            print(f"{memory} | {length} | {x[:, 0].mean():.3f} | {x[:, 1].mean():.3f} | "
                  f"{(x[:, 1] > base[:, 1]).sum()} of {len(x)}")
    print(f"KEY agreement, market removed, one year of past: week {best[252, 'week']:.3f}, day {best[252, 'day']:.3f}, "
          f"hour {best[252, 'hour']:.3f}; three months of past: day {best[63, 'day']:.3f}, hour {best[63, 'hour']:.3f}")


if __name__ == "__main__":
    download() if sys.argv[1:] == ["download"] else main()
