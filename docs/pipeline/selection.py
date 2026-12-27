"""Where do the lines of the vendor's catalogue go, and how complete is what remains? Sections 2.2, 2.3 and 2.6.

    python docs/pipeline/selection.py        # 1 min; writes docs/pipeline/selection.txt

Describes the data: no model, no return judged.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from scripts.build_panel import TEST_SYMBOL  # noqa: E402
from src.returns.monthly import month  # noqa: E402

RAW, WORLD, FIRST = "data/tiingo_v2/tiingo_raw", "data/tiingo_world", pd.Timestamp("1995-01-01")
OUT: list[str] = []


def say(*x: object) -> None:
    """Print a line and keep it."""
    OUT.append(" ".join(str(v) for v in x))
    print(OUT[-1], flush=True)


def one_file(name: str) -> dict:
    """First and last day of a file, valid days, highest median of dollars, ever or after 504 days."""
    t = pq.read_table(f"{RAW}/{name}.parquet", columns=["date", "close", "volume", "adjClose", "adjOpen", "adjHigh",
                                                        "adjLow"]).to_pandas()
    day = pd.to_datetime(t["date"]).dt.tz_localize(None)
    ok = (t[["close", "adjClose", "adjOpen", "adjHigh", "adjLow"]] > 0).all(axis=1)
    size = (t["close"] * t["volume"]).rolling(63).median()
    return {"ticker": name, "days": int(ok.sum()), "a": day.min(), "b": day.max(), "top": size.max(),
            "late": size.iloc[504:].max()}


def funnel() -> None:
    """Count the lines removed by each cause; the causes do not overlap."""
    t = pd.read_csv("data/tiingo_v2/tiingo_meta/supported_tickers.csv", keep_default_na=False)
    name = t["ticker"]
    t["a"], t["b"] = pd.to_datetime(t["startDate"]), pd.to_datetime(t["endDate"])
    other = (name.str.contains(r"-(?:WS|W|WT|U|UN|R|RT|RI|CL|WD|P)(?:-|$)", regex=True)
             | (name.str.match(r"^[A-Z]{4}[WUR]$") & (t["exchange"] == "NASDAQ")))
    young = ~other & ((t["b"] - t["a"]).dt.days < 730)
    left = t[~other & ~young]
    kept = left.drop_duplicates("ticker", keep="last").set_index("ticker")
    say(f"catalogue {len(t)}; warrants, units, rights, preferred {other.sum()}; under two years {young.sum()}; "
        f"same symbol twice {len(left) - len(kept)}; left {len(kept)}")
    twice = left[left.duplicated("ticker", keep=False)].sort_values(["ticker", "a"])
    over = sum(int((g["b"].iloc[:-1] > g["a"].iloc[-1]).sum()) for _, g in twice.groupby("ticker"))
    say(f"  of the same symbol twice, periods that overlap: {over}")
    names = [x[:-8] for x in sorted(os.listdir(RAW)) if x.endswith(".parquet")]
    with ProcessPoolExecutor(6) as pool:
        files = pd.DataFrame(pool.map(one_file, names, chunksize=100)).set_index("ticker")
    with open("data/not_companies.txt", encoding="utf-8") as f:
        funds = {x.split(" | ")[0] for x in f if not x.startswith("#")}
    test = np.array([bool(TEST_SYMBOL.match(x.upper())) for x in files.index])
    say(f"files {len(files)}; funds and debts {files.index.isin(funds).sum()}; test symbols {test.sum()}")
    files = files[~files.index.isin(funds) & ~test].join(kept[["a", "b"]], rsuffix="_list")
    begins = (files["a"] - files["a_list"].clip(lower=FIRST)).dt.days > 60  # the file starts later than announced
    short = files["days"] < 504
    say(f"files under 504 days {short.sum()}, of which history of another company {(short & begins).sum()}; "
        f"longer files that start later than announced {(~short & begins).sum()}")
    with np.load("data/panels/market.npz") as z:
        used, tick, reb, dates, ret = z["universe"], z["ticker"], z["reb"], z["dates"], z["ret"]
    ever = files.index.isin(tick[np.unique(used[used >= 0])])
    never = files[~short & ~ever]
    small, early = ~(never["top"] >= 1e6), (never["top"] >= 1e6) & ~(never["late"] >= 1e6)
    say(f"never eligible {len(never)}: always under 1 M$ {small.sum()}; 1 M$ only before 504 days {early.sum()}; "
        f"others {(~small & ~early).sum()}; eligible {ever.sum()}")
    seen: set = set()
    for g in range(0, len(reb), 13):
        k = int(reb[g])
        if dates[k] >= np.datetime64("2002-01-01"):
            u = used[g][used[g] >= 0]
            seen |= set(u[np.isfinite(ret[k - 1260:k, u]).all(0)][:500].tolist())
    say(f"companies read by the reference model, decisions from 2002: {len(seen)}")


def complete() -> None:
    """Share of the ordinary shares of the monthly reference that the daily files hold; share of young companies."""
    with np.load("data/panels/market.npz") as z:
        company, start = z["company"], z["months"][0]
    with np.load("data/panels/monthly.npz") as z:
        ids, row, stock, value, ret, dollars = (z[x] for x in ("permno", "row", "stock", "value", "ret", "dollars"))
    first = np.isfinite(ret).argmax(0)
    begin = month(int(str(start)[:4]))
    for year in (1996, 2000, 2002, 2006, 2008, 2012, 2014, 2018, 2020, 2021, 2024, 2025):
        k = month(year, 6)
        here = stock[row == k]
        found, v = np.isin(ids[here], company[k - begin]), np.nan_to_num(value[k, here])
        top, new = np.argsort(-np.nan_to_num(dollars[k, here]))[:500], k - first[here] < 60
        say(f"{year}: {len(here)} companies, found {100 * found.mean():.0f} %, by value "
            f"{100 * v[found].sum() / v.sum():.1f} %, of the 500 most traded {100 * found[top].mean():.0f} %; "
            f"listed for under five years: by value {100 * v[new].sum() / v.sum():.1f} %, {new[top].sum()} of the 500")


def still(name: str) -> tuple[float, float] | None:
    """Share of days without a move and median dollars, since 24 December 2021."""
    path = f"{WORLD}/tiingo_raw/{name}.parquet"
    if not os.path.exists(path):
        return None
    t = pq.read_table(path, columns=["date", "close", "volume", "adjClose"]).to_pandas()
    t = t[pd.to_datetime(t["date"]).dt.tz_localize(None) >= "2021-12-24"]
    return None if len(t) < 60 else ((t["adjClose"].diff()[1:] == 0).mean(), (t["close"] * t["volume"]).median())


def world() -> None:
    """Do the foreign certificates move every day? China is the comparison."""
    t = pd.read_csv(f"{WORLD}/symbols.csv", keep_default_na=False)
    for group in ("certificate", "china"):
        with ThreadPoolExecutor(6) as pool:
            x = np.array([v for v in pool.map(still, t["ticker"][t["group"] == group]) if v])
        say(f"{group}: {len(x)} files with recent prices; days without a move {100 * x[:, 0].mean():.0f} %; over 1 M a "
            f"day and moving on 95 % of days {((x[:, 0] < 0.05) & (x[:, 1] > 1e6)).sum()}")


if __name__ == "__main__":
    funnel()
    complete()
    world()
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "selection.txt"), "w", encoding="utf-8") as out:
        out.write("\n".join(OUT) + "\n")
