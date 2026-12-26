"""Build data/world.duckdb: the one file with every asset, every market and every year, made again from the raw files.

Usage:
    python scripts/build_world.py                     # everything on disk, about two minutes; raw files are only read

A wrong cleaning is undone by correcting this script and running it again. Tables:

asset    one row per listing. Who: id, symbol, name, company (same number = same company), kind (stock, fund, coin,
         preferred, test), family, sector, industry, country, region, exchange, currency, listed_where. When: first,
         last, days, gone. Quality: still_days (share of days without a move), empty_days (without a trade), jumps
         (moves beyond 50 %, or beyond the legal limit in China), changed (returns that we corrected), money (dollars
         traded a day, median of the last year), liquid_days (days on which the median of 63 days exceeds 1 million
         dollars), twin_of (the more traded listing of the same company), usable and why_not
price    one row per asset and day. As quoted: open, high, low, close, volume, dividend, split. Made comparable: ret
         (daily return, dividends included, errors removed, own currency), night (part of ret made before the opening),
         dollars (traded that day), flag (sum of the numbers of FLAGS)
month    ordinary shares of America since 1963, dead ones included, by month: company, ret, dollars, value, last, failed
basket   groups of stocks of K. French, daily since 1926: family, name, ret
rate     yuan per dollar, ten-year rate, gold
note     findings (data/findings.md), and the date and the size of every source

    import duckdb; db = duckdb.connect("data/world.duckdb", read_only=True); db.sql("select * from asset limit 5")
"""

import argparse
import glob
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.build_market import misread  # noqa: E402
from scripts.build_panel import TEST_SYMBOL  # noqa: E402
from src.returns.monthly import START  # noqa: E402

FLAGS = {"no move": 1, "no trade": 2, "jump": 4, "return corrected": 8, "beyond the legal limit": 16,
         "first day after a stop of more than 10 days": 32}
THOUSANDS = "2014-06-01"
AMERICA, WORLD = "data/tiingo_v2", "data/tiingo_world"
NAMES = "data/external/names"
REGION = {"United States": "North America", "Canada": "North America", "China": "China", "Hong Kong": "China",
          "Japan": "Japan", **dict.fromkeys(("Taiwan", "South Korea", "Singapore", "Australia", "New Zealand", "India",
                                             "Indonesia", "Malaysia", "Thailand", "Philippines", "Vietnam", "Macau"),
                                            "Asia-Pacific"),
          **dict.fromkeys(("Brazil", "Mexico", "Argentina", "Chile", "Colombia", "Peru", "Bermuda", "Cayman Islands",
                           "Panama", "Puerto Rico"), "Latin America"),
          **dict.fromkeys(("Israel", "Turkey", "South Africa", "United Arab Emirates", "Egypt", "Saudi Arabia"),
                          "Middle East and Africa")}
EUROPE = ("Germany France Switzerland Netherlands Sweden Norway Denmark Finland Italy Spain Belgium Austria "
          "Ireland Portugal Greece Poland Luxembourg Russia Cyprus Hungary Monaco Jersey Guernsey").split()
REGION |= dict.fromkeys([*EUROPE, "United Kingdom", "Czech Republic", "Isle of Man"], "Europe")


def number(text: str) -> int:
    """The same number for the same text, whatever else is in the file."""
    return int(hashlib.sha1(text.encode()).hexdigest()[:12], 16)


def clean(job: tuple[str, str, bool, str]) -> dict | None:
    """Read one raw file, write its days to a temporary file and return its quality."""
    path, symbol, china, out = job
    d = pd.read_parquet(path)
    if d.empty:
        return None
    if "volumeNotional" in d:  # a coin: amounts already in dollars
        d = d.assign(adjClose=d["close"], adjOpen=d["open"], divCash=0.0, splitFactor=1.0, adjVolume=d["volume"])
    d["date"] = pd.to_datetime(d["date"], utc=True).dt.tz_localize(None).dt.normalize()
    d = d.sort_values("date").drop_duplicates("date", keep="last")
    d = d[(d["adjClose"] > 0) & (d["adjOpen"] > 0) & (d["close"] > 0) & (d["low"] > 0)].reset_index(drop=True)
    if len(d) < 2:
        return None
    if china:  # Tiingo counts in thousands of shares until May 2014
        d["volume"] = d["volume"].astype(float) * np.where(d["date"] < THOUSANDS, 1000, 1)
    c, o, raw = (d[x].to_numpy(float) for x in ("adjClose", "adjOpen", "close"))
    split = np.where(d["splitFactor"] > 0, d["splitFactor"], 1.0)
    ret, night = np.full(len(c), np.nan), np.full(len(c), np.nan)
    ret[1:], night[1:] = c[1:] / c[:-1] - 1, o[1:] / c[:-1] - 1
    vendor = ret.copy()
    back = np.append(c[2:] / c[:-2] - 1, np.nan)  # a price that jumps by half and comes back the next day
    for i in np.flatnonzero((np.abs(ret[1:]) > 0.5) & (np.abs(back) < 0.1)) + 1:
        ret[i], ret[i + 1], night[i], night[i + 1] = 0.0, c[i + 1] / c[i - 1] - 1, 0.0, 0.0
    wrong = misread(c, np.append(1.0, raw[1:] / raw[:-1]) * split, d["adjVolume"].to_numpy(float))
    # Cancelled shares are quoted 0.000001 dollar: the loss is real, the return to a normal price is not.
    wrong |= (np.append(1.0, raw[:-1]) < 0.01) & (np.nan_to_num(ret) > 9)
    ret[wrong] = night[wrong] = 0.0
    gap = d["date"].diff().dt.days.to_numpy()
    beyond = np.zeros(len(c), bool)
    if china:  # 10 % a day, 20 % on the two young markets; no limit in the first five days of a listing
        wide = symbol[:2] in ("30", "68")
        beyond = (np.abs(ret) > (0.21 if wide else 0.11)) & (np.arange(len(c)) > 5) & ~(gap > 10)
        ret[beyond] = night[beyond] = 0.0
    dollars = d["volumeNotional"].to_numpy(float) if "volumeNotional" in d else raw * d["volume"].to_numpy(float)
    jump = np.abs(ret) > 0.5
    changed = np.abs(np.nan_to_num(ret - vendor)) > 1e-6
    flag = sum(bit * np.nan_to_num(v).astype(bool) for bit, v in zip(FLAGS.values(), (
        ret == 0, d["volume"].to_numpy() == 0, jump, changed, beyond, gap > 10)))
    key = number(path.split("/")[1] + ":" + symbol if "coins" in path else ("CN:" if china else "US:") + symbol)
    table = pd.DataFrame({
        "id": key, "date": d["date"].astype("datetime64[s]"), **{x: d[x].astype("float32") for x in (
            "open", "high", "low", "close")}, "volume": d["volume"].astype("float64"),
        "dividend": d["divCash"].astype("float32"), "split": split.astype("float32"),
        "ret": ret.astype("float32"), "night": night.astype("float32"), "dollars": dollars.astype("float32"),
        "flag": np.asarray(flag).astype("int16")})
    table.to_parquet(os.path.join(out, f"{key}.parquet"), index=False)
    return {"id": key, "symbol": symbol, "first": d["date"].iloc[0], "last": d["date"].iloc[-1]}


def words(name: object) -> str:
    """Name of a company without what changes from one list to another."""
    text = re.sub(r"[^A-Z0-9 ]", " ", name.upper() if isinstance(name, str) else "")
    drop = {"INC", "CORP", "CO", "LTD", "PLC", "CORPORATION", "COMPANY", "LIMITED", "THE", "HOLDINGS", "HOLDING",
            "GROUP", "AG", "SA", "NV", "SE", "ADR", "CLASS", "A", "B", "C", "LLC", "LP", "TRUST", "COMMON",
            "STOCK", "NEW", "DE", "SPA", "AB", "ASA", "OYJ", "AS", "SPONSORED", "ORDINARY", "SHARES",
            "INCORPORATED", "INTERNATIONAL"}
    return " ".join(w for w in text.split() if w not in drop)


def describe(asset: pd.DataFrame) -> pd.DataFrame:
    """Add name, sector, country and kind to each listing."""
    listed = pd.concat([pd.read_csv(f"{AMERICA}/tiingo_meta/supported_tickers.csv", keep_default_na=False),
                        pd.read_csv(f"{WORLD}/symbols.csv", keep_default_na=False)])
    listed = listed.drop_duplicates("ticker", keep="last").set_index("ticker")
    asset["exchange"], asset["family"] = (asset["symbol"].map(listed[x]) for x in ("exchange", "group"))
    with open(f"{NAMES}/tiingo_names.json") as f:
        names = {x["ticker"].upper(): x["name"] for x in json.load(f)}
    base = pd.read_csv(f"{NAMES}/financedatabase_equities.bz2", keep_default_na=False, low_memory=False)
    base = base.drop_duplicates("symbol").set_index("symbol")
    china = asset["family"] == "china"
    key = asset["symbol"].where(~china, asset["symbol"] + np.where(asset["symbol"].str[0] == "6", ".SS", ".SZ"))
    own, theirs = asset["symbol"].map(names), key.map(base["name"]).fillna("")
    first = [a.split()[:1] for a in own.map(words)], [b.split()[:1] for b in theirs.map(words)]
    # A dead company and a new one can share a symbol: two names that do not start alike are two companies.
    same = own.isna() | (theirs != "") & np.array([a == b for a, b in zip(*first)])
    asset["name"] = own.fillna(theirs).replace("", None)
    for x in ("sector", "industry", "country"):
        asset[x] = key.map(base[x]).where(same).replace("", None)
    asset.loc[china, "country"] = "China"
    asset["region"] = asset["country"].map(REGION)
    asset.loc[asset["region"].isna() & asset["country"].notna(), "region"] = "Other"
    asset["listed_where"] = np.where(china, "China", "United States")
    asset["currency"] = np.where(china, "CNY", "USD")
    with open("data/not_companies.txt") as f:
        out = {x.split(" | ")[0]: x.split(" | ")[1] for x in f if " | " in x and not x.startswith("#")}
    asset["kind"] = "stock"
    note = asset["symbol"].map(out)
    fund = asset["family"].isin(["bond", "raw material", "currency", "real estate", "country", "stocks"])
    asset.loc[fund | note.str.contains("fund", na=False), "kind"] = "fund"
    asset.loc[note.notna() & ~note.str.contains("fund", na=False), "kind"] = "preferred"
    asset.loc[asset["symbol"].str.upper().str.match(TEST_SYMBOL.pattern), "kind"] = "test"
    asset.loc[asset["family"] == "coin", "kind"] = "coin"
    asset["family"] = asset["family"].fillna("america")
    return asset


def french(name: str, family: str) -> pd.DataFrame:
    """First table of a daily file of K. French."""
    with zipfile.ZipFile(f"data/external/french/{name}.zip") as z:
        lines = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    first = next(i for i, x in enumerate(lines) if re.match(r"^\s*\d{8},", x))
    last = next((i for i in range(first, len(lines)) if not re.match(r"^\s*\d{8},", lines[i])), len(lines))
    d = pd.read_csv(io.StringIO("\n".join([lines[first - 1], *lines[first:last]])), index_col=0)
    d.index = pd.to_datetime(d.index.astype(str))
    d.columns = [c.strip() for c in d.columns]
    d = (d.where(d > -99) / 100).rename_axis("date").melt(var_name="name", value_name="ret", ignore_index=False)
    d = d.reset_index()
    return d.dropna().assign(family=family)[["family", "name", "date", "ret"]]


def others(db: duckdb.DuckDBPyConnection) -> None:
    """Tables month, basket, rate and note."""
    with np.load("data/panels/monthly.npz") as z:
        m, j = np.nonzero(np.isfinite(z["ret"]))
        month = pd.DataFrame({"company": z["permno"][j], "month": np.datetime64(f"{START}-01") + m,
                              "ret": z["ret"][m, j], "dollars": z["dollars"][m, j], "value": z["value"][m, j],
                              "last": z["last"][j] == m, "failed": z["failed"][j]})
    month["month"] = month["month"].astype("datetime64[s]")
    basket = pd.concat([french(*x) for x in (
        ("49_Industry_Portfolios_daily", "industry"), ("100_Portfolios_10x10_Daily", "size and value"),
        ("25_Portfolios_ME_Prior_12_2_Daily", "size and momentum"), ("F-F_Research_Data_Factors_daily", "factor"))])
    rate = pd.concat([pd.read_csv(f"data/external/macro/{f}.csv", header=0, names=["date", "value"], usecols=[0, 1],
                                  na_values=".", parse_dates=["date"]).assign(name=name)
                      for f, name in (("DEXCHUS", "yuan per dollar"), ("GS10", "ten-year rate"), ("gold", "gold"))])
    with open("data/findings.md") as f:
        note = pd.DataFrame([("findings", f.read())], columns=["title", "text"])
    for name, table in (("month", month), ("basket", basket), ("rate", rate.dropna()), ("note", note)):
        db.register("table_", table)
        db.execute(f'create table "{name}" as select * from table_')
        db.unregister("table_")


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", default="data/world.duckdb")
    a = p.parse_args()
    family = pd.read_csv(f"{WORLD}/symbols.csv", keep_default_na=False).set_index("ticker")["group"].to_dict()
    paths = [(x, os.path.basename(x)[:-8]) for x in sorted(glob.glob(f"{AMERICA}/tiingo_raw/*.parquet") + glob.glob(
        f"{WORLD}/tiingo_raw/*.parquet") + glob.glob(f"{WORLD}/coins/*.parquet"))
             if time.time() - os.path.getmtime(x) > 30]  # a file may be arriving
    if os.path.exists(a.output + ".new"):
        os.remove(a.output + ".new")
    with tempfile.TemporaryDirectory(dir="data") as tmp, duckdb.connect(a.output + ".new") as db:
        jobs = [(x, s, family.get(s) == "china" and WORLD in x, tmp) for x, s in paths]
        with ProcessPoolExecutor(6) as pool:
            rows = [r for r in pool.map(clean, jobs, chunksize=40) if r]
        asset = pd.DataFrame(rows)
        coin = asset["symbol"].str.fullmatch(r"[a-z]+usd")
        asset = describe(asset)
        asset.loc[coin, ["kind", "family", "exchange"]] = "coin", "coin", None
        others(db)
        db.execute("set preserve_insertion_order = false; set memory_limit = '6GB'")
        db.register("yuan", asset.loc[asset["family"] == "china", ["id"]])
        db.execute(f"""create table price as
            select p.* replace (case when c.id is null then p.dollars else p.dollars / r.value end as dollars)
            from read_parquet('{tmp}/*.parquet') p left join yuan c on c.id = p.id
            asof left join (select date, value from rate where name = 'yuan per dollar') r on p.date >= r.date
            order by p.id, p.date""")
        repair(db, asset)
        holidays(db, asset)
        finish(db, asset)
        for x in ("asset", "price", "month", "basket", "rate"):
            print(x, db.sql(f'select count(*) from "{x}"').fetchall()[0][0], flush=True)
        print(db.sql("""select family, kind, count(*) assets, sum(days)::bigint as days, sum(gone::int)::int gone,
            sum(usable::int)::int usable, count(sector) with_sector, count(country) with_country
            from asset group by all order by assets desc""").df().to_string())
    os.replace(a.output + ".new", a.output)
    print(f"{a.output}: {os.path.getsize(a.output) / 1e6:.0f} MB")


def repair(db: duckdb.DuckDBPyConnection, asset: pd.DataFrame) -> None:
    """Bring in the monthly check of America (scripts/build_market.py): corrected returns and company numbers."""
    with np.load("data/panels/market.npz") as z:
        fix, ticker, company = z["fixes"], z["ticker"], z["company"]
        table = pd.DataFrame({"id": [number("US:" + str(ticker[int(j)])) for j in fix[:, 1]],
                              "date": z["dates"][fix[:, 0].astype(int)].astype("datetime64[s]"),
                              "ret": fix[:, 3].astype("float32")})
        # The company behind a symbol, the one of most months.
        known = {number("US:" + str(t)): int(np.bincount(c[c > 0]).argmax())
                 for t, c in zip(ticker, company.T) if (c > 0).any()}
    db.register("fix_", table)
    db.execute("""update price set ret = f.ret, flag = price.flag | 8 from fix_ f
        where price.id = f.id and price.date = f.date and abs(price.ret - f.ret) > 1e-6""")
    db.unregister("fix_")
    by_name = asset["name"].map(words)
    asset["company"] = [known.get(i) or (number(w) if w else i) for i, w in zip(asset["id"], by_name)]


def holidays(db: duckdb.DuckDBPyConnection, asset: pd.DataFrame) -> None:
    """Remove the rows that the vendor invents on days when a market is closed: almost no share changes hands."""
    db.register("stock_", asset.loc[asset["kind"] == "stock", ["id", "listed_where"]])
    db.execute("""create temp table closed as select listed_where, date from price join stock_ using (id)
        where date >= '2000-01-01' group by all having avg((flag & 2 > 0)::int) > 0.9 and count(*) > 50""")
    db.register("place", asset[["id", "listed_where"]])
    db.execute("""delete from price using place, closed
        where price.id = place.id and place.listed_where = closed.listed_where and price.date = closed.date""")
    print("days of closed markets removed:", db.sql("select listed_where, count(*) from closed group by 1").fetchall())
    for x in ("stock_", "place"):
        db.unregister(x)


def finish(db: duckdb.DuckDBPyConnection, asset: pd.DataFrame) -> None:
    """Money traded, twins, and the verdict on each asset."""
    db.register("asset_", asset)
    db.execute("""create table asset as with m as (
            select id, median(dollars) over (partition by id order by date rows 62 preceding) med,
                   row_number() over (partition by id order by date desc) back from price),
        q as (select id, median(med) filter (back <= 252) as money, count(*) filter (med >= 1e6) as liquid_days
              from m group by id),
        c as (select id, count(*) as days,
             avg((flag & 1 > 0)::int) as still_days, avg((flag & 2 > 0)::int) as empty_days,
                     count(*) filter (flag & 20 > 0) as jumps, count(*) filter (flag & 8 > 0) as changed
              from price group by id)
        select a.*, c.* exclude (id), a.last < cast(? as timestamp) - interval 20 day as gone,
            q.money, q.liquid_days, first_value(a.id) over (partition by a.company, a.listed_where
                                                            order by q.liquid_days desc, q.money desc) as twin_of
        from asset_ a join q using (id) join c using (id)""", [asset["last"].max().to_pydatetime()])
    db.unregister("asset_")
    # Same name, same company? Only if they move together. If one hardly moves, it is a preferred share of the other.
    db.execute("""create temp table pair as select a.id, corr(x.r, y.r) as link, stddev(x.r) / stddev(y.r) as size
        from asset a join (select id, date, greatest(least(ret, 0.3), -0.3) r from price) x on x.id = a.id
        join (select id, date, greatest(least(ret, 0.3), -0.3) r from price) y on y.id = a.twin_of and y.date = x.date
        where a.twin_of <> a.id group by a.id having count(*) > 60""")
    db.execute("""update asset set kind = 'preferred' where kind = 'stock' and id in
            (select id from pair where link < 0.8 and size < 0.5);
        update asset set twin_of = null where id not in (select id from pair where link >= 0.8);
        alter table asset add column why_not varchar; alter table asset add column usable boolean;
        update asset set why_not = case when kind = 'test' then 'test symbol'
            when kind = 'preferred' then 'preferred share or debt' when kind = 'coin' then 'cryptocurrency'
            when kind = 'fund' and family = 'america' then 'fund, or note that sells short'
            when kind = 'fund' and money = 0 then null  -- a fund bought at its own value has no volume
            when liquid_days < 504 then 'trades less than 1 million dollars a day'
            when still_days > 0.3 then 'price rarely moves'
            when twin_of is not null then 'same company as a more traded one' end;
        update asset set usable = why_not is null""")


if __name__ == "__main__":
    main()
