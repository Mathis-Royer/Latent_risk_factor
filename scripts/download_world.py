"""Download from Tiingo what the American file does not hold: China, foreign companies, small markets, other assets.

Usage:
    python scripts/download_world.py --count     # what would be downloaded, no key used
    python scripts/download_world.py             # download; stop it at any time, run it again to go on

Only on explicit request of the owner (granted 26 December 2026). One file per symbol in data/tiingo_world/tiingo_raw,
the group of each symbol in data/tiingo_world/symbols.csv. The most useful come first, since the vendor limits the
number of symbols per hour and per month.

- other: 132 funds that stand for bonds, raw materials, currencies, real estate and countries;
- coin: the oldest and largest cryptocurrencies;
- china: ordinary shares of Shanghai and Shenzhen, in yuan, from 2007, dead ones included;
- certificate: foreign companies traded over the counter in America, in dollars (five letters ending in Y);
- small: the other companies traded over the counter;
- foreign_line: foreign shares traded over the counter without a certificate (ending in F). Many hardly trade: last.

Left out: 40,000 mutual funds and 6,000 exchange-traded funds, baskets of stocks that we already have; warrants, units
and preferred shares; listings shorter than two years.
Tiingo has no exchange of Europe, Japan, Korea or India.
"""

import argparse
import os
import sys
import time

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts import download_tiingo as d  # noqa: E402
from src.data_pipeline.tiingo_keys import load_tiingo_keys  # noqa: E402

OUT, HAVE = "data/tiingo_world", "data/tiingo_v2/tiingo_raw"
OTHER = {
    "bond": "VUSTX VFITX VFISX VBMFX VWESX VWEHX VFSTX VFIIX VWITX VIPSX RPIBX PREMX FNMIX SHY IEI IEF TLH TLT "
            "SHV BIL GOVT TIP VGSH VGIT VGLT EDV LQD HYG JNK AGG BND MBB MUB EMB BNDX BWX IGOV VCIT VCLT VCSH",
    "raw material": "GLD IAU SLV PPLT PALL DBC GSG DJP USO BNO UNG UGA DBA DBB DBE DBO DBP DBS CORN WEAT SOYB "
                    "CANE CPER USCI PDBC GLTR PCRIX",
    "currency": "FXE FXY FXB FXF FXA FXC FXS UUP UDN CYB CEW",
    "real estate": "VNQ IYR RWX VNQI VGSIX",
    "country": "EWA EWC EWD EWG EWH EWI EWJ EWK EWL EWM EWN EWO EWP EWQ EWS EWT EWU EWW EWY EWZ EZA TUR "
               "INDA EPI FXI MCHI ASHR RSX THD EIDO EPHE EPOL EIS ECH EPU GREK EFA EEM VGK EZU VWO VEA VNM ARGT NORW",
    "stocks": "SPY VFINX IWM QQQ",
}
COINS = "btc eth xrp ltc bch xlm doge ada dash xmr etc zec neo eos trx link bnb xtz atom sol dot avax".split()
COUNTER = ["PINK", "EXPM", "OTCMKTS", "OTCGREY", "OTCBB", "OTCCE", "OTCQB", "OTCQX", "OTCD"]


def plan() -> pd.DataFrame:
    """Symbols to download, most useful first: ticker, group, exchange, startDate, endDate."""
    # "NA" and "NULL" are symbols, not missing values.
    full = pd.read_csv(d.SUPPORTED_TICKERS_URL, compression="zip", keep_default_na=False)
    kind = {t: k for k, names in OTHER.items() for t in names.split()}
    other = full[full["ticker"].isin(kind) & (full["priceCurrency"] == "USD")].drop_duplicates("ticker", keep="last")
    other = other.assign(group=other["ticker"].map(kind), rank=0.0)
    stock = full[(full["assetType"] == "Stock") & (full["startDate"] != "")]
    span = pd.to_datetime(stock["endDate"]) - pd.to_datetime(stock["startDate"])
    stock = stock[(span.dt.days >= 730) & ~stock["ticker"].isin([x[:-8] for x in os.listdir(HAVE)] + list(kind))]
    china = stock[stock["exchange"].isin(["SHE", "SHG"]) & (stock["priceCurrency"] == "CNY")
                  & stock["ticker"].str.match(r"^(60|68|00|30)\d{4}$")].assign(group="china")  # 15, 51, 56, 58: funds
    otc = stock[stock["exchange"].isin(COUNTER) & (stock["priceCurrency"] == "USD")]
    otc = otc[otc["ticker"].str.match(r"^[A-Z]{3,5}$") & ~otc["ticker"].str.match(r"^[A-Z]{4}[PWUROMN]$")]
    end = otc["ticker"].str.extract(r"^[A-Z]{4}([YF])$")[0]
    otc = otc.assign(group=end.map({"Y": "certificate", "F": "foreign_line"}).fillna("small"))
    parts = [other]
    for name, table in (("china", china), ("certificate", otc), ("small", otc), ("foreign_line", otc)):
        part = table[table["group"] == name].drop_duplicates("ticker", keep="last").sample(frac=1, random_state=0)
        # China and the certificates advance together; the two others wait.
        place = pd.Series(range(len(part)), part.index) / len(part)
        parts.append(part.assign(rank=place + {"small": 2, "foreign_line": 3}.get(name, 1)))
    return pd.concat(parts).sort_values("rank", kind="stable").reset_index(drop=True)


def valid(keys: list[str]) -> list[str]:
    """Keys that the vendor accepts for prices: its test page also says yes to a cancelled one."""
    url = f"{d.TIINGO_BASE_URL}/tiingo/crypto/prices?tickers=btcusd&startDate=2026-12-20&resampleFreq=1day"
    return [k for k in keys if requests.get(url, timeout=60, headers={"Authorization": f"Token {k}"}).ok]


def coins(keys: list[str]) -> None:
    """Daily prices of the cryptocurrencies, in dollars; the vendor gives at most about 5,000 rows a call."""
    for i, name in enumerate(COINS):
        path, rows = f"{OUT}/coins/{name}usd.parquet", []
        if os.path.exists(path):
            continue
        for start, end in (("2011-01-01", "2018-12-31"), ("2019-01-01", "2026-12-24")):
            r = requests.get(f"{d.TIINGO_BASE_URL}/tiingo/crypto/prices", timeout=60, headers={
                "Authorization": f"Token {keys[i % len(keys)]}"}, params={
                "tickers": name + "usd", "startDate": start, "endDate": end, "resampleFreq": "1day"})
            r.raise_for_status()
            rows += [x for part in r.json() for x in part["priceData"]]
        if rows:
            pd.DataFrame(rows).drop_duplicates("date").to_parquet(path, index=False)
        time.sleep(1)


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--count", action="store_true")
    a = p.parse_args()
    table = plan()
    count = table.groupby("group", sort=False).agg(
        symbols=("ticker", "size"), gone=("endDate", lambda x: (x < "2026-12-01").sum()), first=("startDate", "min"))
    print(count.to_string(), "\ntotal", len(table), flush=True)
    if a.count:
        return
    os.makedirs(f"{OUT}/coins", exist_ok=True)
    table.drop(columns="rank").to_csv(f"{OUT}/symbols.csv", index=False)
    progress, keys = d.ProgressTracker(f"{OUT}/progress.json"), valid(load_tiingo_keys())
    coins(keys)
    for _ in range(3):  # the symbols refused once are tried again
        left = table[[not progress.is_complete(t) for t in table["ticker"]]]
        if len(left):
            d.phase_prices(OUT, left, d.KeyRotator(keys), progress, end_date="2026-12-24", wait_on_rate_limit=True)


if __name__ == "__main__":
    main()
