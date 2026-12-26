"""Read data/world.duckdb: any set of assets as wide tables, in the format of src/risknet/data.py (Market)."""

import os

import duckdb
import numpy as np

PATH = "data/world.duckdb"


def query(sql: str, path: str = PATH) -> dict:
    """Columns of the answer to a question asked in SQL."""
    with duckdb.connect(path, read_only=True) as db:
        return db.execute(sql).fetchnumpy()


def panel(where: str, output: str, floor: float = 1e6, path: str = PATH) -> str:
    """
    Write the usable assets that satisfy a condition as one table per quantity, days in rows.

    :param where (str): Condition on the table asset, such as "family = 'china'"
    :param output (str): File to write
    :param floor (float): Dollars traded a day (median of 63 days) for an asset to be held
    :param path (str): Database

    :return output (str): The file, read by Market(output)
    """
    from scripts.build_market import HISTORY, REFRESH, choose  # pylint: disable=import-outside-toplevel

    asset = query(f"select id, symbol from asset where usable and ({where}) order by id", path)
    t = query(f"""select date, id, ret, night, close as price, dollars, 0.5 * ln(high / greatest(low, 1e-9)) ** 2
            - 0.386 * ln(close / greatest(open, 1e-9)) ** 2 + ln(1 + greatest(night, -0.99)) ** 2 as span
        from price where id in (select id from asset where usable and ({where}))""", path)
    ids, day = asset["id"], t["date"].astype("datetime64[D]")
    days, count = np.unique(day, return_counts=True)
    usual = np.array([np.median(count[max(0, i - 20):i + 21]) for i in range(len(count))])
    days = days[(count >= 0.6 * usual) & (count >= 30)]
    row, col = np.searchsorted(days, day), np.searchsorted(ids, t["id"])
    ok = days[np.minimum(row, len(days) - 1)] == day
    wide = {}
    for name in ("ret", "night", "price", "dollars", "span"):
        wide[name] = np.full((len(days), len(ids)), np.nan, np.float32)
        wide[name][row[ok], col[ok]] = np.ma.filled(t[name].astype(np.float32), np.nan)[ok]
    reb = np.arange(HISTORY + 1, len(days), REFRESH)
    sets = [choose(wide["ret"], wide["dollars"], int(k), floor) for k in reb]
    universe = np.full((len(reb), max(map(len, sets))), -1, np.int32)
    for i, s in enumerate(sets):
        universe[i, :len(s)] = s
    os.makedirs(os.path.dirname(output), exist_ok=True)
    np.savez(output, dates=days, reb=reb, universe=universe, permno=ids, ticker=asset["symbol"].astype(str), **wide)
    return output
