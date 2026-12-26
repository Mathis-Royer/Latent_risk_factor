"""Two markets to pretrain on, from the daily portfolios of Kenneth French (1926 on, dead companies included).

Usage:
    python scripts/build_pretrain.py --kind real --output data/panels/pre_real.npz
    python scripts/build_pretrain.py --kind sim  --output data/panels/pre_sim.npz

real  the portfolios themselves: 49 industries, 100 size x value, 25 size x momentum
sim   500 invented stocks. What they share is real (market, industry, size-value and momentum moves of each day), what
      is their own is simulated: volatility that comes in waves (GARCH), fat tails, and small groups of close rivals.
      All stocks are redrawn every ten years, so that none can be remembered. Two banks of columns take turns: a new
      draw has five years of its own past before it is used.
Both stop at the end of 2015: nothing here comes from the years on which the models are judged.
"""

import argparse
import io
import os
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.build_panel import select_universe  # noqa: E402

FILES = {"industry": "49_Industry_Portfolios_daily", "value": "100_Portfolios_10x10_Daily",
         "momentum": "25_Portfolios_ME_Prior_12_2_Daily", "factors": "F-F_Research_Data_Factors_daily"}
END = "2015-12-31"
LIVE, WARM, AFTER = 2520, 1260, 63  # days a draw is used, days of past it needs, days of target after


def read_french(folder: str, name: str) -> pd.DataFrame:
    """First table of a daily file (value-weighted returns), in decimals, NaN where missing."""
    with zipfile.ZipFile(os.path.join(folder, FILES[name] + ".zip")) as z:
        lines = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    first = next(i for i, x in enumerate(lines) if x[:8].strip().isdigit() and len(x.split(",")[0].strip()) == 8)
    last = first
    while last < len(lines) and lines[last][:8].isdigit():
        last += 1
    df = pd.read_csv(io.StringIO("\n".join([lines[first - 1], *lines[first:last]])), index_col=0)
    df.index = pd.to_datetime(df.index.astype(str))
    df.columns = [f"{name} {c.strip()}" for c in df.columns]
    return df.where(df > -99).loc[:END] / 100


def universes(r: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Refresh rows, and the series usable at each of them (listed for two years, no near duplicates)."""
    reb = np.arange(504, len(r), 21)
    out = np.full((len(reb), n), -1, np.int32)
    one = np.ones_like(r)
    for i, k in enumerate(reb):
        s = select_universe(r, one, one, int(k), n)
        out[i, : len(s)] = np.sort(s)
    return reb, out


def simulate(tables: dict[str, pd.DataFrame], n: int, seed: int) -> np.ndarray:
    """
    Invented stocks around the real common moves of each day.

    :param tables (dict): French returns on the same dates
    :param n (int): Stocks
    :param seed (int): Random seed

    :return r (np.ndarray): Daily returns (T, 2 n), one bank of n columns per half
    """
    g = np.random.default_rng(seed)
    market = (tables["factors"].iloc[:, 0] + tables["factors"].iloc[:, 3]).to_numpy()
    shared = {k: tables[k].sub(market, axis=0).to_numpy() for k in ("industry", "value", "momentum")}
    T = len(market)
    wave = np.asarray(pd.Series(market).ewm(halflife=30).std().bfill())
    wave = (wave / np.asarray(pd.Series(wave).rolling(2520, min_periods=1).mean())) ** 0.6
    r = np.zeros((T, 2 * n), np.float32)
    for j, live in enumerate(range(0, T, LIVE)):
        a, b = max(0, live - WARM), min(live + LIVE + AFTER, T)
        bank = slice((j % 2) * n, (j % 2 + 1) * n)
        m, days = market[a:b], b - a
        x = np.outer(m, np.clip(g.normal(1.0, 0.35, n), 0.2, 2.2))
        group = np.zeros(n, int)
        for name, size in (("industry", (1.0, 0.35)), ("value", (0.6, 0.4)), ("momentum", (0.5, 0.4))):
            table = shared[name][a:b]
            usable = np.flatnonzero(np.isfinite(table).mean(0) > 0.98)
            pick = usable[g.integers(0, len(usable), n)]
            x += np.nan_to_num(table[:, pick]) * g.normal(*size, n)
            if name == "industry":
                group = pick * 1000 + g.integers(0, 3, n)  # close rivals inside an industry
        ids, rivals = np.unique(group, return_inverse=True)
        level = np.exp(g.normal(np.log(0.0115), 0.40, n))  # own daily volatility
        close = g.uniform(0.0, 0.8, n)  # part of the own risk shared with rivals
        z = g.standard_t(5, (days, n)) / (5 / 3) ** 0.5
        zg = g.standard_t(5, (days, len(ids))) / (5 / 3) ** 0.5
        own = close ** 0.5 * zg[:, rivals] + (1 - close) ** 0.5 * z
        h = np.ones(n)
        for t in range(days):
            e = own[t] * h ** 0.5
            x[t] += level * wave[a + t] * e
            h = 0.03 + 0.07 * np.minimum(e ** 2, 25) + 0.90 * h
        r[a:b, bank] = np.clip(x, -0.6, 0.6)
    return r


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kind", choices=["real", "sim"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--folder", default="data/external/french")
    p.add_argument("--n-stocks", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    tables = {k: read_french(a.folder, k) for k in FILES}
    days = sorted(set.intersection(*(set(t.index) for t in tables.values())))
    tables = {k: t.loc[days] for k, t in tables.items()}
    if a.kind == "real":
        r = pd.concat([tables[k] for k in ("industry", "value", "momentum")], axis=1).to_numpy(np.float32)
        reb, universe = universes(r, r.shape[1])
    else:
        r = simulate(tables, a.n_stocks, a.seed)
        reb = np.arange(504, len(r), 21)
        universe = np.arange(a.n_stocks, dtype=np.int32) + (reb[:, None] // LIVE % 2) * a.n_stocks
    dates = np.array(days, "datetime64[D]")
    np.savez_compressed(a.output, returns=r, dates=dates, reb=reb, universe=universe,
                        permno=np.arange(r.shape[1]))
    size = (universe >= 0).sum(1)
    print(f"{a.output}: {len(r)} days, {dates[0]} to {dates[-1]}, {size.min()}-{size.max()} series")


if __name__ == "__main__":
    main()
