"""What the quick tests share: the stocks of a date, returns without the market, risks of PCA turned to be read."""

import duckdb
import numpy as np


class Stocks:
    """The daily file of America, one window at a time."""

    def __init__(self, path: str = "data/panels/market.npz") -> None:
        with np.load(path) as z:
            self.dates, self.ret, self.universe, self.reb, self.ticker = (
                z[k] for k in ("dates", "ret", "universe", "reb", "ticker"))

    def row(self, day: str) -> int:
        """First row on or after a day."""
        return int(np.searchsorted(self.dates, np.datetime64(day)))

    def held(self, k: int, most: int = 1500) -> np.ndarray:
        """Columns of the most traded stocks that may be held at row k, chosen before it."""
        s = self.universe[np.searchsorted(self.reb, k, side="right") - 1]
        return s[s >= 0][:most]

    def window(self, a: int, b: int, s: np.ndarray) -> np.ndarray:
        """Returns of rows a to b, wild ones cut, missing ones zero."""
        return np.clip(np.nan_to_num(self.ret[a:b][:, s]), -0.3, 0.3)


def without_market(r: np.ndarray, past: int) -> np.ndarray:
    """Returns less what the mean of the stocks explains, divided by their volatility; fitted on the past only."""
    base = np.hstack([np.ones((len(r), 1)), r.mean(1, keepdims=True)])
    own = r - base @ np.linalg.lstsq(base[:past], r[:past], rcond=None)[0]
    return own / (own[:past].std(0) + 1e-4)


def turn(v: np.ndarray, rounds: int = 60) -> np.ndarray:
    """Varimax rotation: the same space, axes that touch few stocks."""
    q = np.eye(v.shape[1])
    for _ in range(rounds):
        x = v @ q
        a, _, b = np.linalg.svd(v.T @ (x ** 3 - x * (x ** 2).mean(0)))
        q = a @ b
    return q


def risks(z: np.ndarray, n: int, turned: bool = True) -> np.ndarray:
    """Exposure of the stocks to n risks (stocks, n): main movements of z, of variance one, turned to be read."""
    size, axes = np.linalg.eigh(z.T @ z / len(z))
    v = axes[:, -n:] * np.maximum(size[-n:] - 1, 0) ** 0.5
    return v @ turn(v) if turned else v[:, ::-1]


def baskets(families: tuple[str, ...], since: str) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Known groups of K. French as one table: days, names, returns."""
    with duckdb.connect("data/world.duckdb", read_only=True) as db:
        t = db.execute("""select date, family || ' ' || name as what, ret from basket
                       where family in (select unnest(?)) and date >= ?::date""", [list(families), since]).df()
    t = t.pivot(index="date", columns="what", values="ret")
    return t.index.to_numpy().astype("datetime64[D]"), list(t.columns), t.to_numpy(float)
