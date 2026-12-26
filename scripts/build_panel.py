"""Rules shared by the builders: exchange test symbols, and the choice of the most traded stocks at a date."""

import re

import numpy as np

# Symbols the exchanges use to test their systems: random prices, heavy volume, no company behind.
TEST_SYMBOL = re.compile(r"^(Z[A-Z]ZZT|[ACMNP]TEST(-\w+)?|TEST\d*|ZTE?ST|ZBZX|ZXYZ(-\w+)?|CB[OX]|IGZ)$")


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
