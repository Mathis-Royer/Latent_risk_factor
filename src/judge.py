"""Is a Sharpe ratio still convincing once we count how many trials were made to find it?"""

import numpy as np
from scipy.stats import kurtosis, norm, skew

EULER = 0.5772156649


def deflated_sharpe(gain: np.ndarray, trials: int, spread: float | None = None) -> float:
    """
    Probability that the true Sharpe ratio exceeds what luck alone gives to the best of several trials.

    Bailey and Lopez de Prado, The Deflated Sharpe Ratio, 2014. Trials that resemble each other count for less than
    their number: with all of them the answer is severe.

    :param gain (np.ndarray): Returns above the reference, one per period
    :param trials (int): Number of trials made, this one included
    :param spread (float | None): Standard deviation of the Sharpe ratios of the trials, per period; by default the one
        that worthless trials would have

    :return probability (float): Between 0 and 1; 0.95 is the usual bar
    """
    n, s = len(gain), gain.mean() / gain.std(ddof=1)
    wide = float(n) ** -0.5 if spread is None else spread
    luck = 0.0
    if trials > 1:
        luck = wide * ((1 - EULER) * norm.ppf(1 - 1 / trials) + EULER * norm.ppf(1 - 1 / (trials * np.e)))
    doubt = 1 - skew(gain) * s + (kurtosis(gain, fisher=False) - 1) / 4 * s ** 2
    return float(norm.cdf((s - luck) * (n - 1) ** 0.5 / doubt ** 0.5))
