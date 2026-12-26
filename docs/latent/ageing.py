"""How fast do the links between stocks change, and is an old memory worth keeping? Nothing is trained.

    python docs/latent/ageing.py

Every 63 days from 2005 to 2026, 500 stocks with ten years of past, market removed. Agreement (correlation) between the
links measured in the past and those of the next 63 days.
"""

import numpy as np

AHEAD, STOCKS = 63, 500


def links(r: np.ndarray) -> np.ndarray:
    """Correlations between stocks once the market is removed, as one row of numbers."""
    z = r - r.mean(0)
    f = z.mean(1, keepdims=True)
    z = z - f @ (f.T @ z) / (f ** 2).sum()
    z /= (z ** 2).sum(0) ** 0.5 + 1e-9
    return (z.T @ z)[np.triu_indices(z.shape[1], 1)]


def main() -> None:
    """Print the agreement by length of memory and by age, on all quarters and on those of the great falls."""
    with np.load("data/panels/market.npz") as z:
        dates, ret, universe, reb = (z[k] for k in ("dates", "ret", "universe", "reb"))
    r, rng = np.clip(np.nan_to_num(ret), -0.3, 0.3), np.random.default_rng(0)
    start, rows, fall = int(np.searchsorted(dates, np.datetime64("2005-01-10"))), {}, []
    for k in range(start, len(dates) - AHEAD, AHEAD):
        s = universe[np.searchsorted(reb, k, "right") - 1]
        s = s[s >= 0]
        s = s[np.isfinite(ret[k - 2520:k][:, s]).mean(0) > 0.98]
        s = rng.choice(s, min(STOCKS, len(s)), False)
        truth, x = links(r[k:k + AHEAD][:, s]), r[:, s]
        fall.append(np.prod(1 + x[k:k + AHEAD].mean(1)) < 0.9)

        def agree(guess: np.ndarray, with_: np.ndarray = truth) -> float:
            return float(np.corrcoef(guess, with_)[0, 1])
        for days in (63, 126, 252, 504, 1260, 2520):
            rows.setdefault(("memory", days), []).append(agree(links(x[k - days:k])))
        for half in (126, 252, 504, 1260):
            w = 0.5 ** (np.arange(2520, 0, -1) / half / 2)[:, None]  # half of the weight of a day after `half` days
            rows.setdefault(("fading memory, half after", half), []).append(agree(links(x[k - 2520:k] * w)))
        for age in (0, 5, 21, 63, 126, 252, 504, 1260):
            rows.setdefault(("two years of memory, aged", age), []).append(agree(links(x[k - age - 504:k - age])))
        worst = x[k - 2520:k].mean(1)
        rows.setdefault(("worst tenth of days of ten years", 252), []).append(
            agree(links(x[k - 2520:k][worst < np.quantile(worst, 0.1)])))
        both = links(x[k - 504:k]) + 0.5 * links(x[k - 2520:k])
        rows.setdefault(("two years, plus half of ten years", 0), []).append(agree(both))
    bad = np.array(fall)
    print(f"{len(bad)} quarters, of which {bad.sum()} with a fall of more than 10 %")
    print("what | days | all quarters | quarters of great falls | spread of the mean")
    for (what, days), v in rows.items():
        x = np.array(v)
        print(f"{what} | {days} | {x.mean():.3f} | {x[bad].mean():.3f} | {x.std() / len(x) ** 0.5:.3f}")
    m = {key: np.mean(v) for key, v in rows.items()}
    print(f"KEY agreement: ten equal years {m['memory', 2520]:.3f}, fading over a year "
          f"{m['fading memory, half after', 252]:.3f}; links three months old lose "
          f"{1 - m['two years of memory, aged', 63] / m['two years of memory, aged', 0]:.0%}, one year old "
          f"{1 - m['two years of memory, aged', 252] / m['two years of memory, aged', 0]:.0%}")


if __name__ == "__main__":
    main()
