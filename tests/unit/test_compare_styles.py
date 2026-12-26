"""Tests of the portfolios balanced over named factors."""

import numpy as np

from scripts.compare_styles import named_risks, solve_styles, torsion


def test_torsion_gives_uncorrelated_factors_close_to_the_originals() -> None:
    g = np.random.default_rng(0)
    f = g.normal(size=(5000, 3)) @ np.array([[1, 0.5, 0], [0, 1, 0.3], [0, 0, 1]])
    f = f - f.mean(0)
    h = f @ torsion(f.T @ f / len(f)).T
    c = np.corrcoef(h.T)
    assert np.abs(c - np.eye(3)).max() < 1e-8
    assert min(np.corrcoef(h[:, i], f[:, i])[0, 1] for i in range(3)) > 0.9


def test_named_risks_recover_exposures_and_variance() -> None:
    g = np.random.default_rng(0)
    f, true = g.normal(size=(20000, 6)) * 0.01, g.normal(size=(8, 6))
    r = f @ true.T + g.normal(size=(20000, 8)) * 0.02
    A, D = named_risks(r, f)
    assert np.abs(A / 0.01 - true).max() < 0.1 and np.abs(D / 0.02 ** 2 - 1).max() < 0.05
    var = np.full(8, 0.03 ** 2)
    A, D = named_risks(r, f, var)
    assert np.allclose((A ** 2).sum(1) + D, var)


def test_strict_solution_is_more_even_than_equal_weight() -> None:
    g = np.random.default_rng(0)
    A = np.column_stack([np.ones(60), g.normal(size=(60, 5)) * 0.8]) * 0.01
    D = np.full(60, 0.02 ** 2)

    def even(w: np.ndarray) -> float:
        c = np.append((A.T @ w) ** 2, (w ** 2 * D).sum())
        q = c / c.sum()
        return float(np.exp(-(q * np.log(q + 1e-12)).sum()))
    w = solve_styles(A, D, True).numpy()
    assert abs(w.sum() - 1) < 1e-4 and w.max() < 0.0501
    assert even(w) > 2 * even(np.full(60, 1 / 60))
