"""Tests of the pretraining markets."""

import numpy as np
import pandas as pd

from scripts.build_pretrain import AFTER, LIVE, WARM, simulate


def tables(T: int) -> dict[str, pd.DataFrame]:
    g = np.random.default_rng(0)
    m = g.normal(size=T) * 0.01
    out = {"factors": pd.DataFrame(np.column_stack([m, m * 0, m * 0, m * 0]))}
    for k in ("industry", "value", "momentum"):
        out[k] = pd.DataFrame(m[:, None] + g.normal(size=(T, 12)) * 0.006)
    return out


def test_each_draw_is_whole_over_its_past_its_use_and_its_target() -> None:
    T = 3 * LIVE
    r = simulate(tables(T), 40, 0)
    assert r.shape == (T, 80) and np.isfinite(r).all()
    second = r[LIVE - WARM:2 * LIVE + AFTER, 40:]
    assert (second != 0).all()  # five years of past, the live years and the last target
    first, last = np.corrcoef(second[:WARM].T), np.corrcoef(second[WARM:].T)
    i = np.triu_indices(40, 1)
    assert np.corrcoef(first[i], last[i])[0, 1] > 0.8  # same companies before and during use
    third = r[2 * LIVE:, :40]
    other = np.corrcoef(third.T)
    assert np.corrcoef(np.corrcoef(r[:LIVE, :40].T)[i], other[i])[0, 1] < 0.6  # redrawn afterwards
