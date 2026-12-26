"""Hidden days and library: what the model sees must not hold what it is asked to find."""

import numpy as np
import pytest
import torch

from src.risknet.data import HORIZON, LONG, Market
from src.risknet.model import Config, build, gaussian_loss, library_kernels


@pytest.fixture(scope="module", name="market")
def _market(tmp_path_factory: pytest.TempPathFactory) -> Market:
    """150 stocks, 900 days, one common movement."""
    g, days, n = np.random.default_rng(0), 900, 150
    ret = (0.01 * g.standard_normal((days, 1)) + 0.02 * g.standard_normal((days, n))).astype(np.float32)
    path = tmp_path_factory.mktemp("m") / "m.npz"
    reb = np.arange(510, 700, 21)
    np.savez(path, dates=np.arange(days) + np.datetime64("2000-01-01"), reb=reb, permno=np.arange(n),
             universe=np.tile(np.arange(n), (len(reb), 1)), ticker=np.arange(n).astype(str), ret=ret, night=ret / 3,
             price=np.full_like(ret, 20), dollars=np.full_like(ret, 1e7), span=ret ** 2 + 1e-6)
    return Market(str(path))


def test_hidden_days_are_not_shown(market: Market) -> None:
    """The target is the same as in the usual batch, and the window holds nothing of it."""
    who = [np.arange(100)] * 2
    plain, hidden = market.batch(np.array([1, 3]), who), market.batch(np.array([1, 3]), who, after=42)
    assert torch.equal(plain.y, hidden.y) and torch.equal(plain.x, hidden.x)
    gap = slice(LONG - HORIZON - 42, LONG - 42)
    assert hidden.e[:, gap].abs().max() == 0 and hidden.night[:, gap].abs().max() == 0
    assert hidden.day[:, gap].abs().max() == 0 and hidden.market[:, gap].abs().max() == 0
    assert torch.equal(hidden.e[:, :gap.start], plain.e[:, HORIZON + 42:])  # the past, further back
    after = market.e[LONG + market.reb[1] + HORIZON:][:42, :100]
    assert torch.equal(hidden.e[0, -42:], after)
    assert plain.e.abs().sum() > 0 and market.e[-1].abs().sum() > 0


def test_library_stops_at_the_date(market: Market) -> None:
    """Changing the returns after a date changes nothing to the memory read at that date."""
    market.remember()
    who = [np.arange(150)]
    old = market.batch(np.array([2]), who)
    keep = market.e.clone()
    market.e[LONG + int(market.reb[2]):] = 0.3
    market.remember()
    assert torch.allclose(old.old, market.batch(np.array([2]), who).old)
    market.e = keep
    market.remember()
    K = library_kernels(old)
    assert torch.linalg.eigvalsh(K.double()).min() > -1e-4
    assert torch.allclose(torch.diagonal(K, dim1=2, dim2=3), torch.ones(1, 2, 150))


def test_every_pilot_model_gives_correlations(market: Market) -> None:
    """Valid matrices, and a gradient that reaches the weights."""
    b = market.draw(np.arange(4), 2, 80, np.random.default_rng(0), after=42)
    for cfg in (Config(library=True), Config(latent=16), Config(latent=16, sample=True, kl_weight=0.05)):
        torch.manual_seed(0)
        model = build(cfg)
        C = model(b).C
        assert torch.linalg.eigvalsh(C.detach().double()).min() > -1e-4
        gaussian_loss(C, b.y).mean().backward()
        assert model.mix.grad.abs().sum() > 0
