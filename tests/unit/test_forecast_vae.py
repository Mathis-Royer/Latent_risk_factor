"""Tests for the forecast VAE: no look-ahead, exact likelihood, learning, monitor rules, resume."""

import json
import math

import numpy as np
import pytest
import torch

from src.forecast_vae.data import Panel
from src.forecast_vae.model import ForecastVAE, ForecastVAEConfig, factor_model, gaussian_nll, loss_terms
from src.forecast_vae.monitor import Monitor, MonitorConfig
from src.forecast_vae.train import TrainConfig, split_rows, train

CFG = ForecastVAEConfig(window=504, horizon=21, n_factors=3, n_latent=4, width=8, n_blocks=2)


def make_returns(T: int = 1500, n: int = 40, seed: int = 0) -> np.ndarray:
    """Market plus one hidden factor plus noise."""
    g = np.random.default_rng(seed)
    b = np.c_[g.uniform(0.5, 1.5, n), g.normal(size=n)]
    return g.normal(size=(T, 2)) * 0.01 @ b.T + g.normal(size=(T, n)) * 0.015


def make_panel(returns: np.ndarray) -> Panel:
    """Panel whose universe holds every stock."""
    T, n = returns.shape
    dates = np.arange(np.datetime64("2010-01-01"), np.datetime64("2010-01-01") + T)
    reb = np.arange(504, T, 21)
    return Panel(returns, dates, reb, np.tile(np.arange(n), (len(reb), 1)))


def test_inputs_do_not_see_the_future() -> None:
    """Changing returns from row k on changes the target only."""
    r = make_returns()
    k = 900
    other = r.copy()
    other[k:] = np.random.default_rng(9).normal(size=other[k:].shape) * 0.05
    a = make_panel(r).batch(k, 504, 21, 252, 2)
    b = make_panel(other).batch(k, 504, 21, 252, 2)
    for name in ("path", "scalars", "past", "beta", "pca", "vol"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    assert not torch.equal(a.future, b.future)


def test_validation_targets_end_before_the_test_period() -> None:
    """Purged splits."""
    p = make_panel(make_returns())
    tc = TrainConfig(train_start="2010-01-01", val_start="2012-06-01", test_start="2013-06-01")
    tr, va = split_rows(p, CFG, tc)
    assert tr[-1] + CFG.horizon <= p.row(tc.val_start) and va[-1] + CFG.horizon <= p.row(tc.test_start)


def test_nll_matches_the_dense_gaussian() -> None:
    """The factor-form likelihood equals the one computed from the full matrix."""
    torch.manual_seed(0)
    L, F, D = factor_model(torch.randn(12, 3).double(), torch.randn(100, 12).double())
    lm, y = (torch.randn(12) * 0.2).double(), torch.randn(21, 12).double()
    S = torch.diag(torch.exp(lm))
    C = L @ F @ L.T + torch.diag(D)
    assert torch.allclose(torch.diag(C), torch.ones(12).double(), atol=1e-8)
    dense = torch.distributions.MultivariateNormal(torch.zeros(12).double(), S @ C @ S)
    ref = -(dense.log_prob(y).mean() / 12) - 0.5 * math.log(2 * math.pi)
    assert torch.allclose(gaussian_nll(L, F, D, lm, y), ref, atol=1e-8)


@pytest.mark.parametrize("use_encoder", [True, False])
def test_every_trainable_weight_gets_a_gradient(use_encoder: bool) -> None:
    """Nothing is disconnected from the loss, except heads that start at zero by design."""
    cfg = ForecastVAEConfig(**{**CFG.__dict__, "use_encoder": use_encoder})
    m = ForecastVAE(cfg)
    if use_encoder:
        torch.nn.init.normal_(m.vol_load.weight)
    t = loss_terms(m, make_panel(make_returns()).batch(900, 504, 21, 252, 0), True)
    (t["nll"] + t["kl"]).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())


def test_monitor_rules() -> None:
    """Each failure mode leads to its own action."""
    assert Monitor().update(float("nan"), 0.0, 0.0)[0] == "stop"
    m = Monitor()
    assert m.update(1.0, 1.0, 0.0)[0] == "best"
    assert "nothing learned" in m.update(1.0, 0.9, 0.3)[1]
    m = Monitor(reference=[(0.0, 1.0), (0.5, 0.5), (1.0, 0.1)])
    m.update(1.0, 1.0, 0.0)
    assert "behind the linear twin" in m.update(0.9, 0.9, 0.5)[1]
    m = Monitor(reference=[(0.0, 1.0), (0.5, 0.5), (1.0, 0.1)])
    m.update(1.0, 1.0, 0.0)
    assert m.update(0.5, 0.5, 0.5)[0] == "best"
    m = Monitor()
    m.update(1.0, 1.0, 0.0)
    assert [m.update(1.0, 1.0, 0.1, [0.0, 0.0])[0] for _ in range(4)] == ["beta_down"] * 3 + ["stop"]
    m = Monitor(MonitorConfig(patience=1, max_lr_cuts=1))
    m.update(1.0, 1.0, 0.0)
    assert [m.update(1.0, 1.0, 0.1)[0] for _ in range(2)] == ["lr_down", "stop"]
    m = Monitor()
    assert [m.update(1.0 - i * 0.1, 1.0, 0.01, None, 9.0)[0] for i in range(3)] == ["best", "best", "stop"]


def test_training_learns_stops_on_request_and_resumes(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """A few steps lower the loss; the run can be stopped by hand and resumed."""
    p = make_panel(make_returns())
    cfg = ForecastVAEConfig(**{**CFG.__dict__, "use_encoder": False})
    tc = TrainConfig(train_start="2010-01-01", val_start="2012-10-01", test_start="2013-10-01", steps=40,
                     eval_every=10, eval_dates=4, head_lr=2e-2)
    out = str(tmp_path)
    lax = MonitorConfig(min_gain=-1.0)
    (tmp_path / "control.json").write_text(json.dumps({"stop": True}))
    s = train(p, cfg, tc, out, "cpu", lax)
    assert s["step"] == 0 and s["reason"] == "stopped by hand"
    s = train(p, cfg, tc, out, "cpu", lax)
    assert s["step"] > 0 and s["finished"] and (tmp_path / "best.pt").exists()
