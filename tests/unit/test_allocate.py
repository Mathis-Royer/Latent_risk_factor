"""Tests of the portfolios learned end to end."""

import numpy as np
import pytest
import torch

from scripts.train_cross_vae import sector_panel
from src.forecast_vae.allocate import CAP, Allocator, alloc_batch, alloc_loss, capped, risk_split, solve
from src.forecast_vae.cross import CrossConfig
from src.forecast_vae.data import Panel

LINEAR = CrossConfig(use_encoder=False)
NET = CrossConfig(stock_latent=False, bottleneck=20, local_links=True, dropout=0.0)


@pytest.fixture(scope="module")
def panel() -> Panel:
    return sector_panel(T=1800, n=60)[0]


def test_capped_weights_are_valid_and_differentiable() -> None:
    x = (torch.randn(80) * 3).requires_grad_()
    w = capped(x)
    assert abs(float(w.sum()) - 1) < 1e-5 and float(w.max()) <= CAP * 1.001 and float(w.min()) >= 0
    (w ** 2).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_risk_split_on_known_cases() -> None:
    lam, vec = torch.tensor([4.0, 1.0, 1.0]), torch.eye(3)
    lv, lb = risk_split(torch.tensor([1.0, 2.0, 2.0]) / 5, lam, vec)
    assert float(lb.exp()) == pytest.approx(3, abs=1e-3) and float(lv.exp()) == pytest.approx(12 / 25, abs=1e-4)


def test_solver_finds_the_balanced_answer() -> None:
    sd = torch.linspace(1, 3, 40)
    w = solve(torch.diag(sd ** 2), torch.zeros(40), steps=400)
    share = (w * sd) ** 2
    assert float(share.max() / share.sum()) < 0.05  # independent stocks: every one can carry a similar share


@pytest.mark.parametrize("cfg,free", [(LINEAR, False), (NET, False), (NET, True)])
def test_weights_valid_no_look_ahead_and_every_part_learns(panel: Panel, cfg: CrossConfig, free: bool) -> None:
    torch.manual_seed(0)
    m, k = Allocator(cfg, free), 1500
    b = alloc_batch(panel, k, cfg, "cpu")
    w = m(b.known)["w"]
    assert abs(float(w.sum()) - 1) < 1e-4 and float(w.max()) <= CAP * 1.001
    r = np.array(panel.r)
    r[k:] = 0.01 * np.random.default_rng(1).normal(size=r[k:].shape)
    other = Panel(r, panel.dates, panel.reb, panel.universe)
    assert torch.allclose(w, m(alloc_batch(other, k, cfg, "cpu").known)["w"], atol=1e-6)
    alloc_loss(m, b, 0.0)["loss"].backward()
    for name in ("base.mix", "lin_vol.weight") + (() if free else ("lin_cost.weight", "log_alpha")):
        g = dict(m.named_parameters())[name].grad
        assert g is not None and torch.isfinite(g).all() and (free or float(g.abs().sum()) > 0), name


@pytest.mark.parametrize("free", [False, True])
def test_can_learn_the_weights_of_one_date(panel: Panel, free: bool) -> None:
    torch.manual_seed(0)
    m, b = Allocator(NET, free), alloc_batch(panel, 1500, NET, "cpu")
    opt = torch.optim.Adam(m.parameters(), 5e-3)
    scores = []
    for _ in range(25):
        opt.zero_grad()
        t = alloc_loss(m, b, 0.0)
        t["loss"].backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        scores.append(float(t["score"].detach()))
    assert min(scores[-5:]) < scores[0] - 0.2
