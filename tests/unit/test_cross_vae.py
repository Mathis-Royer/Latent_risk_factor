"""Tests for the cross-sectional VAE: no look-ahead, valid matrices, starts as its twin, sees who moves together."""

import numpy as np
import pytest
import torch

from src.forecast_vae.cross import CrossConfig, CrossVAE, cross_batch, cross_loss, dense_nll
from src.forecast_vae.data import Panel
from src.forecast_vae.train import TrainConfig, train
from src.forecast_vae.monitor import MonitorConfig

CFG = CrossConfig(horizon=21, width=16, n_heads=2)


def make_panel(change_from: int | None = None) -> Panel:
    """Market, four hidden sectors and noise."""
    g = np.random.default_rng(0)
    r = g.normal(size=(1500, 1)) * 0.01 + (g.normal(size=(1500, 4)) * 0.01)[:, np.arange(40) % 4]
    r = r + g.normal(size=r.shape) * 0.012
    if change_from:
        r[change_from:] = np.random.default_rng(1).normal(size=r[change_from:].shape) * 0.05
    dates = np.arange(np.datetime64("2010-01-01"), np.datetime64("2010-01-01") + 1500)
    reb = np.arange(504, 1500, 21)
    return Panel(r, dates, reb, np.tile(np.arange(40), (len(reb), 1)))


def test_inputs_do_not_see_the_future() -> None:
    """Changing returns from row k on changes the target only."""
    a, b = (cross_batch(p, 900, CFG, "cpu") for p in (make_panel(), make_panel(900)))
    for name in ("kernels", "links", "scalars", "state", "beta", "vol"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    assert not torch.equal(a.future, b.future)


@pytest.mark.parametrize("bottleneck,local", [(0, False), (8, False), (8, True)])
@pytest.mark.parametrize("encoder", [True, False])
def test_matrix_is_always_a_valid_correlation(encoder: bool, bottleneck: int, local: bool) -> None:
    """Unit diagonal, symmetric, positive definite, and equivariant to the order of stocks."""
    torch.manual_seed(0)
    options = {"use_encoder": encoder, "bottleneck": bottleneck, "local_links": local}
    m = CrossVAE(CrossConfig(**{**CFG.__dict__, **options})).eval()
    for q in m.parameters():
        torch.nn.init.normal_(q, std=1.0)
    p, perm = make_panel(), np.random.default_rng(0).permutation(40)
    with torch.no_grad():
        C = m.correlation(cross_batch(p, 900, CFG, "cpu"), False)[0]
        D = m.correlation(cross_batch(p, 900, CFG, "cpu", perm), False)[0]
    assert torch.allclose(torch.diag(C), torch.ones(40)) and torch.allclose(C, C.T, atol=1e-6)
    assert torch.linalg.eigvalsh(C.double())[0] > 0
    assert torch.allclose(C[perm][:, perm], D, atol=1e-3)


def test_likelihood_matches_torch() -> None:
    """Same value as the reference implementation."""
    C = torch.tensor([[1.0, 0.4], [0.4, 1.0]]).double()
    x = torch.randn(7, 2).double()
    ref = -torch.distributions.MultivariateNormal(torch.zeros(2).double(), C).log_prob(x).mean() / 2
    assert torch.allclose(dense_nll(C, x), ref - 0.5 * np.log(2 * np.pi), atol=1e-5)


def test_starts_close_to_its_twin_and_trains(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """Copied twin weights give nearly the twin's error; every weight receives a gradient; training runs."""
    p, b = make_panel(), cross_batch(make_panel(), 900, CFG, "cpu")
    twin = CrossVAE(CrossConfig(**{**CFG.__dict__, "use_encoder": False}))
    m = CrossVAE(CFG)
    m.load_state_dict(twin.state_dict(), strict=False)
    a, c = (cross_loss(x.eval(), b, False)["nll"].item() for x in (twin, m))
    assert abs(a - c) < 5e-3
    for q in m.parameters():
        torch.nn.init.normal_(q, std=0.3)
    t = cross_loss(m.train(), b, True)
    (t["nll"] + t["kl"]).backward()
    assert all(q.grad is not None and q.grad.abs().sum() > 0 for q in m.parameters())
    tc = TrainConfig(train_start="2010-01-01", val_start="2012-10-01", test_start="2013-10-01", steps=20,
                     eval_every=10, eval_dates=3)
    s = train(p, CFG, tc, str(tmp_path), "cpu", MonitorConfig(min_gain=-1.0))
    assert s["finished"] and (tmp_path / "best.pt").exists()


def test_bottleneck_is_the_only_way_to_the_decoder() -> None:
    """Off-diagonal links are rebuilt from the exposures alone, and gradients reach the encoder through them."""
    torch.manual_seed(0)
    m = CrossVAE(CrossConfig(**{**CFG.__dict__, "bottleneck": 6, "stock_latent": False}))
    b = cross_batch(make_panel(), 900, CFG, "cpu")
    with torch.no_grad():
        C, kl, z = m.correlation(b, False)
    off = C - torch.diag(torch.diag(C))
    assert z.shape == (40, 6) and kl.shape == (6,)
    lam = torch.linalg.eigvalsh((C - torch.eye(40)).double())
    assert (lam > 1e-4).sum() <= 6 and off.abs().max() > 0.05
    m.load_mix.data.fill_(0.0)
    t = cross_loss(m, b, True)
    (t["nll"] + t["kl"]).backward()
    g = m.pair[0].weight.grad
    assert g is not None and torch.isfinite(g).all() and g.abs().sum() > 0
