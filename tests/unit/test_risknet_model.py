"""Inputs, models, portfolios and tables of src/risknet on a small artificial market."""

import csv
from argparse import Namespace
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import evaluate_risknet
from src.risknet import portfolio
from src.risknet.classic import pca, shrinkage
from src.risknet.data import HORIZON, Batch, Market
from src.risknet.model import (Config, Forecast, RiskNet, build, gaussian_loss, main_directions, soft_cut,
                               student_bound)
from src.risknet.train import Recipe, fit

DAYS, STOCKS = 1700, 60


@pytest.fixture(scope="module")
def path(tmp_path_factory: pytest.TempPathFactory) -> str:
    g = np.random.default_rng(0)
    links = np.concatenate([np.ones((STOCKS, 1)), np.eye(3)[np.arange(STOCKS) % 3]], 1)
    ret = 0.01 * (g.normal(size=(DAYS, 4)) @ links.T * 0.5 + g.normal(size=(DAYS, STOCKS))).astype(np.float32)
    reb = np.arange(505, DAYS, 5)
    out = tmp_path_factory.mktemp("market") / "market.npz"
    np.savez(out, dates=np.datetime64("2000-01-03") + np.arange(DAYS), reb=reb, ret=ret, night=ret / 3,
             universe=np.tile(np.arange(STOCKS), (len(reb), 1)), permno=np.arange(10000, 10000 + STOCKS),
             ticker=np.array([f"S{i}" for i in range(STOCKS)]), price=np.full_like(ret, 20), span=ret ** 2,
             dollars=np.full_like(ret, 1e7))
    return str(out)


@pytest.fixture(scope="module")
def market(path: str) -> Market:
    return Market(path)


@pytest.fixture(scope="module")
def batch(market: Market) -> Batch:
    return market.batch(np.array([100, 200]), [np.arange(50), np.arange(50) + 5])


def test_inputs_do_not_read_the_future(path: str, market: Market, tmp_path: Path) -> None:
    with np.load(path) as z:
        changed = {k: z[k].copy() for k in z.files}
    k = int(changed["reb"][150])
    for name in ("ret", "night", "span", "price", "dollars"):
        changed[name][k:] = np.random.default_rng(1).uniform(0, 0.1, changed[name][k:].shape)
    np.savez(tmp_path / "other.npz", **changed)  # type: ignore[arg-type]
    a, b = market.whole(150), Market(str(tmp_path / "other.npz")).whole(150)
    for name in ("e", "night", "market", "day", "x", "state"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    assert not torch.equal(a.y, b.y)


def test_held_out_companies_are_never_drawn(market: Market) -> None:
    seen = market.draw(np.arange(100), 4, 1000, np.random.default_rng(0))
    assert 0 < market.witness.sum() < STOCKS / 2
    assert seen.x.shape[1] == STOCKS - market.witness.sum()
    assert market.draw(np.arange(100), 4, 1000, np.random.default_rng(0), top=20).x.shape[1] <= 20


def test_grid_keeps_the_target_inside_the_period(market: Market) -> None:
    g = market.grid("2002-01-01", "2003-06-01")
    end = np.searchsorted(market.dates, np.datetime64("2003-06-01"))
    assert market.reb[g[-1]] + HORIZON <= end < market.reb[g[-1] + 1] + HORIZON


@pytest.mark.parametrize("cfg", [
    Config(attention=False), Config(), Config(latent=8), Config(quarters=True),
    Config(memory="learned"), Config(cleaner=True),
    Config(latent=8, links=True, sample=True), Config(latent=8, student=True),
    Config(scales=("daily", "weekly", "monthly"), state=True)])
def test_every_model_gives_valid_correlations(batch: Batch, cfg: Config) -> None:
    torch.manual_seed(0)
    net = build(cfg)
    for p in net.parameters():
        p.data += 0.1 * torch.randn_like(p)
    f = net(batch, sample=True)
    C = f.C.detach().double()
    assert torch.allclose(torch.diagonal(C, dim1=1, dim2=2), torch.ones(2, 50).double())
    assert torch.allclose(C, C.transpose(1, 2)) and torch.linalg.eigvalsh(C).min() > 0
    y = batch.y
    loss = student_bound(f, net.get_parameter("load_tail_risk"), y) if cfg.student else gaussian_loss(f.C, y)
    loss.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


def test_a_stock_that_never_moves_does_not_break_the_training(batch: Batch) -> None:
    still = replace(batch, night=batch.night.clone())
    still.night[:, :, 3] = 0
    net = build(Config(memory="learned"))
    gaussian_loss(net(still).C, still.y).sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


def test_the_order_of_the_stocks_does_not_matter(batch: Batch) -> None:
    torch.manual_seed(0)
    net, p = RiskNet(Config()).eval(), torch.randperm(50)
    moved = replace(batch, e=batch.e[:, :, p], night=batch.night[:, :, p], x=batch.x[:, p])
    assert torch.allclose(net(batch).C[:, p][:, :, p], net(moved).C, atol=0.02)


def test_network_starts_as_the_linear_model(batch: Batch) -> None:
    torch.manual_seed(0)
    linear, net = RiskNet(Config(attention=False)), RiskNet(Config())
    net.load_state_dict(linear.state_dict(), strict=False)
    assert torch.allclose(linear(batch).C, net.eval()(batch).C, atol=0.02)


def test_hand_written_gradients(batch: Batch) -> None:
    C = pca(batch, 4, 252).double()

    def error(C: torch.Tensor) -> torch.Tensor:
        S = batch.y.double().transpose(1, 2) @ batch.y.double() / HORIZON
        return (torch.logdet(C) + (torch.linalg.inv(C) * S).sum((1, 2))) / 100

    def even(C: torch.Tensor) -> torch.Tensor:
        y = batch.y.double()
        return (torch.logdet(C) / 50 + ((y @ torch.linalg.inv(C) * y).sum(2) / 50).log().mean(1)) / 2
    for ours, plain in ((gaussian_loss, error), (partial(gaussian_loss, even=True), even)):
        a, b = C.clone().requires_grad_(), C.float().requires_grad_()
        x, y = plain(a), ours(b, batch.y)
        x.sum().backward()
        y.sum().backward()
        assert a.grad is not None and b.grad is not None
        assert torch.allclose(x.float(), y, atol=1e-4)
        assert torch.allclose((a.grad + a.grad.transpose(1, 2)).float() / 2, b.grad, atol=1e-4)


def test_with_gaussian_tails_the_factor_vae_is_the_plain_factor_model(batch: Batch) -> None:
    L = torch.randn(2, 50, 4, generator=torch.Generator().manual_seed(0)).double() * 0.2
    C = L @ L.transpose(1, 2) + torch.diag_embed(1 - L.pow(2).sum(2))
    f = Forecast(C, L[:, :0, 0], L, torch.full((2, 50), 1e4).double())
    bound = student_bound(f, torch.full((4,), 1e4).double(), batch.y.double(), 50)
    assert torch.allclose(bound.float(), gaussian_loss(C.float(), batch.y), atol=2e-3)


def test_directions_and_soft_cut(batch: Batch) -> None:
    z = batch.e[:, -252:]
    K = z.transpose(1, 2) @ z / 252
    lam, v = torch.linalg.eigh(K)
    ours, u = main_directions(K, 4)
    assert torch.allclose(ours, lam[:, -4:].flip(1), rtol=1e-3)
    assert torch.allclose(u.transpose(1, 2) @ u, torch.eye(4).expand(2, -1, -1), atol=1e-4)
    cut = (v * (lam ** 2 / (lam + 0.5))[:, None]) @ v.transpose(1, 2)
    assert torch.allclose(soft_cut(K, torch.tensor([0.5, 0.5])), cut, atol=1e-4)


def test_classical_estimators_find_the_groups(batch: Batch) -> None:
    group = torch.arange(50) % 3
    same = (group[:, None] == group) & ~torch.eye(50, dtype=torch.bool)
    for C in (pca(batch, 4, 1260)[0], shrinkage(batch, 1260)[0]):
        assert C[same].mean() > C[group[:, None] != group].mean() + 0.1


def test_portfolios_respect_their_limits() -> None:
    g = torch.Generator().manual_seed(0)
    L = torch.randn(2, 80, 5, generator=g) * 0.3 + 0.3
    S = L @ L.transpose(1, 2) + torch.eye(80)
    gain, cap = torch.randn(80, 3, generator=g).expand(2, -1, -1), torch.full((80, 1), 0.05)
    w = portfolio.hedged(S, gain, cap)
    assert w.sum(1).abs().max() < 1e-3 and torch.allclose(w.abs().sum(1), torch.full((2, 3), 2.0))
    assert w.abs().max() < 0.052 and ((w * gain).sum(1) > 0).all()
    few = portfolio.compact(S, gain[:, :, :1], cap, w[:, :, :1], 50)
    assert (few != 0).sum(1).max() <= 50 and few.sum(1).abs().max() < 1e-3
    assert torch.allclose(few.abs().sum(1), torch.full((2, 1), 2.0))
    index = torch.full((80,), 1 / 80)
    x = portfolio.indexed(S, gain[:, :, :1], cap, index, 0.1) - index[:, None]
    assert torch.allclose((x * (S @ x)).sum(1).sqrt(), torch.full((2, 1), 0.1), rtol=0.05) and (x + 1 / 80).min() >= 0
    for w in (portfolio.prudent(S, cap), portfolio.balanced(S, cap)):
        assert torch.allclose(w.sum(1), torch.ones(2, 1), atol=1e-4) and w.max() < 0.0501 and w.min() >= 0
    p, even = portfolio.prudent(S, cap), index[None, :, None]
    assert ((p * (S @ p)).sum(1) <= (even * (S @ even)).sum(1)).all()


def test_models_solved_together_do_not_mix() -> None:
    g = torch.Generator().manual_seed(1)
    L = torch.randn(3, 60, 4, generator=g) * torch.tensor([0.2, 0.5, 0.9])[:, None, None]
    S, gain = L @ L.transpose(1, 2) + torch.eye(60), torch.randn(60, 2, generator=g).expand(3, -1, -1)
    cap = torch.full((60, 1), 0.06)
    together = portfolio.hedged(S, gain, cap)
    alone = torch.cat([portfolio.hedged(S[i:i + 1], gain[i:i + 1], cap) for i in range(3)])
    assert torch.allclose(together, alone, atol=2e-3)


def test_saved_stocks_are_found_by_number(market: Market) -> None:
    assert market.columns(np.append(market.permno[[3, 0]], -5)).tolist() == [3, 0, -1]


def test_from_models_to_tables(path: str, market: Market, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    grid = market.grid("2001-01-01", "2003-06-01")
    for arm, cfg in (("linear", Config(attention=False)), ("attention", Config())):
        fit(market, cfg, grid, Recipe(steps=2, dates=2, stocks=40), 0, None, str(tmp_path / f"cross2003_{arm}_s0"))
    monkeypatch.setattr(evaluate_risknet, "bill_rate", lambda _, dates: np.zeros(len(dates)))
    a = Namespace(market=path, runs=str(tmp_path), before=2003, end=2004, arms=[], out=str(tmp_path / "eval"), part=0,
                  parts=1, device="cpu", sleeves=3, periods=["2003", "2004"])
    evaluate_risknet.measure(a)
    evaluate_risknet.report(a)
    with open(tmp_path / "eval" / "accounts.csv") as f:
        rows = list(csv.DictReader(f))
    models = {"pca", "shrinkage", "linear", "attention"}
    assert {r["model"] for r in rows if r["portfolio"] == "hedged"} == models
    assert {r["years"] for r in rows if r["account"] == "base"} == {"whole", "2003-2003"}
    assert all(np.isfinite(float(v)) for r in rows for v in list(r.values())[4:])
    index = {r["account"]: r for r in rows if r["model"] == "index" and r["years"] == "whole"}
    assert float(index["base"]["market beta"]) == pytest.approx(1)
    assert float(index["base"]["return %"]) < float(index["no cost"]["return %"])
    assert "companies never met" in (tmp_path / "eval" / "tables.md").read_text()
