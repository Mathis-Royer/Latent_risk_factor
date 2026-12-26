"""Small falsification tests for the audited session. No training, network or vendor access."""

import json
from pathlib import Path

import numpy as np
import torch

from scripts.build_panel import exchange_test_ids
from src.forecast_vae.allocate import risk_split, solve
from src.forecast_vae.cross import CrossConfig, cross_batch
from src.forecast_vae.data import Panel
from src.forecast_vae.train import TrainConfig, split_rows


def gradient() -> None:
    """Compare derivatives on a pure rotation, with fixed distinct eigenvalues, away from weight caps."""
    n = 40
    base = torch.linspace(.7, 1.3, n)
    direction = torch.eye(n)
    direction[0, 0] = direction[1, 1] = 0
    skew = torch.zeros_like(direction)
    skew[0, 1], skew[1, 0] = 1, -1

    def weight(angle: torch.Tensor) -> torch.Tensor:
        rot = direction + angle.cos() * (torch.eye(n) - direction) + angle.sin() * skew
        cov = rot @ torch.diag(base) @ rot.T
        return solve(cov, torch.zeros(n), steps=1, rate=.05)[0]

    theta = torch.tensor(.25, requires_grad=True)
    derivative = torch.autograd.grad(weight(theta), theta)[0]
    assert 0.001 < float(weight(theta).detach()) < .049
    print("first weight, angle gradient via autograd", float(weight(theta).detach()), float(derivative))
    for h in (.01, .003, .001):
        print("central difference", h, float((weight(theta+h)-weight(theta-h)).detach() / (2*h)))
    w = torch.tensor([.5, .5])
    rotation = torch.tensor([[1., 1.], [1., -1.]]) / np.sqrt(2.)
    print("effective bets for I and same covariance, rotated basis",
          [float(risk_split(w, torch.ones(2), v)[1].exp()) for v in (torch.eye(2), rotation)])


def dates() -> None:
    """Check that saved training targets are purged and that future perturbations leave current features fixed."""
    p = Panel.load("data/panels/partial500.npz")
    groups = []
    for fold in (2014, 2016, 2018):
        stem = Path(f"results/fvae/final/pilot_cross{fold}")
        status = json.loads(Path(str(stem) + "_vaelocal_s0/status.json").read_text())
        tc, cfg = TrainConfig(**status["train"]), CrossConfig(**status["model"])
        train, val = split_rows(p, cfg, tc)
        test = json.loads(Path(str(stem) + "_judge_s0.json").read_text())["row"]
        assert train[-1]+63 <= min(val) and val[-1]+63 <= min(test)
        print(fold, "last train, last validation target, first and last test day",
              *p.dates[[train[-1]+62, val[-1]+62, min(test), max(test)+62]])
        groups.extend(test)
    print("omitted sessions", p.row("2022-01-01") - groups[0] - 63*len(groups))
    k = groups[0]
    before = cross_batch(p, k, CrossConfig(), "cpu")
    old = np.load("data/panels/partial500.npz")["returns"]
    old[k:] = .027
    other = Panel(old, p.dates, p.reb, p.universe)
    after = cross_batch(other, k, CrossConfig(), "cpu")
    for name in vars(before):
        identical = torch.equal(getattr(before, name), getattr(after, name))
        assert identical == (name != "future"), name
    print("past features unchanged under future replacement at", p.dates[k], "with fixed membership")
    for root in ("cross", "latent_dev", "latent96_dev", "local20_dev", "final", "after_sim", "after_real"):
        docs = [json.loads(path.read_text()) for path in sorted(Path("results/fvae", root).glob("*_judge_s0.json"))]
        means = {name: round(float(np.concatenate([d[name] for d in docs]).mean()), 6)
                 for name in docs[0] if name != "row"}
        print("seed 0", root, means)


def universe() -> None:
    """Measure stale membership and cross-panel coverage by ticker."""
    sets = []
    for kind, prefix in [("partial500", "partial/"), ("top500", "")]:
        panel = np.load(f"data/panels/{kind}.npz")
        path = f"data/tiingo_v2/{prefix}tiingo_meta/ticker_to_permno.json"
        mapping = {v: k for k, v in json.loads(Path(path).read_text()).items()}
        names = np.array([mapping[v] for v in panel["permno"]])
        d, reb, u, r = (panel[n] for n in ("dates", "reb", "universe", "returns"))
        assert (u >= 0).all()
        sets.append(names[u])
        last = np.where(np.isfinite(r), np.arange(len(d))[:, None], -1).max(0)
        print(kind, "ever selected", len(names), "test symbol refresh dates",
              d[reb[np.isin(panel["permno"][u], exchange_test_ids(path)).any(1)]])
        for yr in (2005, 2008, 2010, 2016, 2022):
            j = reb.searchsorted(d.searchsorted(np.datetime64(f"{yr}-01-01")))
            print(yr, "lines ending within 504 sessions of first refresh", int((last[u[j]] < reb[j]+504).sum()))
    print("common symbols per refresh (min median max)",
          np.quantile([len(set(a) & set(b)) for a, b in zip(*sets)], [0, .5, 1]))


if __name__ == "__main__":
    torch.set_num_threads(2)
    gradient()
    dates()
    universe()
