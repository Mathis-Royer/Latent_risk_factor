"""One ordinary recipe for every architecture, written before the runs: nothing is chosen on later years."""

import copy
import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from src.risknet.data import HORIZON, Batch, Market
from src.risknet.model import (Cleaner, Config, RiskNet, build, fixed_kernels, gaussian_loss, linalg_device,
                               student_bound)

Model = RiskNet | Cleaner


@dataclass(frozen=True)
class Recipe:
    """Rate brought up in 100 steps then down to zero, averaged weights, last model kept."""

    steps: int = 4000
    dates: int = 8
    stocks: int = 512
    rate_heads: float = 5e-3
    rate_body: float = 1e-3
    weight_decay: float = 1e-3
    top: int = 0  # learn from the most traded stocks only; 0 = all
    after: int = 0  # 0: learn from the days that follow; else from hidden days, this many days being seen after them
    few: int = 1  # learn from one company in `few`
    ahead: int = HORIZON  # days of the target; the grid must end that long before the years judged
    even: bool = False  # every day of the target counts the same, however agitated


@dataclass
class Lesson:
    """One stage of a training: where each step draws its dates and stocks from."""

    steps: int
    sources: list[tuple[Market, np.ndarray, float]]  # market, dates, share of the steps
    top: int = 0  # the most traded stocks only


def fit(market: Market, cfg: Config, grid: np.ndarray, recipe: Recipe, seed: int, start: dict[str, Any] | None = None,
        folder: str | None = None, watch: np.ndarray | None = None,
        lessons: list[Lesson] | None = None, teachers: list[Model] | None = None) -> Model:
    """
    Train one model.

    :param market (Market): Data
    :param cfg (Config): Architecture
    :param grid (np.ndarray): Dates it may learn from
    :param recipe (Recipe): Optimisation
    :param seed (int): Draws and starting point
    :param start (dict | None): Weights of the linear model to start from
    :param folder (str | None): Where to write the curves and the final weights
    :param watch (np.ndarray | None): Dates of the second curve, which nothing depends on; default: the held-out
        companies on the learning dates
    :param lessons (list[Lesson] | None): First lessons, in order; what is left of the steps goes to the last one. The
        length and the learning rate stay those of the recipe. None = `market` and `grid` from end to end

    :param teachers (list[Model] | None): Networks whose mean table of links makes half of the loss

    :return model (Model): Averaged weights, evaluation mode
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(cfg).to(market.device)
    own = model.state_dict()
    for name, value in (start or {}).items():
        if name in own:  # inputs the linear model does not have come last and stay at zero
            own[name][tuple(slice(size) for size in value.shape)] = value
    if start and cfg.library:  # the two kernels of memory sit before the two last weights, and start small
        old, new = start["mix"], own["mix"]
        new[len(old) - 2:len(old)], new[len(old):] = float(old.min()) - 1, old[-2:]
    heads = [p for n, p in model.named_parameters() if n.startswith(("mix", "skip", "load", "memory.load"))]
    body = [p for n, p in model.named_parameters() if not n.startswith(("mix", "skip", "load", "memory.load"))]
    groups = [{"params": heads}] + ([{"params": body}] if body else [])
    opt = torch.optim.AdamW(groups, weight_decay=recipe.weight_decay)
    mean, curve = copy.deepcopy(model).eval(), []
    probe = _probe(market, grid if watch is None else watch, watch is None)
    if folder:
        os.makedirs(folder, exist_ok=True)
        open(os.path.join(folder, "history.jsonl"), "w").close()
    lessons = lessons or [Lesson(recipe.steps, [(market, grid, 1.0)], recipe.top)]
    ends = np.cumsum([x.steps for x in lessons])
    for i in range(recipe.steps):
        now = lessons[min(int(np.searchsorted(ends, i, "right")), len(lessons) - 1)]
        place, dates, _ = now.sources[rng.choice(len(now.sources), p=[x[2] for x in now.sources])
                                      if len(now.sources) > 1 else 0]
        for group, rate in zip(opt.param_groups, (recipe.rate_heads, recipe.rate_body)):
            group["lr"] = rate * min(1, i / 100) * 0.5 * (1 + math.cos(math.pi * i / recipe.steps))
        model.train()
        place.ahead = recipe.ahead
        b = place.draw(dates, recipe.dates, recipe.stocks, rng, now.top, recipe.after, recipe.few)
        place.ahead = HORIZON
        out = model(b, sample=True)
        error = gaussian_loss(out.C, b.y).mean()
        loss = gaussian_loss(out.C, b.y, even=True).mean() if recipe.even else error
        if teachers:
            loss = (loss + gaussian_loss(out.C, _lesson(teachers, b)).mean()) / 2
        if cfg.sample:
            loss = loss + cfg.kl_weight * out.kl.sum(1).mean() / (b.y.shape[1] * b.y.shape[2])
        if cfg.student:
            loss = student_bound(out, model.get_parameter("load_tail_risk"), b.y).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        decay = min(0.998, (1 + i) / (10 + i))
        with torch.no_grad():
            for a, p in zip(mean.parameters(), model.parameters()):
                a.mul_(decay).add_(p, alpha=1 - decay)
        curve.append(float(error.detach()))
        if folder and ((i + 1) % 200 == 0 or i + 1 == recipe.steps):
            row = {"step": i + 1, "train_nll": float(np.mean(curve[-200:])), "val_nll": _error(mean, probe),
                   "kl_dim": (out.kl.detach().mean(0) / b.y.shape[2]).tolist()}
            with open(os.path.join(folder, "history.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")
    if folder:
        torch.save({"model": mean.state_dict(), "cfg": asdict(cfg), "recipe": asdict(recipe), "seed": seed},
                   os.path.join(folder, "model.pt"))
    return mean


@torch.no_grad()
def _lesson(teachers: list[Model], b: Batch) -> torch.Tensor:
    """Made-up returns, as many days as stocks, whose correlations are exactly the mean of those of the teachers."""
    seen = fixed_kernels(b, teachers[0].cfg.scales)
    C = torch.stack([t(b, seen=seen).C for t in teachers]).mean(0)
    low = torch.linalg.cholesky(C.to(linalg_device(C)).double()).float().to(C.device)
    return low.transpose(1, 2) * C.shape[1] ** 0.5


def load(path: str, device: str = "cpu") -> Model:
    """Read a model written by fit."""
    c = torch.load(path, map_location=device, weights_only=True)
    model = build(Config(**(c["cfg"] | {"scales": tuple(c["cfg"]["scales"])})))
    model.load_state_dict(c["model"])
    return model.to(device).eval()


def _probe(market: Market, grid: np.ndarray, witnesses: bool, n: int = 16) -> list:
    """A few fixed dates, 8 at a time, to follow a training."""
    rng, out = np.random.default_rng(0), []
    dates = grid[np.linspace(0, len(grid) - 1, n).astype(int)]
    pools = [np.flatnonzero(market.witness[market.members(g)]) if witnesses else np.arange(len(market.members(g)))
             for g in dates]
    for part in (slice(i, i + 8) for i in range(0, n, 8)):
        size = min(256, *map(len, pools[part]))
        out.append(market.batch(dates[part], [rng.choice(p, size, replace=False) for p in pools[part]]))
    return out


@torch.no_grad()
def _error(model: Model, probe: list) -> float:
    return float(np.mean([gaussian_loss(model(b).C, b.y).mean().item() for b in probe]))


@torch.no_grad()
def judge(models: dict[str, Model], market: Market, grid: np.ndarray) -> dict[str, np.ndarray]:
    """
    Error of each model on whole dates, every stock that may be held.

    :return errors (dict[str, np.ndarray]): For each model (dates, 3): all stocks, held-out companies alone, 500 most
        traded alone
    """
    out: dict[str, list] = {name: [] for name in models}
    for g in grid:
        b, w = market.whole(int(g)), np.flatnonzero(market.witness[market.members(int(g))])
        for scales in {m.cfg.scales for m in models.values()}:  # one group at a time, to spare the memory
            group = {name: m for name, m in models.items() if m.cfg.scales == scales}
            seen = fixed_kernels(b, scales) if any(m.cfg.memory == "fixed" for m in group.values()) else None
            for name, m in group.items():
                C = m(b, seen=seen).C
                out[name].append([gaussian_loss(C[:, i][:, :, i], b.y[:, :, i]).item()
                                  for i in (np.arange(b.y.shape[2]), w, np.arange(500))])
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    return {name: np.array(v) for name, v in out.items()}
