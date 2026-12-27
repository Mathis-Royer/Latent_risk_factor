"""G5. Networks that give the weights themselves, three draws, from the inverse of volatility or from the weights
of the index.

    python docs/gap/direct.py                 # results/gap/direct_<aim>_s<draw>/<row>.npy
    python docs/gap/direct.py walk            # as if lived: learned again before 2014, 2018, 2022, then put end to end
    python docs/gap/direct.py second          # index only: learned before 2005 (three draws); other pulls; longer
    python docs/gap/direct.py often           # G17: the network of 2005 goes on learning, once a year to once a month

volatility: least volatility of the next 63 days, as in the pilot (draw 0 is that of the pilot, with its
companies). index: variance + 2 x variance of the distance to the index, starting from it: what tilt.py computes
from links, learned at once.
"""

import math
import os
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.getcwd())

from docs.gap.common import LINKS, World  # noqa: E402
from docs.pilot.direct import Direct, money  # noqa: E402
from src.risknet.data import Market  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
DATES, STOCKS, TOP = 8, 384, 1000
FIRST = [(f"{aim}_s{s}", aim, s, 2010, 2, 1000) for s in range(3) for aim in ("index", "volatility")]
# Name, aim, draw, first year not learned, pull towards the index, steps.
SECOND = [*((f"index2005_s{s}", "index", s, 2005, 2, 1000) for s in range(3)),
          ("index_pull1_s0", "index", 0, 2010, 1, 1000), ("index_pull4_s0", "index", 0, 2010, 4, 1000),
          ("index_long_s0", "index", 0, 2010, 2, 3000)]
WALK = [(f"index{y}_s{s}", "index", s, y, 2, 1000) for y in (2014, 2018, 2022) for s in range(3)]
LIVED = {2005: "index2005", 2010: "index", 2014: "index2014", 2018: "index2018", 2022: "index2022"}


def worth(world: World, k: int, s: np.ndarray) -> np.ndarray:
    """Weights of the index; a company of unknown value counts as one of the smallest."""
    w = world.worth(k, s)
    return np.maximum(w, np.quantile(w[w > 0], 0.02))


def aim_index(market: Market, world: World, model: Direct, grid: np.ndarray, rng: np.random.Generator,
              pull: float) -> torch.Tensor:
    """Error of one step: variance + pull x variance of the distance to the index, over the next 63 days."""
    dates = rng.choice(grid, DATES, False)
    ok = [np.flatnonzero(~market.witness[market.members(g)[:TOP]]) for g in dates]
    who = [rng.choice(x, min(STOCKS, *map(len, ok)), False) for x in ok]
    i = np.take_along_axis(market.universe[dates], np.stack(who), 1)
    vol, ahead = money(market, torch.tensor(market.reb[dates], device=DEVICE), torch.tensor(i, device=DEVICE))
    index = np.stack([worth(world, int(market.reb[g]), c) for g, c in zip(dates, i)])
    index = torch.tensor(index / index.sum(1, keepdims=True), dtype=torch.float32, device=DEVICE)
    mine = (ahead * model(market.batch(dates, who), vol, base=index.log())[:, None]).sum(2)
    return 0.5 * (mine.var(1) + pull * (mine - (ahead * index[:, None]).sum(2)).var(1)).log().mean()


def often(market: Market, world: World, draws: list[int]) -> None:
    """Same number of steps a year (156) whatever the rhythm: only the freshness of what is learned changes."""
    rows = world.rows("2004-06-01")
    for months in (12, 6, 3, 1):
        for seed in draws:
            name = f"{LINKS}/direct_often{months}_s{seed}"
            if os.path.exists(f"{name}/{rows[-1]}.npy"):
                continue
            os.makedirs(name, exist_ok=True)
            torch.manual_seed(seed)
            rng, model, t = np.random.default_rng(seed), Direct().to(DEVICE), time.time()
            model.load_state_dict(torch.load(f"{LINKS}/direct_index2005_s{seed}.pt", map_location=DEVICE,
                                             weights_only=True))
            opt, last = torch.optim.AdamW(model.parameters(), 3e-4, weight_decay=1e-3), np.datetime64("2005-01")
            for k in rows:
                while last + months <= world.dates[k].astype("datetime64[M]"):
                    last = last + months
                    grid = market.grid("1997-01-01", f"{last}-01")
                    model.train()
                    for _ in range(13 * months):
                        loss = aim_index(market, world, model, grid, rng, 2)
                        opt.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        opt.step()
                model.eval()
                g, s = int(np.searchsorted(market.reb, k)), world.stocks(k)
                with torch.no_grad():
                    vol, _ = money(market, torch.tensor([k], device=DEVICE), torch.tensor(s[None], device=DEVICE))
                    base = torch.tensor(worth(world, k, s), dtype=torch.float32, device=DEVICE).log()[None]
                    w = model(market.batch(np.array([g]), [np.arange(len(s))]), vol, base=base)
                w = w[0].cpu().numpy().astype(np.float64)
                w[w < 5e-4] = 0
                np.save(f"{name}/{k}.npy", w / w.sum())
            print(os.path.basename(name), f"{(time.time() - t) / 60:.1f} min", flush=True)


def train(market: Market, world: World, job: tuple, path: str) -> None:
    """One network."""
    name, aim, seed, before, pull, steps = job
    grid = market.grid("1997-01-01", f"{before}-01-01")
    torch.manual_seed(seed)
    rng, model, t, curve = np.random.default_rng(seed), Direct().to(DEVICE), time.time(), []
    if aim == "index":
        model.power.data.zero_()
    opt = torch.optim.AdamW(model.parameters(), weight_decay=1e-3)
    for step in range(steps):
        opt.param_groups[0]["lr"] = 2e-3 * min(1, step / 100) * 0.5 * (1 + math.cos(math.pi * step / steps))
        dates = rng.choice(grid, DATES, False)
        ok = [np.flatnonzero(~market.witness[market.members(g)[:TOP]]) for g in dates]
        who = [rng.choice(x, min(STOCKS, *map(len, ok)), False) for x in ok]
        b = market.batch(dates, who)
        i = np.take_along_axis(market.universe[dates], np.stack(who), 1)
        vol, ahead = money(market, torch.tensor(market.reb[dates], device=DEVICE), torch.tensor(i, device=DEVICE))
        if aim == "index":
            index = np.stack([worth(world, int(market.reb[g]), c) for g, c in zip(dates, i)])
            index = torch.tensor(index / index.sum(1, keepdims=True), dtype=torch.float32, device=DEVICE)
            mine = (ahead * model(b, vol, base=index.log())[:, None]).sum(2)
            away = mine - (ahead * index[:, None]).sum(2)
            loss = 0.5 * (mine.var(1) + pull * away.var(1)).log().mean()
        else:
            loss = (ahead * model(b, vol)[:, None]).sum(2).std(1).log().mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        curve.append(loss.item())
        if step % 250 == 249:
            print(name, step + 1, f"{np.mean(curve[-250:]):.4f}", f"{(time.time() - t) / 60:.1f} min", flush=True)
    torch.save(model.state_dict(), path)


@torch.no_grad()
def main() -> None:
    """Train what is missing, then write the weights at each date of decision."""
    market, world = Market("data/panels/market.npz", DEVICE), World()
    if "often" in sys.argv:
        with torch.enable_grad():
            return often(market, world, [int(x) for x in sys.argv[2:]] or [0, 1, 2])
    jobs = {"second": SECOND, "walk": WALK}.get(sys.argv[-1], FIRST)
    for job in jobs:
        name, aim, before = f"direct_{job[0]}", job[1], job[3]
        path = "results/risknet/pilot/direct_volatility.pt" if name == "direct_volatility_s0" else f"{LINKS}/{name}.pt"
        if not os.path.exists(path):
            with torch.enable_grad():
                train(market, world, job, path)
        model = Direct().to(DEVICE)
        model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
        model.eval()
        os.makedirs(f"{LINKS}/{name}", exist_ok=True)
        for k in world.rows(f"{before - 1}-06-01"):
            g, s = int(np.searchsorted(market.reb, k)), world.stocks(k)
            b = market.batch(np.array([g]), [np.arange(len(s))])
            vol, _ = money(market, torch.tensor([k], device=DEVICE), torch.tensor(s[None], device=DEVICE))
            base = torch.tensor(worth(world, k, s), dtype=torch.float32,
                                device=DEVICE).log()[None] if aim == "index" else None
            w = model(b, vol, base=base)[0].cpu().numpy().astype(np.float64)
            w[w < 5e-4] = 0
            np.save(f"{LINKS}/{name}/{k}.npy", w / w.sum())
        print(name, "done", flush=True)
    if jobs is WALK:  # at each date, the last network learned before it
        for s in range(3):
            os.makedirs(f"{LINKS}/direct_walk2005_s{s}", exist_ok=True)
            for k in world.rows("2004-06-01"):
                last = [n for y, n in LIVED.items() if world.dates[k] >= np.datetime64(f"{y}-01-01")] or ["index2005"]
                w = np.load(f"{LINKS}/direct_{last[-1]}_s{s}/{k}.npy")
                np.save(f"{LINKS}/direct_walk2005_s{s}/{k}.npy", w)


if __name__ == "__main__":
    main()
