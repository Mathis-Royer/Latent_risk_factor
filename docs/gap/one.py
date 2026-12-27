"""G27. One network for the risks and for the weights, against a map followed by a formula.

    python docs/gap/one.py             # eight trainings, then weights: results/gap/one_<form>_s<draw>/<row>.npy
    python docs/gap/one.py draw 1      # the trainings of one draw only (scripts/modal_campaign.py)
    python docs/gap/one.py judge       # accounts; writes docs/gap/one.txt
    python docs/gap/one.py try         # three steps on the processor, to check that everything runs

Same loss for all: surprise of the links, plus the aim of the portfolio (see protocol.md). The map is that of the
network with 64 risks and weak links; the head repeats, inside the network, steps of the formula of breadth.py.
"""

import copy
import math
import os
import sys
import time

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.getcwd())

from docs.gap.common import LAST, LINKS, SLEEVES, World  # noqa: E402
from docs.gap.direct import worth  # noqa: E402
from docs.gap.stage2 import YEAR  # noqa: E402
from docs.pilot.direct import money  # noqa: E402
from src.risknet.backtest import Order, sharpe_interval, simulate  # noqa: E402
from src.risknet.data import Batch, Market  # noqa: E402
from src.risknet.model import RiskNet, gaussian_loss, zero_linear  # noqa: E402
from src.risknet.train import Recipe, fit, load  # noqa: E402

PILOT, SIZE, RISKS, TURNS, MOST = "results/risknet/pilot", 500, 30, 8, 0.05
PRICE, SHARE, STEPS, DATES, STOCKS = 0.5, 0.05, 1000, 8, 384
FORMS = {"free": 0.0, "near": 2.0}  # pull towards the index
CONTROL = "links"  # the same steps without any portfolio in the loss
BEFORE = "2010-01-01"


@torch.no_grad()
def rotation(b: torch.Tensor, rounds: int = 25) -> torch.Tensor:
    """Varimax of each map of the batch (B, n, K) -> (B, K, K): axes that touch few stocks."""
    b = b.detach().cpu().double()
    q = torch.eye(b.shape[2], dtype=torch.float64).expand(len(b), -1, -1)
    for _ in range(rounds):
        x = b @ q
        u, _, v = torch.linalg.svd(b.transpose(1, 2) @ (x ** 3 - x * x.pow(2).mean(1, keepdim=True)))
        q = u @ v
    return q


def shares(w: torch.Tensor, risks: torch.Tensor) -> torch.Tensor:
    """Part of each common risk, the market first (B, 1 + K)."""
    q = torch.einsum("bn,bnk->bk", w, risks) ** 2
    return q / q.sum(1, keepdim=True) + 1e-9


class One(nn.Module):
    """The network that draws the map, then learned steps of the formula from the weights of the index."""

    def __init__(self, body: nn.Module) -> None:
        super().__init__()
        assert isinstance(body, RiskNet)
        self.body = copy.deepcopy(body)
        self.pace = nn.Parameter(torch.full((TURNS,), math.log(0.5)))
        self.score = zero_linear(body.cfg.width + 2, 1)
        self.felt: list[torch.Tensor] = []
        self.body.layers[-1].register_forward_hook(lambda *a: self.felt.append(a[2]))

    def forward(self, b: Batch, vol: torch.Tensor, index: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """
        Links, weights and map of several dates.

        :param b (Batch): Inputs
        :param vol (torch.Tensor): Daily volatility of each stock over the past year (B, n)
        :param index (torch.Tensor): Weights of the index (B, n), sum one

        :return C (torch.Tensor): Correlations (B, n, n)
        :return w (torch.Tensor): Weights (B, n), positive, sum one, 5 % at most
        :return risks (torch.Tensor): Yearly exposures, the market first, in volatility (B, n, 1 + K)
        :return own (torch.Tensor): Yearly variance proper to each stock (B, n)
        """
        self.felt.clear()
        out = self.body(b)
        felt, C = self.felt.pop(), out.C
        beta, map_ = out.exposures[:, :, 0], out.exposures[:, :, 1:1 + RISKS]
        map_ = map_ @ rotation(map_).to(map_)
        year = vol * YEAR ** 0.5
        own = (1 - beta ** 2 - map_.pow(2).sum(2)).clamp(min=0.01) * year ** 2
        risks = torch.cat([beta[:, :, None], map_], 2) * year[:, :, None]
        S = C * year[:, :, None] * year[:, None]
        score = index.log() + self.score(torch.cat([felt, beta[:, :, None], vol.log()[:, :, None] + 4], 2))[:, :, 0]
        w = limit(score)
        for pace in self.pace.exp():
            Sw = torch.einsum("bij,bj->bi", S, w)
            x = torch.einsum("bn,bnk->bk", w, risks)
            total = x.pow(2).sum(1, keepdim=True)
            q = x ** 2 / total + 1e-9
            tilt = (q.log() - (q * q.log()).sum(1, keepdim=True)) * 2 * x / total
            alone = w * own
            slope = (2 * Sw / (w * Sw).sum(1, keepdim=True) + torch.einsum("bnk,bk->bn", risks, tilt)
                     + PRICE * 2 * alone / (w * alone).sum(1, keepdim=True))
            slope = slope - (w * slope).sum(1, keepdim=True)
            score = score - pace * slope.clamp(-10, 10)  # one stock may not leave or fill the portfolio in one step
            w = limit(score)
        return C, w, risks, own


def limit(score: torch.Tensor) -> torch.Tensor:
    """Weights of sum one, 5 % at most in each."""
    w = torch.softmax(score, 1)
    for _ in range(12):
        w = w.clamp(max=MOST)
        w = w / w.sum(1, keepdim=True)
    return w


def aim(w: torch.Tensor, ahead: torch.Tensor, risks: torch.Tensor, own: torch.Tensor, index: torch.Tensor,
        pull: float) -> torch.Tensor:
    """The complete aim of the owner on the days that follow: small total risk, equal shares, no company too heavy."""
    mine = (ahead * w[:, None]).sum(2)
    size = mine.var(1)
    if pull:
        size = size + pull * (mine - (ahead * index[:, None]).sum(2)).var(1)
    q = shares(w, risks.detach())
    return size.log() + (q * q.log()).sum(1) + PRICE * (w ** 2 * own.detach()).sum(1).log()


def learn(market: Market, world: World, body: nn.Module, pull: float, seed: int, steps: int, path: str,
          share: float = SHARE) -> One:
    """Links and weights together, from a network that already draws the map."""
    grid = market.grid("1997-01-01", BEFORE)
    torch.manual_seed(seed)
    rng, model, t = np.random.default_rng(100 + seed), One(body).to(market.device), time.time()
    head = [model.pace, *model.score.parameters()]
    opt = torch.optim.AdamW([{"params": head, "top": 5e-3}, {"params": model.body.parameters(), "top": 3e-4}],
                            weight_decay=1e-3)
    seen: list = []
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = group["top"] * min(1, (step + 1) / 100) * 0.5 * (1 + math.cos(math.pi * step / steps))
        dates = rng.choice(grid, DATES, False)
        ok = [np.flatnonzero(~market.witness[market.members(g)[:SIZE]]) for g in dates]
        who = [rng.choice(x, min(STOCKS, *map(len, ok)), False) for x in ok]
        i = np.take_along_axis(market.universe[dates], np.stack(who), 1)
        vol, ahead = money(market, torch.tensor(market.reb[dates], device=market.device),
                           torch.tensor(i, device=market.device))
        index = np.stack([worth(world, int(market.reb[g]), c) for g, c in zip(dates, i)])
        index = torch.tensor(index / index.sum(1, keepdims=True), dtype=torch.float32, device=market.device)
        model.train()
        b = market.batch(dates, who)
        C, w, risks, own = model(b, vol, index)
        links, whole = gaussian_loss(C, b.y).mean(), aim(w, ahead, risks, own, index, pull).mean()
        opt.zero_grad()
        (links + share * whole).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if not torch.isfinite(links + whole):
            raise FloatingPointError(f"{path}: step {step}")
        seen.append((links.item(), whole.item(), (1 / (w ** 2).sum(1)).mean().item()))
        if step % 100 == 99 or step == steps - 1:
            a = np.mean(seen[-100:], 0)
            print(f"{os.path.basename(path)} {step + 1}: links {a[0]:.4f}, aim {a[1]:.3f}, stocks that count {a[2]:.0f}"
                  f", {(time.time() - t) / 60:.1f} min", flush=True)
    torch.save({"model": model.state_dict()}, path)
    return model.eval()


@torch.no_grad()
def write(market: Market, world: World, model: One, name: str, rows: list[int]) -> None:
    """Weights and links of the 500 most traded stocks at each date of decision."""
    os.makedirs(f"{LINKS}/{name}", exist_ok=True)
    lost = []
    for k in rows:
        g, s = int(np.searchsorted(market.reb, k)), world.stocks(k)[:SIZE]
        vol, _ = money(market, torch.tensor([k], device=market.device), torch.tensor(s[None], device=market.device))
        index = torch.tensor(worth(world, k, s)[None], dtype=torch.float32, device=market.device)
        b = market.batch(np.array([g]), [np.arange(len(s))])
        C, w, risks, _ = model(b, vol, index / index.sum())
        base = gaussian_loss(C, b.y).item()
        lost.append(base)
        x = w[0].cpu().numpy().astype(np.float64)
        x[x < 5e-4] = 0
        kept = {"C": C[0].half().cpu().numpy()} if CONTROL in name else {"w": x / x.sum()}
        np.savez(f"{LINKS}/{name}/{k}.npz", shares=shares(w, risks)[0].cpu().numpy(), surprise=base, **kept)
    print(f"{name}: surprise {np.mean(lost):.4f} on {len(lost)} dates", flush=True)


@torch.no_grad()
def keep(market: Market, world: World, seed: int, rows: list[int]) -> None:
    """Links of the map alone, for the formula, and their surprise."""
    name, model = f"risks64linkslong_s{seed}", load(f"{PILOT}/cross2010_risks64linkslong_s{seed}/model.pt",
                                                    market.device)
    os.makedirs(f"{LINKS}/{name}", exist_ok=True)
    for k in rows:
        g, n = int(np.searchsorted(market.reb, k)), len(world.stocks(k)[:SIZE])
        b = market.batch(np.array([g]), [np.arange(n)])
        C = model(b).C
        np.savez(f"{LINKS}/{name}/{k}.npz", C=C[0].half().cpu().numpy(), surprise=gaussian_loss(C, b.y).item())


def formula(job: tuple) -> np.ndarray:
    """Weights of the two pieces: the formula of breadth.py solved on the links of one map."""
    from docs.gap import breadth
    path, k, vol = job
    torch.set_num_threads(1)
    with np.load(path) as z:
        C = z["C"].astype(np.float64)
    return breadth.solve(C + np.diag(1 - np.diag(C)), vol, (MOST, False, False, PRICE))


def judge() -> None:
    """Accounts of every draw and of their mean, against the index."""
    from concurrent.futures import ProcessPoolExecutor
    world, text = World(), []
    rows = [k for k in world.rows("2009-10-01") if os.path.exists(f"{LINKS}/one_free_s0/{k}.npz")]
    plans: dict = {}
    seen: dict = {}
    maps = {"two pieces": "risks64linkslong", "two pieces, links taught again": f"one_{CONTROL}"}
    jobs = [(f"{LINKS}/{m}_s{s}/{k}.npz", k, world.move(k, world.stocks(k)[:SIZE])) for m in maps.values()
            for s in range(3) for k in rows]
    with ProcessPoolExecutor(4) as pool:
        made = list(pool.map(formula, jobs, chunksize=4))
    for j, (n, s) in enumerate((n, s) for n in maps for s in range(3)):
        plans[f"{n}, draw {s}"] = made[j * len(rows):(j + 1) * len(rows)]
        seen[f"{n}, draw {s}"] = [float(np.load(f"{LINKS}/{maps[n]}_s{s}/{k}.npz")["surprise"]) for k in rows]
    for f in FORMS:
        for s in range(3):
            files = [np.load(f"{LINKS}/one_{f}_s{s}/{k}.npz") for k in rows]
            plans[f"one network, {f}, draw {s}"] = [z["w"] for z in files]
            seen[f"one network, {f}, draw {s}"] = [float(z["surprise"]) for z in files]
    for n in (*maps, *(f"one network, {f}" for f in FORMS)):
        plans[f"{n}, mean of the draws"] = [np.mean([plans[f"{n}, draw {s}"][i] for s in range(3)], 0)
                                            for i in range(len(rows))]
    old = [np.mean([np.load(f"{LINKS}/direct_index_s{s}/{k}.npy") for s in range(3)], 0) for k in rows]
    plans["network that starts from the index (G5)"] = old
    orders = []
    for i, k in enumerate(rows):
        s = world.stocks(k)
        orders.append(Order(k, s, np.stack([np.pad(p[i], (0, len(s) - len(p[i]))) for p in plans.values()])))
    first, end = np.searchsorted(world.dates, np.array([BEFORE, LAST], "datetime64[D]"))
    first = max(first, rows[1])
    out = simulate(world.ret, world.market.price, world.market.dollars, world.bill, orders, first, end, SLEEVES)
    spy, bill = world.funds["SPY"][first:end], world.bill[first:end]
    year, quarter = world.dates[first:end].astype("datetime64[Y]").astype(int) + 1970, np.arange(len(spy)) // 63
    state = np.array([np.prod(1 + spy[quarter == q]) - 1 for q in np.unique(quarter)])
    names = list(plans)
    base = out["return"][:, names.index("two pieces, mean of the draws")] - bill
    for a, z in ((2010, 2027), (2010, 2014), (2014, 2027)):
        ok = (year >= a) & (year < z)
        some = np.array([ok[quarter == j].all() for j in np.unique(quarter)])
        text.append(f"\n{a}-{z - 1} | return | volatility | Sharpe | less that of the two pieces, 95 % | fall | "
                    "worst year | "
                    f"{(some & (state < -.05)).sum()} quarters of loss, at 10 % of volatility | gains | between | "
                    "variance shared with the index | stocks held | that count | traded a year | surprise of links, "
                    "x 1,000, all dates")
        for n in ["S&P 500", *names]:
            r = spy if n == "S&P 500" else out["return"][:, names.index(n)]
            x, w = (r - bill)[ok], np.cumprod(np.append(1, 1 + r[ok]))
            low, high = sharpe_interval(x, base[ok], draws=1000, block=63)
            q = np.array([((r - bill) * 0.1 / (x.std() * YEAR ** .5))[quarter == j].sum() for j in np.unique(quarter)])
            kinds = [q[some & c].mean() for c in (state < -0.05, state > 0.05, np.abs(state) <= 0.05)]
            worst, more = min(np.prod(1 + r[year == y]) - 1 for y in np.unique(year[ok])), ""
            if n in names:
                i = names.index(n)
                count = np.mean([1 / (p ** 2).sum() for p in plans[n]])
                more = f"{out['stocks'][ok, i].mean():.0f} | {count:.0f} | {out['traded'][ok, i].mean() * YEAR:.1f} | "
                more += f"{1000 * np.mean(seen[n]):.1f}" if n in seen else ""
            text.append(f"{n} | {100 * (w[-1] ** (YEAR / ok.sum()) - 1):.1f} | {100 * x.std() * YEAR ** .5:.1f} | "
                        f"{x.mean() / x.std() * YEAR ** .5:.2f} | {low:+.2f} {high:+.2f} | "
                        f"{100 * (1 - w / np.maximum.accumulate(w)).max():.0f} | {100 * worst:.0f} | "
                        + " | ".join(f"{100 * y:+.1f}" for y in kinds)
                        + f" | {100 * np.corrcoef(r[ok], spy[ok])[0, 1] ** 2:.0f} % | {more}")
    print("\n".join(text))
    with open("docs/gap/one.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")


def main() -> None:
    """Train what is missing, write what it says."""
    if sys.argv[-1] == "judge":
        return judge()
    trial = sys.argv[-1] == "try"
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    device = "cpu" if trial else device
    market, world = Market("data/panels/market.npz", device), World()
    rows = world.rows("2009-06-01")
    if trial:
        global DATES, STOCKS
        DATES, STOCKS = 2, 200
        folder = os.environ["SCRATCH"]
        model = learn(market, world, load(f"{PILOT}/cross2010_risks64linkslong_s0/model.pt"), 0.0, 0, 3,
                      f"{folder}/try.pt")
        print("pace", model.pace.exp().detach().numpy())
        return
    for seed in [int(sys.argv[2])] if sys.argv[1:2] == ["draw"] else range(3):
        path = f"{PILOT}/cross2010_risks64linkslong_s{seed}"
        if not os.path.exists(f"{path}/model.pt"):
            c = torch.load(f"{PILOT}/cross2010_risks64linkslong_s0/model.pt", map_location="cpu", weights_only=True)
            start = torch.load(f"{PILOT}/cross2010_linear_s{seed}/model.pt", map_location=device, weights_only=True)
            cfg = load(f"{PILOT}/cross2010_risks64linkslong_s0/model.pt").cfg
            t = time.time()
            fit(market, cfg, market.grid("1997-01-01", BEFORE), Recipe(**c["recipe"]), seed, start["model"], path)
            print(f"map, draw {seed}: {(time.time() - t) / 60:.0f} minutes", flush=True)
        if not os.path.exists(f"{LINKS}/risks64linkslong_s{seed}/{rows[-1]}.npz"):
            keep(market, world, seed, rows)
        for form, pull in (FORMS | {CONTROL: 0.0}).items():
            name = f"one_{form}_s{seed}"
            if os.path.exists(f"{LINKS}/{name}/{rows[-1]}.npz"):
                continue
            body = load(f"{path}/model.pt", device)
            share = 0.0 if form == CONTROL else SHARE
            made = learn(market, world, body, pull, seed, STEPS, f"{LINKS}/{name}.pt", share)
            write(market, world, made, name, rows)
            if device == "mps":
                torch.mps.empty_cache()


if __name__ == "__main__":
    main()
