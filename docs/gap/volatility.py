"""G29. Who forecasts the volatility of a stock over the next 63 days?

    python docs/gap/volatility.py        # writes docs/gap/volatility.txt and the forecasts (results/gap/volatility.npz)

Learned on 1998-2009, companies set aside excluded; judged on 2010-2026, 500 most traded American stocks. Every
forecast is a sum of logs of past variances, or that sum corrected by a small network. "Neighbours": the same past
variances, averaged over the twenty stocks most linked over two years, market removed.
"""

import os
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.getcwd())

from docs.gap.common import LAST, LINKS, World, solve  # noqa: E402
from src.risknet.data import HORIZON, Market  # noqa: E402
from src.risknet.volatility import fit_volatility, look, seen_variance, surprise  # noqa: E402

SIZE, NEAR = 500, 20
KINDS = {"weighted past": (True, False, False), "and descriptions": (True, True, False),
         "and neighbours": (True, False, True), "and both": (True, True, True)}


def table(market: Market, g: int) -> np.ndarray:
    """Past variances (19), descriptions (22), past variances of the neighbours (9) of each stock."""
    x, k, u = look(market, g), int(market.reb[g]), market.members(g)
    z = market.e[k - 504 + 1260:k + 1260][:, torch.tensor(u)]
    z = z - z.mean(1, keepdim=True)
    z = z / (z.pow(2).sum(0, keepdim=True).sqrt() + 1e-6)
    C = z.T @ z
    C.fill_diagonal_(-1)
    who = C.topk(NEAR, 1).indices.numpy()
    return np.concatenate([x, market.x[g, :len(u)].float().numpy(), x[who, :9].mean(1) - x[:, :9]], 1)


def qlike(guess: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Surprise of log variances, wild ones bounded."""
    d = (y - guess).clamp(-4, 4)
    return (d.exp() - d - 1).mean()


def learn(x: np.ndarray, y: np.ndarray, date: np.ndarray, base: np.ndarray, hidden: int, seed: int) -> nn.Module:
    """Correction of the weighted sum: linear (hidden = 0) or one hidden layer; whole dates in each step."""
    torch.manual_seed(seed)
    g, n = np.random.default_rng(seed), x.shape[1]
    model = nn.Linear(n, 1) if not hidden else nn.Sequential(nn.Linear(n, hidden), nn.GELU(), nn.Dropout(0.1),
                                                             nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))
    last = model if isinstance(model, nn.Linear) else model[-1]
    nn.init.zeros_(last.weight)  # type: ignore[arg-type]
    nn.init.zeros_(last.bias)  # type: ignore[arg-type]
    opt, steps = torch.optim.AdamW(model.parameters(), 3e-3, weight_decay=1e-2), 1500
    X, Y, B = (torch.tensor(a, dtype=torch.float32) for a in (x, np.log(y), base))
    rows = [np.flatnonzero(date == d) for d in np.unique(date)]
    for i in range(steps):
        opt.param_groups[0]["lr"] = 3e-3 * min(1, i / 50) * 0.5 * (1 + np.cos(np.pi * i / steps))
        some = np.concatenate([rows[j] for j in g.choice(len(rows), 6, False)])
        loss = qlike(B[some] + model(X[some])[:, 0], Y[some])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


def main() -> None:
    """Learn, forecast at each date of decision, judge."""
    world = World()
    market = world.market = Market("data/panels/market.npz")
    past = market.grid("1998-01-01", "2010-01-01")
    weights = fit_volatility(market, past[::12])
    parts = []
    for g in past[::6]:
        y = seen_variance(market, int(g))
        ok = np.isfinite(y) & ~market.witness[market.members(int(g))]
        parts.append((table(market, int(g))[ok], y[ok], np.full(ok.sum(), g)))
    x, y, date = (np.concatenate(p) for p in zip(*parts))
    base = x[:, :19] @ weights
    use = {n: np.flatnonzero([a] * 19 + [b] * 22 + [c] * 9) for n, (a, b, c) in KINDS.items()}
    models = {n: [learn(x[:, use[n]], y, date, base, 0, 0)] for n in KINDS if n != "weighted past"}
    for s in range(3):
        models[f"network, draw {s}"] = [learn(x[:, use["and both"]], y, date, base, 48, s)]
    models["network, mean of three"] = [models[f"network, draw {s}"][0] for s in range(3)]
    rows = [k for k in world.rows("2004-10-01", LAST)]
    names, kept = ["past year", "weighted past", *models], {}
    for k in rows:
        g, s = int(np.searchsorted(market.reb, k)), world.stocks(k)
        a = table(market, g)[:len(s)]
        b, now = a[:, :19] @ weights, {"past year": 2 * np.log(world.move(k, s))}
        now["weighted past"] = b
        for n, group in models.items():
            q = use.get(n, use["and both"])
            with torch.no_grad():
                X = torch.tensor(a[:, q], dtype=torch.float32)
                now[n] = b + np.mean([m(X)[:, 0].numpy() for m in group], 0)
        kept[k] = np.stack([now[n] for n in names])
    np.savez(f"{LINKS}/volatility.npz", names=np.array(names), **{str(k): v for k, v in kept.items()})
    found = []
    for k in [k for k in rows if world.dates[k] >= np.datetime64("2010-01-01") and k + HORIZON < len(world.dates)][::2]:
        s, line = world.stocks(k)[:SIZE], []
        ahead = np.clip(np.nan_to_num(world.ret[k:k + HORIZON, s]), -0.6, 0.6).astype(np.float64)
        seen = np.maximum((ahead ** 2).mean(0), 1e-7)
        with np.load(f"{LINKS}/one_links_s0/{k}.npz") as z:
            C = z["C"].astype(np.float64)
        C += np.diag(1 - np.diag(C))
        for v in kept[k][:, :SIZE]:
            vol = np.exp(v / 2)
            w = solve(C * np.outer(vol, vol) * 252, np.zeros(SIZE), 0.05, np.full(SIZE, 1 / SIZE))
            line.append((surprise(v, seen).mean(), (np.log(seen) - v).std() / 2, (ahead @ w).std() * 252 ** 0.5))
        found.append(line)
    f = np.array(found)
    text = [f"{len(f)} dates, 2010-2026, 500 stocks | surprise (0 = perfect) | spread of the error of the log | "
            "volatility of the least moving portfolio | against the weighted past (t)"]
    for i, n in enumerate(names):
        d = np.log(f[:, i, 2] / f[:, 1, 2])
        text.append(f"{n} | {f[:, i, 0].mean():.3f} | {f[:, i, 1].mean():.3f} | {100 * f[:, i, 2].mean():.2f} % | "
                    f"{100 * d.mean():+.1f} % ({d.mean() / (d.std(ddof=1) + 1e-12) * len(d) ** .5:+.1f})")
    print("\n".join(text))
    with open("docs/gap/volatility.txt", "w", encoding="utf-8") as out:
        out.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
