"""Judge the models of the pilot: links, hidden days, hidden companies, China, memory, map and portfolio.

    python docs/pilot/judge.py            # needs results/risknet/pilot; writes docs/pilot/result.txt and the maps

See protocol.md. Every model gives links between the same 500 stocks at the same dates; all the rest is deduced
in the same way.
"""

import glob
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from docs.latent.common import Stocks, turn, without_market  # noqa: E402
from docs.latent.planted import invent  # noqa: E402
from docs.latent.portfolio_map import count, draw, even, shares  # noqa: E402
from src.risknet.classic import pca, shrinkage  # noqa: E402
from src.risknet.data import HORIZON, LONG, Batch, Market  # noqa: E402
from src.risknet.model import fixed_kernels, gaussian_loss, kernel, main_directions  # noqa: E402
from src.risknet.train import load  # noqa: E402

RUNS, OUT = "results/risknet/pilot", "docs/pilot"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
STOCKS, RISKS, RANKS = 500, 30, 60
ORDER = ("linear", "attention", "attentionhidden", "library", "risks16", "bottleneck", "risks250", "risks16few",
         "risks250few", "vae", "vaelight", "student")
PERIODS = {"2010-2013": ("2010", "2014"), "2014-2026": ("2014", "2027")}
FALLS = {"2020": ("2020-01-01", "2020-12-31"), "2022": ("2022-01-01", "2022-12-31")}


class Sized:
    """PCA over a fading memory, each risk at the strength that its rank kept in the learning years."""

    def __init__(self, market: Market, grid: np.ndarray) -> None:
        g, kept, level = np.random.default_rng(1), [], []
        self.part, self.level = torch.ones(RANKS, device=DEVICE), 1.0
        for one in grid:
            b = market.batch(np.array([one]), [g.choice(len(market.members(one)), STOCKS, False)])
            lam, v, beta = self.look(b)
            K, after = kernel(b.y)
            real = (v[0] * (K[0] @ v[0])).sum(0)
            kept.append(((real - 1) / (lam[0] - 1)).cpu().numpy())
            level.append(float(after.mean() / beta.mean()))
        mean = np.mean(kept, 0)
        smooth = [mean[max(0, j - j // 4 - 1):j + j // 4 + 2].mean() for j in range(RANKS)]
        self.part = torch.tensor(np.clip(smooth, 0, 1), dtype=torch.float32, device=DEVICE)
        self.level = float(np.mean(level))

    @staticmethod
    def look(b: Batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Strengths and directions of the main movements, links with the market."""
        fade = 0.5 ** (torch.arange(LONG - 1, -1, -1, device=b.e.device) / 252)
        K, beta = kernel(b.e, fade[None].expand(len(b.e), -1))
        return *main_directions(K, RANKS), beta

    def __call__(self, b: Batch) -> torch.Tensor:
        lam, v, beta = self.look(b)
        beta = (beta * self.level).clamp(-0.98, 0.98)
        R = (v * ((lam - 1) * self.part)[:, None]) @ v.transpose(1, 2)
        s = (1 - beta ** 2).sqrt()
        C = beta[:, :, None] * beta[:, None] + R * s[:, :, None] * s[:, None]
        return C - torch.diag_embed(torch.diagonal(C, dim1=1, dim2=2)) + torch.eye(C.shape[1], device=C.device)


@torch.no_grad()
def forecasts(b: Batch, models: dict, sized: Sized) -> dict[str, torch.Tensor]:
    """Links of every model for one batch."""
    out = {"pca": pca(b, 40, 1260), "pca sized": sized(b), "shrinkage": shrinkage(b, 1260)}
    seen = fixed_kernels(b, ("daily", "night", "intraday"))
    out |= {name: m(b, seen=seen).C for name, m in models.items()}
    for name in ("attention", "attentionlong"):  # the mean of three draws
        if f"{name}_s2" in out:
            out[f"{name} mean"] = (out[name] + out[f"{name}_s1"] + out[f"{name}_s2"]) / 3
    return out


def look(market: Market, models: dict, sized: Sized, first: str, last: str, maps: bool) -> tuple[list, list]:
    """Errors at each date, and links kept for the portfolios."""
    g, rows, kept = np.random.default_rng(0), [], []
    for one in market.grid(first, last, horizon=2 * HORIZON)[::13]:  # 13 x 5 days: the periods judged do not overlap
        pool = len(market.members(one))
        if pool < 300:
            continue
        who = np.sort(g.choice(pool, min(STOCKS, pool), False))
        columns, row = market.members(one)[who], {"date": str(market.dates[market.reb[one]])}
        never = np.flatnonzero(market.witness[columns])
        for kind, after in (("next", 0), ("hidden", HORIZON)):
            b = market.batch(np.array([one]), [who], after)
            for name, C in forecasts(b, models, sized).items():
                row[kind, name] = gaussian_loss(C, b.y).item()
                if kind == "next":
                    row["never met", name] = gaussian_loss(C[:, never][:, :, never], b.y[:, :, never]).item()
                    if maps:
                        kept.append((name, int(market.reb[one]), columns, C[0].half().cpu().numpy()))
        rows.append(row)
    return rows, kept


def build_map(C: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Links with the market, exposures to 30 risks, own risk of each stock, drawn from links alone."""
    C = C.astype(np.float64)
    beta = C.sum(1) / C.sum() ** 0.5
    size, axes = np.linalg.eigh(C - np.outer(beta, beta))
    v = axes[:, -RISKS:] * np.maximum(size[-RISKS:] - 0.5 * (1 - (beta ** 2).mean()), 1e-3) ** 0.5
    b = v @ turn(v)
    b *= np.minimum(1, 0.95 * (1 - beta ** 2) / (b ** 2).sum(1))[:, None] ** 0.5
    return beta, b, (1 - beta ** 2 - (b ** 2).sum(1)).clip(0.05)


def hold(job: tuple) -> dict:
    """The portfolio even on the map of one model at one date, and what became of it in 63 days."""
    name, k, s, C = job
    m = hold.stocks = getattr(hold, "stocks", None) or Stocks()  # type: ignore[attr-defined]
    r = m.window(k - 504, k + HORIZON, s)
    vol, rest = r[252:504].std(0) + 1e-3, without_market(r, 504)
    beta, b, own = build_map(C)
    # Equal weights have, by construction, no exposure to what is left without the market: start beside this flat point.
    start = np.random.default_rng(0).uniform(0.5, 1.5, len(s))
    x = even(b, own, start / start.sum(), 1500)
    move = (rest[504:] @ np.linalg.solve(b.T @ b, b.T).T * (b.T @ x)).var(0)
    weight, flat = x / vol / (x / vol).sum(), 1 / vol / (1 / vol).sum()
    c, total = (b.T @ x) ** 2, (own * x ** 2).sum()
    # The other portfolio: least movement of the whole, the instrument that tells models apart.
    return {"name": name, "k": k, "s": s, "b": b, "x": x, "later": move / move.sum(), "built": count(shares(b, x)),
            "after": count(move / move.sum()), "market": (beta @ x) ** 2 / ((beta @ x) ** 2 + c.sum() + total),
            "path": r[504:] @ weight, "flat": r[504:] @ flat, "least": r[504:] @ (w := least(C, vol)),
            "low": w, "held": 1 / (w ** 2).sum()}


def least(C: np.ndarray, vol: np.ndarray, rounds: int = 400) -> np.ndarray:
    """Weights in money, 5 % at most, of the portfolio that moves least; the same volatilities for every model."""
    C, x = C.astype(np.float64) * np.outer(vol, vol) * 252, np.full(len(C), 1 / len(C))
    y, t, pace = x, 1.0, 0.95 / np.linalg.eigvalsh(C)[-1]
    for _ in range(rounds):
        v = y - pace * (C @ y)
        low, high = v.min() - 1, v.max()
        for _ in range(40):
            mid = (low + high) / 2
            low, high = (mid, high) if np.clip(v - mid, 0, 0.05).sum() > 1 else (low, mid)
        new, t0 = np.clip(v - high, 0, 0.05), t
        t = (1 + (1 + 4 * t * t) ** 0.5) / 2
        x, y = new, new + (t0 - 1) / t * (new - x)
    return x / x.sum()


@torch.no_grad()
def memory(models: dict, sized: Sized) -> list[str]:
    """How far hidden groups stand out in invented markets: asleep for three years, for eight, small and awake."""
    path, found = "data/panels/planted_pilot.npz", {}
    for days, asleep, text in ((1640, 1008, "asleep 3 years"), (3000, 2268, "asleep 8 years")):
        for seed in range(4):
            groups, _ = invent(seed, path, days, asleep)
            market = Market(path, DEVICE)
            market.remember()
            b = market.whole(0)
            f = b.e[0].mean(1)
            z = b.e[0] / b.e[0].pow(2).sum(0).sqrt()
            link = (z.T @ (f / f.norm())).cpu().numpy()
            free = np.setdiff1d(np.arange(600), np.concatenate(list(groups.values())))
            for name, C in forecasts(b, models, sized).items():
                rest = C[0].cpu().numpy() - np.outer(link, link)
                out = rest[np.ix_(free, free)][np.triu_indices(len(free), 1)]
                for key, label in ((("asleep", 16, 0.4), text), (("recent", 16, 0.4), "awake 6 months"),
                                   (("awake", 8, 0.2), "8 stocks, link 0.2"),
                                   (("awake", 4, 0.2), "4 stocks, link 0.2")):
                    who = groups[key]
                    inside = rest[np.ix_(who, who)][np.triu_indices(len(who), 1)].mean()
                    found.setdefault((name, label), []).append((inside - out.mean()) / out.std())
    os.remove(path)
    labels = list(dict.fromkeys(k[1] for k in found))
    return ["model | " + " | ".join(labels)] + [f"{n} | " + " | ".join(f"{np.mean(found[n, x]):.1f}" for x in labels)
                                                for n in dict.fromkeys(k[0] for k in found)]


def compare(rows: list, kind: str, names: list[str], against: str) -> dict[str, str]:
    """Mean gap with a model, date by date, and its t."""
    out = {}
    for n in names:
        d = np.array([r[kind, n] - r[kind, against] for r in rows])
        out[n] = "" if n == against else f"{d.mean():+.4f} ({d.mean() / d.std(ddof=1) * len(d) ** 0.5:+.1f})"
    return out


def main() -> None:
    """Write the tables and the maps."""
    say = []
    market = Market("data/panels/market.npz", DEVICE)
    market.remember()
    runs = {os.path.basename(os.path.dirname(p))[10:].removesuffix("_s0"): p
            for p in sorted(glob.glob(f"{RUNS}/cross2010_*/model.pt"))}
    models = {n: load(runs[n], DEVICE) for n in [*ORDER, *(x for x in runs if x not in ORDER)] if n in runs}
    sized = Sized(market, market.grid("1998-01-01", "2010-01-01")[::13])
    rows, kept = look(market, models, sized, "2010-01-01", "2027-01-01", True)
    del market
    china = Market("data/panels/china.npz", DEVICE)
    china.remember()
    far, _ = look(china, models, sized, "2010-01-01", "2027-01-01", False)
    del china
    names = [k[1] for k in rows[0] if k[0] == "next"]
    for text, (a, b) in PERIODS.items():
        some, other = ([r for r in x if a <= r["date"][:4] < b] for x in (rows, far))
        say.append(f"\n{text}: surprise against the linear model (t), {len(some)} dates; China {len(other)} dates")
        say.append("model | next days | hidden days | companies never met | China, next days")
        cols = [compare(some, k, names, "linear") for k in ("next", "hidden", "never met")]
        cols.append(compare(other, "next", names, "linear") if len(other) > 2 else dict.fromkeys(names, ""))
        say += [f"{n} | " + " | ".join(c[n] for c in cols) for n in names]
        say.append("linear itself | " + " | ".join(f"{np.mean([r[k, 'linear'] for r in some]):.4f}"
                                                   for k in ("next", "hidden", "never met")))
    print("\n".join(say), flush=True)
    with ProcessPoolExecutor(4) as pool:
        held = list(pool.map(hold, kept, chunksize=8))
    days = Stocks()
    for text, (a, b) in PERIODS.items():
        part = [f"\n{text}: portfolios, buy only, no costs",
                "model | risks that weigh on the map, built | 3 months later | market % | EVEN volatility % "
                "| return / volatility | fall % | LEAST MOVEMENT volatility % | return / volatility | fall % "
                "| 2020 | 2022 | stocks that count"]
        for n in ["same risk", *names]:
            mine = [h for h in held if h["name"] == (names[0] if n == "same risk" else n)
                    and a <= str(days.dates[h["k"]])[:4] < b]
            when = np.concatenate([days.dates[h["k"]:h["k"] + HORIZON] for h in mine])
            text_ = [f"{np.mean([h[c] for h in mine]) * u:.0f}"
                     for c, u in (("built", 1), ("after", 1), ("market", 100))]
            for c in ("path", "least"):
                p = np.concatenate([h["flat" if n == "same risk" else c] for h in mine])
                level = np.concatenate([[1], np.cumprod(1 + p)])
                text_ += [f"{100 * p.std() * 252 ** 0.5:.1f}", f"{p.mean() / p.std() * 252 ** 0.5:.2f}",
                          f"{100 * (1 - level / np.maximum.accumulate(level)).max():.0f}"]
            for c, d in FALLS.values():
                inside = (when >= np.datetime64(c)) & (when <= np.datetime64(d))
                level = np.cumprod(1 + p[inside])
                text_.append(f"{100 * (1 - level / np.maximum.accumulate(level)).max():.0f}" if inside.any() else "")
            text_.append(f"{np.mean([h['held'] for h in mine]):.0f}")
            part.append(f"{n} | " + " | ".join(["", "", "", *text_[3:-1], ""] if n == "same risk" else text_))
        say += part
        print("\n".join(part), flush=True)
    part = ["\ninvented markets: how far a hidden group stands out (seen above 2)", *memory(models, sized)]
    print("\n".join(part))
    with open(f"{OUT}/result.txt", "w") as f:
        f.write("\n".join(say + part) + "\n")
    os.makedirs(f"{OUT}/maps", exist_ok=True)
    for n in names:  # the map of the stocks and of the portfolio, at the first date and at the last one
        mine = [h for h in held if h["name"] == n]
        for h, tag in ((mine[0], "first"), (mine[-1], "last")):
            some = np.random.default_rng(0).uniform(0.5, 1.5, len(h["s"]))
            vol = days.window(h["k"] - 252, h["k"], h["s"]).std(0) + 1e-3
            low = h["low"] * vol / (h["low"] * vol).sum()
            held_by = {"any weights": some / some.sum(), "least movement": low, "even": h["x"]}
            draw(days, h["k"], h["s"], h["b"], held_by,
                 h["later"], f"{OUT}/maps/{n.replace(' ', '_')}_{tag}.png", f"{n}. ")


if __name__ == "__main__":
    main()
