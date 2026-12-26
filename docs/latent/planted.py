"""Invented markets where the hidden risks are known: which ones does each model find? Nothing is trained.

    python docs/latent/planted.py

600 stocks, six years of daily returns with fat tails, one market, and hidden groups that share a movement of their own.
Three kinds of groups: always awake; awake for one year, three to four years ago, then asleep; awake for the last six
months only. The models are those trained on America until 2021. A group is found when the links forecast inside it
stand out: more than 2 spreads above the links forecast between stocks that share nothing. "Blind": the same network
without the 22 descriptions of each stock (size, volatility, momentum...), which mean nothing in an invented market.
"""

import glob
import os
import sys
from dataclasses import replace

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from src.risknet.classic import pca, shrinkage  # noqa: E402
from src.risknet.data import Market  # noqa: E402
from src.risknet.model import gaussian_loss  # noqa: E402
from src.risknet.train import load  # noqa: E402

DAYS, STOCKS, AHEAD, MARKETS = 1640, 600, 63, 6
SIZES, LINKS = (4, 8, 16, 32), (0.05, 0.1, 0.2, 0.4)
ARMS = ("linear", "attention", "bottleneck", "student", "vae")


def invent(seed: int, path: str, days: int = DAYS, asleep: int = 1008) -> tuple[dict[tuple, np.ndarray], np.ndarray]:
    """
    Write one market.

    :param asleep (int): Days since the sleeping groups woke up, for one year
    :return groups (dict): (kind, size, link) -> members
    :return truth (np.ndarray): True correlations over the days to come; a sleeping group stays asleep
    """
    g, groups, at = np.random.default_rng(seed), {}, 0
    order = g.permutation(STOCKS)
    kinds = [("awake", s, c) for s in SIZES for c in LINKS]
    kinds += [(k, 16, c) for k in ("asleep", "recent") for c in (0.1, 0.2, 0.4)]
    for kind in kinds:
        groups[kind] = np.sort(order[at:at + kind[1]])
        at += kind[1]
    beta, vol = np.clip(g.normal(1, 0.3, STOCKS), 0.2, 2), np.exp(g.normal(np.log(0.018), 0.35, STOCKS))
    parts, truth = [], np.eye(STOCKS)
    for share in (0.3, 0.7):  # night, then day: the same groups in both
        own = g.standard_t(5, (days, STOCKS)) / (5 / 3) ** 0.5
        for (kind, _, link), who in groups.items():
            on = np.ones(days, bool)
            now = days - AHEAD
            if kind != "awake":
                on[:] = False
                on[slice(now - asleep, now - asleep + 252) if kind == "asleep" else slice(now - 126, days)] = True
            common = (g.standard_t(5, days) / (5 / 3) ** 0.5)[:, None]
            own[:, who] = np.where(on[:, None], link ** 0.5 * common + (1 - link) ** 0.5 * own[:, who], own[:, who])
        m = g.standard_t(5, days)[:, None] / (5 / 3) ** 0.5
        parts.append(share ** 0.5 * vol * (0.5 * beta * m + (1 - 0.25 * beta ** 2).clip(0.1) ** 0.5 * own))
    for (kind, _, link), who in groups.items():
        if kind != "asleep":
            truth[np.ix_(who, who)] = link + (1 - link) * np.eye(len(who))
    load_ = 0.5 * beta / (0.25 * beta ** 2 + (1 - 0.25 * beta ** 2).clip(0.1)) ** 0.5
    rest = (1 - load_ ** 2) ** 0.5
    truth = np.outer(load_, load_) + truth * np.outer(rest, rest)
    np.fill_diagonal(truth, 1)
    night, ret = parts[0], np.clip(parts[0] + parts[1], -0.6, 0.6)
    dates = np.arange(days) + np.datetime64("2010-01-01")
    np.savez(path, dates=dates, reb=np.array([days - AHEAD]), universe=np.arange(STOCKS)[None].astype(np.int32),
             permno=np.arange(STOCKS), ticker=np.arange(STOCKS).astype(str), ret=ret.astype(np.float32),
             night=night.astype(np.float32), price=np.full_like(ret, 50, np.float32),
             span=(ret ** 2).astype(np.float32),
             dollars=np.broadcast_to(np.exp(g.normal(16, 1, STOCKS)), ret.shape).astype(np.float32))
    return groups, truth


@torch.no_grad()
def main() -> None:
    """Print how far each kind of group stands out for each model."""
    path = "data/panels/planted.npz"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    models = {a: [load(f, device) for f in sorted(glob.glob(f"results/risknet/final/cross2022_{a}_s*/model.pt"))]
              for a in ARMS}
    found, error, false, part = {}, {}, {}, {}
    for seed in range(MARKETS):
        groups, truth = invent(seed, path)
        market = Market(path, device)
        b = market.whole(0)
        C = {"PCA 10": pca(b, 10, 1260), "PCA 64": pca(b, 64, 1260), "shrinkage": shrinkage(b, 1260)}
        C |= {a: torch.stack([m(b).C for m in runs]).mean(0) for a, runs in models.items()}
        blind = replace(b, x=torch.zeros_like(b.x))
        C |= {f"{a} blind": torch.stack([m(blind).C for m in models[a]]).mean(0) for a in ("linear", "attention")}
        real = torch.tensor(truth, dtype=torch.float32, device=device)[None]
        size = torch.eye(STOCKS, device=device)[None]
        for name, c in (C | {"the truth": real, "no link": size}).items():
            error.setdefault(name, []).append(gaussian_loss(c, b.y).item())
        f = b.e[0].mean(1)
        z = b.e[0] / b.e[0].pow(2).sum(0).sqrt()
        link = (z.T @ (f / f.norm())).cpu().numpy()
        real_rest = truth - np.outer(link, link)
        free = np.setdiff1d(np.arange(STOCKS), np.concatenate(list(groups.values())))
        for name, c in C.items():
            rest = c[0].cpu().numpy() - np.outer(link, link)  # market removed
            out = rest[np.ix_(free, free)][np.triu_indices(len(free), 1)]
            false.setdefault(name, []).append(out.std())
            for key, who in groups.items():
                inside = rest[np.ix_(who, who)][np.triu_indices(len(who), 1)].mean()
                found.setdefault((key, name), []).append((inside - out.mean()) / out.std())
                if key[0] == "awake" and key[2] >= 0.2:
                    part.setdefault((key[1], name), []).append((inside - out.mean()) / real_rest[np.ix_(who, who)][
                        np.triu_indices(len(who), 1)].mean())
    os.remove(path)
    names, key_ = list(C), ("asleep", 16, 0.4)
    print("how far the group stands out, in spreads (found above 2)")
    print("group | stocks | link | " + " | ".join(names))
    for key in groups:
        print(" | ".join(map(str, key)), "|", " | ".join(f"{np.mean(found[key, n]):.1f}" for n in names))
    print("\nfalse links (spread of the links forecast between stocks that share nothing)")
    print(" | ".join(f"{n} {np.mean(false[n]):.3f}" for n in names))
    print("part of a true link that is forecast, groups of links 0.2 and 0.4, by size")
    for size_ in SIZES:
        print(size_, "|", " | ".join(f"{np.mean(part[size_, n]):.0%}" for n in names))
    base, best = np.mean(error["no link"]), np.mean(error["the truth"])
    print("\nshare of what can be known that is captured (truth = 100 %):")
    print(" | ".join(f"{n} {100 * (base - np.mean(error[n])) / (base - best):.0f} %" for n in names))
    print("KEY truth captured: " + ", ".join(f"{n} {100 * (base - np.mean(error[n])) / (base - best):.0f} %" for n in (
        "PCA 10", "linear", "attention", "vae")) + "; group asleep, link 0.4: "
          f"PCA 10 {np.mean(found[key_, 'PCA 10']):.1f}, attention {np.mean(found[key_, 'attention']):.1f} spreads")


if __name__ == "__main__":
    main()
