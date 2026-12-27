"""G19: the complete aim of the owner, equal shares of risk AND a small total risk, the market being one of the risks.

    python docs/gap/balance.py            # needs data/panels/classes.npz (classes.py map); writes docs/gap/balance.txt

Every 65 days from 2008, buying only, 5 % at most in each asset. The links come from the network of stage 1 (64 risks
and weak links, learned on American stocks before 2010). Risks: the market (common movement of the assets) and 30
latent risks turned to touch few assets. Share of a risk: (exposure of the portfolio)^2, over the sum for all risks.
Aim: least log(variance) - a x entropy of these shares. a = 0: least movement; "only evenness": the first half of the
aim alone, as tested before. Costs: 0.1 % of what is traded. The rule 3 to 1 holds the S&P 500, long government bonds
and gold, by quarters too. The 900 stocks of this file were chosen by their volume over their whole life, which flatters
"stocks alone": balance_stocks.py does it again without this fault.
"""

import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from docs.gap.classes import FUNDS  # noqa: E402
from docs.gap.common import World  # noqa: E402
from docs.latent.common import turn  # noqa: E402

FILE, KEPT, RISKS, NEXT, COST = "data/panels/classes.npz", "results/gap/classes", 30, 65, 1e-3
MADE = "results/gap/balance.pkl"  # portfolios made; "again" makes them again
FORCES = (0.0, 0.1, 0.3, 1.0, 3.0, 1e4)


def links() -> None:
    """Links of the mixed assets at each date."""
    from src.risknet.data import Market
    from src.risknet.train import load
    from src.world import query
    os.makedirs(KEPT, exist_ok=True)
    kind = query("select id, family from asset")
    kinds = dict(zip(kind["id"], kind["family"]))
    market = Market(FILE)
    model = load("results/risknet/pilot/cross2010_risks64linkslong_s0/model.pt")
    for g in market.grid("2008-01-01", "2027-01-01", horizon=0)[::13]:
        s, k = market.members(int(g)), int(market.reb[g])
        what = np.array([list(FUNDS).index(kinds[i]) + 1 if kinds[i] in FUNDS else 0 for i in market.permno[s]])
        keep = np.sort(np.concatenate([np.flatnonzero(what == 0)[:400], np.flatnonzero(what > 0)]))
        with torch.no_grad():
            C = model(market.batch(np.array([g]), [keep])).C[0].numpy()
        np.savez(f"{KEPT}/{k}.npz", C=C.astype(np.float32), s=s[keep], what=what[keep])


def weights(C: np.ndarray, vol: np.ndarray, force: float, with_market: bool,
            chance: int | None = None, cap: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Money in each asset, and the shares of the risks (market first).

    chance: above 0, latent axes turned at random; below 0, latent risks given to the wrong stocks.
    """
    beta = C.sum(1) / C.sum() ** 0.5
    size, axes = np.linalg.eigh(C - np.outer(beta, beta))
    b = axes[:, -RISKS:] * size[-RISKS:].clip(1e-4) ** 0.5
    g = np.random.default_rng(abs(chance or 0))
    axes = np.linalg.qr(g.normal(size=(RISKS, RISKS)))[0] if (chance or 0) > 0 else turn(b, 40)
    b = b @ axes
    b = np.column_stack([beta, b[g.permutation(len(b))] if (chance or 0) < 0 else b])
    S = torch.tensor(C * np.outer(vol, vol) * 252, dtype=torch.float32)
    B = torch.tensor(b * vol[:, None] * 252 ** 0.5, dtype=torch.float32)
    score = torch.tensor(-np.log(vol), dtype=torch.float32)
    score = (score + 0.1 * torch.randn(len(vol), generator=torch.Generator().manual_seed(0))).requires_grad_()
    opt = torch.optim.Adam([score], 0.1)

    def money() -> torch.Tensor:
        w = torch.softmax(score, 0)
        for _ in range(6 if cap == 0.05 else 25):
            w = w.clamp(max=cap)
            w = w / w.sum()
        return w
    steps = 300
    for i in range(steps):
        opt.param_groups[0]["lr"] = 0.1 * (1 - i / steps) + 0.002
        w = money()
        c = (B.T @ w) ** 2
        q = c if with_market else c[1:]
        q = q / q.sum() + 1e-12
        loss = ((w @ S @ w).log() + force * (q * q.log()).sum()) / max(1, force)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        w = money()
        c = (B.T @ w) ** 2
        return w.double().numpy(), (c / c.sum()).numpy()


def one(k: int) -> dict:
    """All the portfolios of one date, and what became of them."""
    torch.set_num_threads(1)
    if not hasattr(one, "ret"):
        with np.load(FILE) as z:
            one.ret = z["ret"]  # type: ignore[attr-defined]
    ret, out = one.ret, {}  # type: ignore[attr-defined]
    with np.load(f"{KEPT}/{k}.npz") as z:
        C, s, what = z["C"].astype(np.float64), z["s"], z["what"]
    C = C + np.diag(1 - np.diag(C))
    vol = np.clip(np.nan_to_num(ret[k - 252:k, s]), -0.3, 0.3).std(0).astype(np.float64) + 1e-4
    after = np.nan_to_num(ret[k:k + NEXT, s]).astype(np.float64)
    for title, who in (("all assets", np.arange(len(s))), ("stocks alone", np.flatnonzero(what == 0))):
        for force in FORCES if title == "all assets" else (0.0, 1.0, 1e4):
            for m in (True, False) if force in (1.0, 1e4) else (True,):
                w, q = weights(C[np.ix_(who, who)], vol[who], force, m)
                name = "only evenness" if force > 1e3 else f"a = {force:g}"
                name = f"{title}, {name}{'' if m else ', market apart'}"
                value = w * np.cumprod(1 + after[:, who], 0)
                path = value.sum(1)
                full = np.zeros(ret.shape[1])
                full[s[who]] = w
                out[name] = {"r": path / np.append(1, path[:-1]) - 1, "w": full,
                             "bets": np.exp(-(q * np.log(q + 1e-12)).sum()), "market": q[0],
                             "class": np.array([w[what[who] == j].sum() for j in range(5)])}
    return out


def main() -> None:
    """Accounts and steadiness."""
    if not os.path.isdir(KEPT):
        links()
    rows = sorted(int(f[:-4]) for f in os.listdir(KEPT))
    if os.path.exists(MADE) and "again" not in sys.argv:
        with open(MADE, "rb") as f:
            found = pickle.load(f)
    else:
        with ProcessPoolExecutor(4) as pool:
            found = list(pool.map(one, rows, chunksize=3))
        with open(MADE, "wb") as f:
            pickle.dump(found, f)
    with np.load(FILE) as z:
        dates = z["dates"]
    end = min(rows[-1] + NEXT, len(dates))
    days, world = dates[rows[0]:end], World()
    at = np.searchsorted(world.dates, days).clip(max=len(world.dates) - 1)
    bill, spy = world.bill[at], world.funds["SPY"][at]
    three = np.column_stack([spy, world.funds["VUSTX"][at], world.funds["GLD"][at]])
    table = {"S&P 500": (spy, 0.0, np.nan, np.nan, np.eye(5)[0])}
    parts, before = [], None
    for i, k in enumerate(rows):
        a = at[k - rows[0]]
        v = np.column_stack([world.funds[n][a - 252:a] for n in ("SPY", "VUSTX", "GLD")]).std(0)
        w = np.array([3, 1, 1]) / v
        w = w / w.sum()
        path = (w * np.cumprod(1 + three[NEXT * i:NEXT * i + NEXT], 0)).sum(1)
        r = path / np.append(1, path[:-1]) - 1
        r[0] -= COST * (0 if before is None else np.abs(w - before).sum())
        before = w
        parts.append(r)
    table["3 to 1"] = (np.concatenate(parts), np.nan, np.nan, np.nan, np.zeros(5))
    for n in found[0]:
        r, moved = [], []
        for i, f in enumerate(found):
            x = f[n]["r"].copy()
            if i:
                moved.append(np.abs(f[n]["w"] - found[i - 1][n]["w"]).sum())
                x[0] -= COST * moved[-1]
            r.append(x[:max(0, end - rows[i])])
        table[n] = (np.concatenate(r), np.mean(moved) * 2, np.mean([f[n]["bets"] for f in found]),
                    np.mean([f[n]["market"] for f in found]), np.mean([f[n]["class"] for f in found], 0))
    text, year = [], days.astype("datetime64[Y]").astype(int) + 1970
    quarter = np.arange(len(days)) // NEXT
    state = np.array([np.prod(1 + spy[quarter == q]) - 1 for q in np.unique(quarter)])
    for a, b in ((2008, 2027), (2008, 2014), (2014, 2027), (2022, 2023)):
        ok = (year >= a) & (year < b)
        text.append(f"\n{days[ok][0]} to {days[ok][-1]} | return | volatility | Sharpe | largest fall | worst year | "
                    "at 10 % of volatility, a quarter when stocks fall by 5 % | when they rise by 5 % | between | "
                    "traded a year | bets when built | share of the market | stocks bonds materials currencies estate")
        for n, (r, moved, bets, market, cls) in table.items():
            r = r[:len(days)]
            x, w = (r - bill)[ok], np.cumprod(np.append(1, 1 + r[ok]))
            even = (r - bill) * 0.1 / (x.std() * 252 ** 0.5)
            q = np.array([even[(quarter == j) & ok].sum() for j in np.unique(quarter)])
            some = np.array([ok[quarter == j].all() for j in np.unique(quarter)])
            kinds = [q[some & c] for c in (state < -.05, state > .05, np.abs(state) <= .05)]
            worst = min(np.prod(1 + r[year == y]) - 1 for y in np.unique(year[ok]))
            text.append(f"{n} | {100 * (w[-1] ** (252 / ok.sum()) - 1):.1f} | {100 * x.std() * 252 ** .5:.1f} | "
                        f"{x.mean() / x.std() * 252 ** .5:.2f} | "
                        f"{100 * (1 - w / np.maximum.accumulate(w)).max():.0f} | "
                        f"{100 * worst:.0f} | " + " | ".join(f"{100 * z.mean():+.1f}" if len(z) else "" for z in kinds)
                        + f" | {moved:.1f} | {bets:.0f} | {100 * market:.0f} % | "
                        + " ".join(f"{100 * c:.0f}" for c in cls))
    print("\n".join(text))
    with open("docs/gap/balance.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
