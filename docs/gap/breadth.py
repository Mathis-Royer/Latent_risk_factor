"""G24: risks shared by two companies or by a hundred: who carries them, do they last, how to spread the money.

    python docs/gap/breadth.py            # writes docs/gap/breadth.txt

Stocks, links, accounts, costs and periods of balance_stocks.py. "That count": (sum |x|)^2 / sum x^2.
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from docs.gap.balance import RISKS  # noqa: E402
from docs.gap.common import LAST, LINKS, SLEEVES, World  # noqa: E402
from docs.gap.stage2 import YEAR  # noqa: E402
from docs.latent.common import turn  # noqa: E402
from src.risknet.backtest import Order, sharpe_interval, simulate  # noqa: E402

SIZE = 500
# limit per stock, each company counted as a risk, room by breadth, price on the risk of the companies
PLANS = {"no limit": (1.0, False, False, 0.0), "at most 5 %": (0.05, False, False, 0.0),
         "at most 2 %": (0.02, False, False, 0.0),
         "no limit, each company counted as a risk": (1.0, True, False, 0.0),
         "at most 2 %, room by the number of companies": (0.02, False, True, 0.0)}
PLANS |= {f"no limit, price {c:g} on the risk of the companies": (1.0, False, False, c) for c in (0.5, 1.0, 2.0)}


def count(x: np.ndarray) -> np.ndarray:
    """Number that count, by column."""
    return np.abs(x).sum(0) ** 2 / (x ** 2).sum(0)


def pieces(C: np.ndarray, vol: np.ndarray) -> tuple[np.ndarray, ...]:
    """Links with the market, exposures to the latent risks, part proper to each stock (volatility), all of size one."""
    beta = C.sum(1) / C.sum() ** 0.5
    size, axes = np.linalg.eigh(C - np.outer(beta, beta))
    b = axes[:, -RISKS:] * size[-RISKS:].clip(1e-4) ** 0.5
    b = b @ turn(b, 40)
    return beta, b, (1 - beta ** 2 - (b ** 2).sum(1)).clip(0.01) ** 0.5


def solve(C: np.ndarray, vol: np.ndarray, plan: tuple, known: tuple | None = None) -> np.ndarray:
    """Weights given by one rule: limit per stock, companies counted as risks, room by breadth, price."""
    cap, companies, room, price = plan
    beta, b, own = known or pieces(C, vol)
    S = torch.tensor(C * np.outer(vol, vol) * YEAR, dtype=torch.float32)
    B = torch.tensor(np.column_stack([beta, b]) * vol[:, None] * YEAR ** 0.5, dtype=torch.float32)
    D = torch.tensor((own * vol) ** 2 * YEAR, dtype=torch.float32)
    aim = torch.ones(RISKS + 1)
    if room:
        broad = (b ** 2).sum(0) ** 2 / (b ** 4).sum(0)
        aim[1:] = torch.tensor(broad / broad.mean())
    aim = aim / aim.sum()
    noise = torch.randn(len(vol), generator=torch.Generator().manual_seed(0))
    score = (torch.tensor(-np.log(vol), dtype=torch.float32) + 0.1 * noise).requires_grad_()
    opt = torch.optim.Adam([score], 0.1)

    def money() -> torch.Tensor:
        w = torch.softmax(score, 0)
        for _ in range(0 if cap == 1 else 25):
            w = w.clamp(max=cap)
            w = w / w.sum()
        return w
    for i in range(300):
        opt.param_groups[0]["lr"] = 0.1 * (1 - i / 300) + 0.002
        w = money()
        q = (B.T @ w) ** 2
        if companies:
            q = torch.cat([q, w ** 2 * D])
        q = q / q.sum() + 1e-12
        loss = (w @ S @ w).log() + (q * (q.log() - (0 if companies else aim.log()))).sum()
        loss = (loss + price * (w ** 2 * D).sum().log()) / (1 + price)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return money().double().numpy()


def one(job: tuple) -> tuple[dict, dict, np.ndarray]:
    """Portfolios of one date; what they hold; for each latent risk: companies that carry it, size announced, seen."""
    torch.set_num_threads(1)
    model, k, vol, after = job
    C = np.load(f"{LINKS}/{model}/{k}.npy")[:SIZE, :SIZE].astype(np.float64)
    C = C + np.diag(1 - np.diag(C))
    beta, b, own = pieces(C, vol)
    broad = (b ** 2).sum(0) ** 2 / (b ** 4).sum(0)
    # Does the risk last? Agitation of its own basket, beyond unrelated stocks, announced and over the next 60 days.
    u, z = b / np.linalg.norm(b, axis=0), after / after.std(0).clip(1e-6)
    z = z - np.outer(z @ beta / (beta @ beta), beta)
    left = 1 - beta ** 2
    said = np.einsum("ik,ij,jk->k", u, C - np.outer(beta, beta), u) - (u ** 2 * left[:, None]).sum(0)
    seen = ((z @ u) ** 2).mean(0) - (u ** 2 * (z ** 2).mean(0)[:, None]).sum(0)
    made, what = {}, {}
    for name, plan in PLANS.items():
        x = solve(C, vol, plan, (beta, b, own))
        c = ((np.column_stack([beta, b]) * vol[:, None]).T @ x) ** 2
        parts = x[:, None] * vol[:, None] * b
        few = np.argsort(broad)[:6]
        made[name] = x
        what[name] = (1 / (x ** 2).sum(), x.max(), ((x * own * vol) ** 2).sum() ** 0.5 * YEAR ** 0.5, c[0] / c.sum(),
                      np.median(count(parts)), np.median(count(parts[:, few])),
                      c[1:][few].sum() / c[1:].sum(), np.sort(x)[-10:].sum(),
                      x[x > 0.95 * plan[0]].sum())
    return made, what, np.stack([broad, said, seen])


def main() -> None:
    """The risks, then the accounts."""
    world, text = World(), []
    for model, since in (("linear", 2005), ("risks64linkslong", 2010)):
        rows = [k for k in world.rows(f"{since - 1}-10-01") if os.path.exists(f"{LINKS}/{model}/{k}.npy")]
        jobs = [(model, k, world.move(k, world.stocks(k)[:SIZE]),
                 np.nan_to_num(world.ret[k:k + 60, world.stocks(k)[:SIZE]]).astype(np.float64)) for k in rows]
        with ProcessPoolExecutor(4) as pool:
            made = list(pool.map(one, jobs, chunksize=2))
        risks = np.stack([m[2] for m in made])
        order = np.argsort(risks[:, 0], 1)
        fifth = np.stack([np.take_along_axis(risks[:, i], order, 1) for i in range(3)]).reshape(3, len(rows), 5, 6)
        text.append(f"\n{model}, the 30 latent risks from the narrowest fifth to the broadest | "
                    f"companies that count in "
                    "each | agitation announced beyond unrelated stocks | seen over the next 60 days | kept")
        for j in range(5):
            n, said, seen = fifth[0, :, j].mean(), fifth[1, :, j].mean(), fifth[2, :, j].mean()
            text.append(f"fifth {j + 1} | {n:.0f} | {said:.2f} | {seen:.2f} | {100 * seen / said:.0f} %")
        orders = []
        for k, (w, _, _) in zip(rows, made):
            s = world.stocks(k)
            orders.append(Order(k, s, np.stack([np.pad(w[n], (0, len(s) - SIZE)) for n in PLANS])))
        first, end = np.searchsorted(world.dates, np.array([f"{since}-01-01", LAST], "datetime64[D]"))
        first = max(first, rows[1])
        # The limit of the simulator itself is lifted: each rule carries its own.
        out = simulate(world.ret, world.market.price, world.market.dollars, world.bill, orders, first, end, SLEEVES)
        spy, bill = world.funds["SPY"][first:end], world.bill[first:end]
        quarter, year = np.arange(len(spy)) // 63, world.dates[first:end].astype("datetime64[Y]").astype(int) + 1970
        state = np.array([np.prod(1 + spy[quarter == q]) - 1 for q in np.unique(quarter)])
        base = out["return"][:, list(PLANS).index("at most 2 %")] - bill
        for a, z in ((since, 2027), (since, 2014), (2014, 2027)):
            ok = (year >= a) & (year < z)
            some = np.array([ok[quarter == j].all() for j in np.unique(quarter)])
            text.append(f"\n{model}, {a}-{z - 1} | return | volatility | Sharpe | less that of 2 %, 95 % | fall | "
                        f"{(some & (state < -.05)).sum()} quarters of loss, at 10 % of volatility | gains | between | "
                        "variance shared with the index | stocks held | that count | largest weight | "
                        "volatility of the "
                        "companies | market among the 31 risks | companies that count in a risk held | in the six "
                        "narrowest | share of these six in the latent risk | traded a year | ten largest | "
                        "money at the "
                        "limit")
            for i, n in enumerate(PLANS):
                r = out["return"][:, i]
                x, w = (r - bill)[ok], np.cumprod(np.append(1, 1 + r[ok]))
                low, high = sharpe_interval(x, base[ok], draws=1000, block=63)
                q = np.array([((r - bill) * 0.1 / (x.std() * YEAR ** .5))[quarter == j].sum()
                              for j in np.unique(quarter)])
                kinds = [q[some & c].mean() for c in (state < -0.05, state > 0.05, np.abs(state) <= 0.05)]
                v = np.mean([m[1][n] for m in made], 0)
                text.append(f"{n} | {100 * (w[-1] ** (YEAR / ok.sum()) - 1):.1f} | {100 * x.std() * YEAR ** .5:.1f} | "
                            f"{x.mean() / x.std() * YEAR ** .5:.2f} | {low:+.2f} {high:+.2f} | "
                            f"{100 * (1 - w / np.maximum.accumulate(w)).max():.0f} | "
                            + " | ".join(f"{100 * y:+.1f}" for y in kinds)
                            + f" | {100 * np.corrcoef(r[ok], spy[ok])[0, 1] ** 2:.0f} % | "
                            f"{out['stocks'][ok, i].mean():.0f} | {v[0]:.0f} | {100 * v[1]:.1f} % | "
                            f"{100 * v[2]:.1f} % | "
                            f"{100 * v[3]:.0f} % | {v[4]:.0f} | {v[5]:.0f} | {100 * v[6]:.0f} % | "
                            f"{out['traded'][ok, i].mean() * YEAR:.1f} | "
                            f"{100 * v[7]:.0f} % | {100 * v[8]:.0f} %")
    print("\n".join(text))
    with open("docs/gap/breadth.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
