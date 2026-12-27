"""G30. Is evenness between latent risks worth more than simply holding less market?

    python docs/gap/budget.py            # writes docs/gap/budget.txt

Accounts of breadth.py: 500 most traded American stocks, 5 % at most, two halves renewed in turn, after costs. Links:
linear model since 2005, network (64 risks and weak links, taught again on these stocks, first draw) since 2010.
All rules pay 0.5 on the risk of the companies. "Budget": no evenness, but the share of the market among the 31 risks
is brought to that of the formula at the same date. Last columns: balance when built, then over the 63 days that follow
(moves of the risks read on the stocks themselves), as exp(entropy of the shares).
"""

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from docs.gap.breadth import pieces  # noqa: E402
from docs.gap.common import LAST, LINKS, SLEEVES, World  # noqa: E402
from docs.gap.stage2 import YEAR  # noqa: E402
from src.risknet.backtest import Order, sharpe_interval, simulate  # noqa: E402

SIZE, PRICE, KIND = 500, 0.5, "weighted past"
RULES = ("formula, volatility of the past year", "formula, new volatility", "no evenness, new volatility",
         "no evenness, budget of market, new volatility")
FULL = RULES[1]


def make(C: np.ndarray, vol: np.ndarray, known: tuple, even: float, budget: float | None) -> tuple[np.ndarray, float]:
    """Weights of one rule, and the share of the market among the risks."""
    beta, b, own = known
    S = torch.tensor(C * np.outer(vol, vol) * YEAR, dtype=torch.float32)
    B = torch.tensor(np.column_stack([beta, b]) * vol[:, None] * YEAR ** 0.5, dtype=torch.float32)
    D = torch.tensor((own * vol) ** 2 * YEAR, dtype=torch.float32)
    noise = torch.randn(len(vol), generator=torch.Generator().manual_seed(0))
    score = (torch.tensor(-np.log(vol), dtype=torch.float32) + 0.1 * noise).requires_grad_()
    opt = torch.optim.Adam([score], 0.1)

    def money() -> torch.Tensor:
        w = torch.softmax(score, 0)
        for _ in range(25):
            w = w.clamp(max=0.05)
            w = w / w.sum()
        return w
    for i in range(300):
        opt.param_groups[0]["lr"] = 0.1 * (1 - i / 300) + 0.002
        w = money()
        q = (B.T @ w) ** 2
        q = q / q.sum() + 1e-12
        loss = (w @ S @ w).log() + even * (q * q.log()).sum() + PRICE * (w ** 2 * D).sum().log()
        if budget is not None:
            loss = loss + 100 * (q[0] - budget) ** 2
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        w = money()
        q = (B.T @ w) ** 2
        return w.double().numpy(), float(q[0] / q.sum())


def bets(c: np.ndarray) -> float:
    """Number of risks that count."""
    q = c / c.sum() + 1e-12
    return float(np.exp(-(q * np.log(q)).sum()))


def one(job: tuple) -> tuple[list, list]:
    """The four portfolios of one date."""
    torch.set_num_threads(1)
    model, k, past, vol, ahead = job
    if model == "linear":
        C = np.load(f"{LINKS}/linear/{k}.npy")[:SIZE, :SIZE].astype(np.float64)
    else:
        with np.load(f"{LINKS}/{model}/{k}.npz") as z:
            C = z["C"].astype(np.float64)
    C = C + np.diag(1 - np.diag(C))
    known = pieces(C, vol)
    first, full = make(C, past, known, 1.0, None), make(C, vol, known, 1.0, None)
    made = [first, full, make(C, vol, known, 0.0, None), make(C, vol, known, 0.0, full[1])]
    B, what = np.column_stack(known[:2]), []
    z = ahead / (ahead.std(0) + 1e-6)
    f = z @ np.linalg.solve(B.T @ B + 0.05 * np.eye(B.shape[1]), B.T).T  # daily moves of the 31 risks
    for i, (w, market) in enumerate(made):
        x = w * (past if not i else vol)
        c = B.T @ x
        seen = ((w * ahead.std(0)) @ B) ** 2 * f.var(0)
        what.append((market, 1 / (w ** 2).sum(), bets(c ** 2), bets(seen) if len(ahead) > 40 else np.nan,
                     seen[0] / seen.sum() if len(ahead) > 40 else np.nan))
    return [m[0] for m in made], what


def main() -> None:
    """Portfolios, then accounts."""
    world, text = World(), []
    with np.load(f"{LINKS}/volatility.npz") as z:
        at = list(z["names"]).index(KIND)
        new = {int(k): np.exp(z[k][at, :SIZE] / 2).astype(np.float64) for k in z.files if k != "names"}
    for model, since in (("linear", 2005), ("one_links_s0", 2010)):
        kept = {int(f.split(".")[0]) for f in os.listdir(f"{LINKS}/{model}")}
        rows = [k for k in world.rows(f"{since - 1}-10-01") if k in kept and k in new]
        jobs = [(model, k, world.move(k, s := world.stocks(k)[:SIZE]), new[k],
                 np.clip(np.nan_to_num(world.ret[k:k + 63, s]), -0.6, 0.6).astype(np.float64)) for k in rows]
        with ProcessPoolExecutor(4) as pool:
            made = list(pool.map(one, jobs, chunksize=2))
        orders = []
        for k, (w, _) in zip(rows, made):
            s = world.stocks(k)
            orders.append(Order(k, s, np.stack([np.pad(x, (0, len(s) - SIZE)) for x in w])))
        first, end = np.searchsorted(world.dates, np.array([f"{since}-01-01", LAST], "datetime64[D]"))
        first = max(first, rows[1])
        out = simulate(world.ret, world.market.price, world.market.dollars, world.bill, orders, first, end, SLEEVES)
        spy, bill = world.funds["SPY"][first:end], world.bill[first:end]
        quarter, year = np.arange(len(spy)) // 63, world.dates[first:end].astype("datetime64[Y]").astype(int) + 1970
        state = np.array([np.prod(1 + spy[quarter == q]) - 1 for q in np.unique(quarter)])
        base = out["return"][:, 1] - bill
        shown = np.nanmean([m[1] for m in made], 0)
        for a, z_ in ((since, 2027), (since, 2014), (2014, 2027)):
            ok = (year >= a) & (year < z_)
            some = np.array([ok[quarter == j].all() for j in np.unique(quarter)])
            text.append(f"\n{model}, {a}-{z_ - 1} | return | volatility | Sharpe | less the formula, 95 % | fall | "
                        f"{(some & (state < -.05)).sum()} quarters of loss, at 10 % of volatility | gains | between | "
                        "variance shared with the index | stocks held | that count | traded a year | "
                        "market among the risks when built | after | risks that count when built | after")
            for i, n in enumerate(["S&P 500", *RULES]):
                r = spy if not i else out["return"][:, i - 1]
                x, w = (r - bill)[ok], np.cumprod(np.append(1, 1 + r[ok]))
                low, high = sharpe_interval(x, base[ok], draws=1000, block=63)
                q = np.array([((r - bill) * 0.1 / (x.std() * YEAR ** .5))[quarter == j].sum()
                              for j in np.unique(quarter)])
                kinds = [q[some & c].mean() for c in (state < -0.05, state > 0.05, np.abs(state) <= 0.05)]
                more = ""
                if i:
                    v = shown[i - 1]
                    more = (f" | {out['stocks'][ok, i - 1].mean():.0f} | {v[1]:.0f} | "
                            f"{out['traded'][ok, i - 1].mean() * YEAR:.1f} | {100 * v[0]:.0f} % | {100 * v[4]:.0f} % | "
                            f"{v[2]:.1f} | {v[3]:.1f}")
                text.append(f"{n} | {100 * (w[-1] ** (YEAR / ok.sum()) - 1):.1f} | {100 * x.std() * YEAR ** .5:.1f} | "
                            f"{x.mean() / x.std() * YEAR ** .5:.2f} | {low:+.2f} {high:+.2f} | "
                            f"{100 * (1 - w / np.maximum.accumulate(w)).max():.0f} | "
                            + " | ".join(f"{100 * y:+.1f}" for y in kinds)
                            + f" | {100 * np.corrcoef(r[ok], spy[ok])[0, 1] ** 2:.0f} %{more}")
    print("\n".join(text))
    with open("docs/gap/budget.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
