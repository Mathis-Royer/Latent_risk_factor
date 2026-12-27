"""G13: do models keep the classes of assets balanced, or lean to one of them by periods?

    python docs/gap/classes.py shares      # the rule 3 to 1, and networks that learn the shares; 1997-2026
    python docs/gap/classes.py map         # the network of stage 1 reads funds among stocks; 2008-2026

"map": the 400 most traded American stocks, and all the funds of bonds, raw materials, currencies and real estate that
trade a million dollars a day (about 20 in 2008, 70 in 2026). The network (64 risks and weak links, learned on
American stocks before 2010) never saw a bond. Its links give, each quarter and by buying only, 5 % at most in each:
the least movement; and the most even mix of risk (least movement once each asset has been brought to the same
volatility). The same with the plain links of the past two years. The rule that chooses stocks refuses what hardly
moves, hence nearly all bonds: funds are added here if they trade enough and have two years of prices.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.getcwd())

from docs.gap.stage2 import YEAR, century, network, run  # noqa: E402

FUNDS = {"bond": "bonds", "raw material": "gold and raw materials", "currency": "currencies",
         "real estate": "real estate"}


def spread(years: np.ndarray, w: np.ndarray, names: list[str], title: str) -> list[str]:
    """Shares of each class: mean, range over the days, then year by year."""
    out = [f"\n{title} | mean | lowest 5 % of days | highest 5 % | "
           + " | ".join(str(y)[2:] for y in np.unique(years))]
    for j, n in enumerate(names):
        v = 100 * w[:, j]
        out.append(f"{n} | {v.mean():.0f} | {np.quantile(v, .05):.0f} | {np.quantile(v, .95):.0f} | "
                   + " | ".join(f"{v[years == y].mean():.0f}" for y in np.unique(years)))
    return out


def shares() -> list[str]:
    """The rule kept for stage 2, then networks that receive the volatilities and give the shares."""
    import duckdb
    from docs.gap.whole import risk
    days, stock, bill = century()
    names = ["VUSTX", "VWESX", "VWEHX", "GLD"]
    with duckdb.connect("data/world.duckdb", read_only=True) as db:
        f = db.execute("""select date, symbol, ret from price join asset using (id) where kind = 'fund'
                       and symbol in (select unnest(?))""", [names]).df()
    f = f.pivot(index="date", columns="symbol", values="ret").reindex(days.astype("datetime64[ns]"))
    k = days >= np.datetime64("1995-01-04")
    gains = np.column_stack([stock, np.nan_to_num(f[names].to_numpy()), bill])[k]
    days, bill = days[k], bill[k]
    vol = np.column_stack([risk(gains[:, i], i == 0) for i in range(5)]) + 1e-4
    years, text = days.astype("datetime64[Y]").astype(int) + 1970, []
    gold = days >= np.datetime64("2006-01-01")
    for title, use, since in (("3 to 1: stocks, long government bonds", [0, 1], years >= 1997),
                              ("3 to 1: stocks, long government bonds, gold", [0, 1, 4], gold)):
        w = np.array([3] + [1] * (len(use) - 1)) / vol[:, use]
        w = w / w.sum(1, keepdims=True)
        held = run(w[since], gains[since][:, use])[1]
        text += spread(years[since], held, ["stocks", "government bonds", "gold"][:len(use)], title)
        after = held[YEAR:, 0] - held[:-YEAR, 0]
        text.append(f"change of the share of stocks in a year: {100 * np.abs(after).mean():.0f} points; "
                    f"link with the volatility of stocks {np.corrcoef(held[:, 0], np.log(vol[since, 0]))[0, 1]:.2f}, "
                    f"with that of the bonds {np.corrcoef(held[:, 0], np.log(vol[since, 1]))[0, 1]:.2f}")
    seen = np.log(vol[:, :4])
    first = np.array([0.4, 0.2, 0.2, 0.15, 0.05])
    for a in (3, 6):
        w = network(seen[:, :4], gains[:, [0, 1, 2, 3, 5]], years, 2002, a, first)
        ok = years >= 2002
        text += spread(years[ok], w[ok], ["stocks", "government bonds", "company bonds", "risky bonds", "bills"],
                       f"network learned on the past, again every ten years, aversion {a}")
    return text


def by_map() -> list[str]:
    """Funds among stocks, read by the network of stage 1."""
    import torch
    from docs.gap.common import solve
    from src.risknet.data import Market
    from src.risknet.train import load
    from src.world import panel, query
    path = "data/panels/classes.npz"
    if not os.path.exists(path):
        big = query("""select id from (select id, median(dollars) as d, count(*) as n from price join asset using (id)
                    where usable and family = 'america' and kind = 'stock' group by id) where n > 2000
                    order by d desc limit 900""")["id"]
        panel(f"family in {tuple(FUNDS)} or id in ({','.join(map(str, big))})", path)
        with np.load(path) as z:
            t = dict(z)
        fund = np.isin(t["permno"], query(f"select id from asset where family in {tuple(FUNDS)}")["id"])
        sets = []
        for k, u in zip(t["reb"], t["universe"]):
            enough = np.median(np.nan_to_num(t["dollars"][k - 63:k]), 0) >= 1e6
            there = np.isfinite(t["ret"][k - 504:k]).mean(0) >= 0.95
            sets.append(np.append(u[(u >= 0) & ~fund[u]], np.flatnonzero(fund & enough & there)))
        t["universe"] = np.full((len(sets), max(map(len, sets))), -1, np.int32)
        for i, u in enumerate(sets):
            t["universe"][i, :len(u)] = u
        np.savez(path, **t)
    kind = query("select id, family from asset")
    kinds = dict(zip(kind["id"], kind["family"]))
    market = Market(path)
    model = load("results/risknet/pilot/cross2010_risks64linkslong_s0/model.pt")
    names, years, got = ["stocks", *FUNDS.values()], [], {}
    torch.set_num_threads(4)
    for g in market.grid("2008-01-01", "2027-01-01")[::25]:
        s, k = market.members(int(g)), int(market.reb[g])
        what = np.array([list(FUNDS).index(kinds[i]) + 1 if kinds[i] in FUNDS else 0 for i in market.permno[s]])
        keep = np.sort(np.concatenate([np.flatnonzero(what == 0)[:400], np.flatnonzero(what > 0)]))
        s, what = s[keep], what[keep]
        past = np.clip(np.nan_to_num(market.ret[k - 504:k, s]), -0.3, 0.3)
        vol = past[-252:].std(0).astype(np.float64) + 1e-4
        with torch.no_grad():
            C = model(market.batch(np.array([g]), [keep])).C[0].double().numpy()
        plain = np.corrcoef(past.T + 1e-7 * np.random.default_rng(0).normal(size=past.T.shape))
        plain = 0.9 * plain + 0.1 * np.eye(len(s))
        after = np.nan_to_num(market.ret[k:k + 63, s])
        n, zero = len(s), np.zeros(len(s))
        years.append(int(str(market.dates[k])[:4]))
        for link, R in (("network", C), ("plain links", plain)):
            low = solve(R * np.outer(vol, vol) * 252, zero, 0.05, np.full(n, 1 / n), 800)
            x = solve(R, zero, 0.05, np.full(n, 1 / n))
            for plan, w in ((f"least movement, {link}", low),
                            (f"most even mix of risk, {link}", x / vol / (x / vol).sum()),
                            (f"  the same, in shares of risk, {link}", x)):
                move = (after @ w).std() * 252 ** 0.5
                got.setdefault(plan, []).append([*(w[what == j].sum() for j in range(len(names))), move])
        got.setdefault("present", []).append([(what == j).sum() for j in range(len(names))] + [0])
    y, text = np.array(years), []
    count = np.array(got.pop("present"))
    text.append(f"{len(y)} dates; assets at the first and last: "
                + ", ".join(f"{n} {a:.0f} and {b:.0f}" for n, a, b in zip(names, count[0], count[-1])))
    for plan, w in got.items():
        v = np.array(w)
        text += spread(y, v[:, :-1], names, f"{plan} (volatility after {100 * v[:, -1].mean():.1f} %)")
    return text


if __name__ == "__main__":
    lines = shares() if sys.argv[-1] == "shares" else by_map()
    print("\n".join(lines))
    with open(f"docs/gap/classes_{sys.argv[-1]}.txt", "w", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")
