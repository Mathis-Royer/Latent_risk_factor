"""Every figure and count of docs/pipeline/pipeline.tex that describes the data, computed again from the raw files.

    python docs/pipeline/facts.py        # 2 min; writes docs/pipeline/facts.txt, fig/*.pdf and data/fixes.csv

It repeats scripts/build_market.py step by step to say WHICH rule changed each return: the market file keeps the value
of the vendor and the value kept (key `fixes`), not the reason. Nothing of the market file is changed.
"""

import csv
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib
import numpy as np
import pyarrow.parquet as pq

matplotlib.use("Agg")
sys.path.insert(0, os.getcwd())

import matplotlib.pyplot as plt  # noqa: E402

from scripts import build_market as bm  # noqa: E402
from scripts.build_panel import TEST_SYMBOL  # noqa: E402
from src.risknet.backtest import official, trading_cost  # noqa: E402
from src.risknet.data import _expected_variance  # noqa: E402

HERE, OUT = "docs/pipeline", []
WHY = ("faute de frappe annulée le lendemain", "division ou distribution mal comptée", "saut sans volume",
       "réparé par la base mensuelle", "règle automatique corrigée par la base mensuelle", "à la main")
KINDS = {"preferred share, equity unit or right": "Actions préférentielles, units, droits",
         "debt or perpetual capital note": "Dettes cotées, notes perpétuelles", "closed-end fund": "Closed-end funds",
         "exchange-traded fund or note": "ETF et ETN, y compris inverses"}
BLUE, RED, GREY = "#1f4e79", "#b03a2e", "#8c8c8c"
BILLS = "data/external/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"


def say(*x: object) -> None:
    """Keep a line for facts.txt."""
    OUT.append(" ".join(map(str, x)))
    print(OUT[-1], flush=True)


def read(path: str) -> tuple[str, dict, dict]:
    """One raw file as the builder reads it, and the rule that touched each day (1, 2, 3 as in WHY, 0 = none)."""
    _, d = bm.read_file(path)
    t = pq.read_table(path, columns=["date", "adjClose", "close", "adjVolume", "splitFactor", "divCash"])
    day = np.array(t["date"].to_pylist(), dtype="datetime64[D]")
    recent = day >= bm.FIRST_DAY
    split, cash = (t[x].to_numpy().astype(float)[recent] for x in ("splitFactor", "divCash"))
    info = {"rows": int(recent.sum()), "splits": int((split != 1).sum()), "dividends": int((cash > 0).sum())}
    if not d:
        return path, {}, info
    raw = {c: t[c].to_numpy().astype(float)[np.unique(day, return_index=True)[1]] for c in (
        "adjClose", "close", "splitFactor")}
    whole = np.unique(day)
    at = np.searchsorted(whole, d["day"])
    c, quote, cut = raw["adjClose"][at], raw["close"][at], raw["splitFactor"][at]
    growth = np.append(1.0, quote[1:] / quote[:-1])
    by_split = bm.misread(c, growth * np.where(cut > 0, cut, 1.0), np.ones(len(c)))  # equal volumes: first sign only
    changed = np.abs(np.nan_to_num(d["ret"] - d["vendor"])) > 1e-4
    zero = changed & (d["ret"] == 0)
    back = changed & (np.nan_to_num(d["ret"]) != 0)  # the day after a typing error holds the sum of the two moves
    back[:-1] |= changed[:-1] & back[1:]
    d["rule"] = np.where(back, 1, np.where(zero & by_split, 2, np.where(zero, 3, 0))).astype(np.int8)
    d["naked"] = np.append(np.nan, quote[1:] / quote[:-1] - 1)  # quoted price, splits and dividends left in
    return path, d, info


def attrition(ret: np.ndarray, dollars: np.ndarray, k: int) -> list[int]:
    """Stocks left after each condition of build_market.choose, one after the other."""
    past = ret[k - 504:k]
    seen = np.isfinite(past).sum(0)
    size = np.median(np.nan_to_num(dollars[k - 63:k]), 0)
    alive = np.isfinite(ret[k - 5:k]).all(0) & (dollars[k - 5:k] > 0).any(0)
    a = seen >= 0.95 * 504
    b = a & alive
    c = b & (size >= 1e6)
    z = np.clip(np.nan_to_num(past[:, c]), -0.3, 0.3)
    vol, move = z[-252:].std(0), np.abs(z[-252:])
    calm = vol < 0.3 * np.median(vol)
    pinned = ~calm & (np.median(move[-15:], 0) < 0.2 * np.median(move, 0))
    full = c & (seen == 504)
    return [int(np.isfinite(ret[k - 1]).sum()), int(a.sum()), int(b.sum()), int(c.sum()), int(calm.sum()),
            int(pinned.sum()), len(bm.choose(ret, dollars, k, 1e6)), int(c.sum() - full.sum()),
            int((b & (size >= 1e5)).sum()), int((b & (size >= 5e6)).sum()), int((b & (size >= 1e7)).sum())]


def main() -> None:
    """Rebuild, count, draw."""
    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False})
    with open(bm.META) as f:
        ident = json.load(f)
    out = {x.split(" | ")[0] for x in open(bm.NOT_COMPANIES) if not x.startswith("#")}
    every = sorted(glob.glob(os.path.join(bm.RAW, "*.parquet")))
    paths = [x for x in every if os.path.basename(x)[:-8] not in out
             and not TEST_SYMBOL.match(os.path.basename(x)[:-8].upper())]
    with ProcessPoolExecutor(5) as pool:
        got = list(pool.map(read, paths, chunksize=50))
    data = {p: d for p, d, _ in got if d}
    say(f"raw files {len(every)}, left out {len(out)}, test symbols {len(every) - len(paths) - len(out)}, shorter than "
        f"504 days {len(paths) - len(data)}, kept {len(data)}")
    say(f"raw daily rows since 1995 {sum(i['rows'] for *_, i in got)}, splits {sum(i['splits'] for *_, i in got)}, "
        f"dividends {sum(i['dividends'] for *_, i in got)}")
    jumps = [np.nanmax(np.abs(d["naked"] - d["vendor"])) for d in data.values()]
    far = sum(int((np.abs(np.nan_to_num(d["naked"] - d["vendor"])) > 0.2).sum()) for d in data.values())
    say(f"days when the return of the quoted close differs by more than 20 points from the adjusted one: {far}, in "
        f"{sum(j > 0.2 for j in jumps)} files")
    z = np.load("data/panels/market.npz", allow_pickle=True)
    days, tick = z["dates"], z["ticker"]
    column = {t: j for j, t in enumerate(tick)}
    names = [x for x in sorted(data, key=lambda x: int(ident[os.path.basename(x)[:-8]]))]
    wide = {c: np.full((len(days), len(names)), np.nan, np.float32) for c in ("ret", "vendor", "dollars")}
    rule = np.zeros(wide["ret"].shape, np.int8)
    for j, x in enumerate(names):
        d = data.pop(x)
        row = np.searchsorted(days, d["day"])
        ok = (row < len(days)) & (days[np.minimum(row, len(days) - 1)] == d["day"])
        for c in wide:
            wide[c][row[ok], j] = d[c][ok]
        rule[row[ok], j] = d["rule"][ok]
    ours = np.array([column.get(os.path.basename(x)[:-8], -1) for x in names])
    used = np.flatnonzero(ours >= 0)

    # 1. Why each return was changed.
    fixes, hand = z["fixes"], {(x.split(" | ")[0], x.split(" | ")[1]) for x in open(bm.CORRECTIONS)
                               if not x.startswith("#")}
    place = np.full(len(tick), -1)
    place[ours[used]] = used
    d, j = fixes[:, 0].astype(int), fixes[:, 1].astype(int)
    first = rule[d, place[j]]
    before = wide["ret"][d, place[j]]
    moved = np.abs(before - fixes[:, 3]) > 1e-4
    why = np.where(~moved, first - 1, np.where(first > 0, 4, 3))
    why = np.array([5 if (str(tick[b]), str(days[a])) in hand else w for a, b, w in zip(d, j, why)])
    total = int(np.isfinite(z["ret"]).sum())
    say(f"returns {total}, changed {len(fixes)} = {100 * len(fixes) / total:.3f} %, in {len(np.unique(j))} stocks of "
        f"{len(tick)}")
    size = np.abs(fixes[:, 2] - fixes[:, 3])
    for w, text in enumerate(WHY):
        s = why == w
        say(f"{text} | {s.sum()} | {100 * s.mean():.1f} % | {len(np.unique(j[s]))} stocks | median change "
            f"{100 * np.median(size[s]) if s.any() else 0:.2f} points | beyond 50 points {(size[s] > .5).sum()}")
    say(f"unexplained {(why < 0).sum()}")
    undone = (rule[:, used] > 0) & (np.abs(z["ret"][:, ours[used]] - wide["vendor"][:, used]) <= 1e-4)
    say(f"changes of the automatic rules undone by the monthly file: {undone.sum()}")
    with open("data/fixes.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["symbole", "date", "rendement_vendeur", "rendement_garde", "raison"])
        w.writerows([tick[b], days[a], f"{x:.6f}", f"{y:.6f}", WHY[r]]
                    for a, b, x, y, r in sorted(zip(d, j, fixes[:, 2], fixes[:, 3], why)))
    state = z["checked"]
    say("months and stocks of the whole grid, quoted or not:",
        {t: int((state == s).sum()) for s, t in enumerate(("unknown", "agree", "repaired", "doubt"))})
    year = days.astype("datetime64[Y]").astype(int) + 1970
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    low, ys = np.zeros(32), np.arange(1995, 2027)
    for w, colour in ((3, BLUE), (2, RED), (0, "#6b8e5a"), (1, "#c77f2e"), (4, "#7ba3c9"), (5, "#000000")):
        n = np.array([(year[d[why == w]] == y).sum() for y in ys])
        ax.bar(ys, n, bottom=low, color=colour, label=WHY[w], width=0.8)
        low += n
    ax.set_ylabel("returns modifiés")
    ax.legend(fontsize=6.5, frameon=False)
    fig.savefig(f"{HERE}/fig/fixes.pdf", bbox_inches="tight")

    # 2. Who may be held.
    say("date | quoted | 95 % of 504 days | + last 5 days | + 1 M$ | of them too calm | pinned | kept | with one hole "
        "or more | at 0.1 M$ | 5 M$ | 10 M$")
    reb, universe = z["reb"], z["universe"]
    for y in range(1998, 2027, 4):
        k = int(reb[np.searchsorted(days[reb], np.datetime64(f"{y}-01-01"))])
        say(days[k], attrition(wide["ret"], wide["dollars"], k))
    count = (universe >= 0).sum(1)
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    ax.plot(days[reb], count, color=BLUE, lw=1.4, label="États-Unis, titres admissibles")
    with np.load("data/panels/china.npz") as c:
        ax.plot(c["dates"][c["reb"]], (c["universe"] >= 0).sum(1), color=RED, lw=1.2, label="Chine (panel actuel)")
    ax.axhline(500, color=GREY, lw=0.8, ls="--", label="univers V0 : 500")
    ax.set_ylabel("nombre de titres")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(f"{HERE}/fig/universe.pdf", bbox_inches="tight")
    start = {y: np.searchsorted(days[reb], np.datetime64(f"{y}-01-01")) for y in range(1997, 2027)}
    say("eligible, first list of each year:", {y: int(count[g]) for y, g in start.items()})
    say("year | dollars a day of the 500th stock, M$ | of the 500: full history over 504, over 1260 days | at "
        "least 99 % of 1260 days")
    ret, dollars = z["ret"], z["dollars"]
    for y in range(2000, 2027, 2):
        g = np.searchsorted(days[reb], np.datetime64(f"{y}-01-01"))
        k, u = int(reb[g]), universe[g][:500]
        seen = np.isfinite(ret[max(0, k - 1260):k, u])
        say(y, f"{np.median(np.nan_to_num(dollars[k - 63:k, u[-1]])) / 1e6:.1f}", int(seen[-504:].all(0).sum()),
            int(seen.all(0).sum()), int((seen.mean(0) >= 0.99).sum()))

    # 3. The dead.
    t = z["coverage"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.6))
    for ax, n, p, title in ((a, 3, 4, "sorties de cote dans l'année"), (b, 5, 6, "dont défaillances")):
        have = t[:, n] * t[:, p] / 100
        ax.bar(t[:, 0], have, color=BLUE, label="présentes")
        ax.bar(t[:, 0], t[:, n] - have, bottom=have, color="#d9a5a0", label="absentes")
        ax.set_title(title, fontsize=9)
    a.legend(frameon=False, fontsize=8)
    a.set_ylabel("entreprises")
    fig.tight_layout()
    fig.savefig(f"{HERE}/fig/dead.pdf", bbox_inches="tight")
    for lo, hi in ((1996, 2007), (2008, 2013), (2014, 2024)):
        s = (t[:, 0] >= lo) & (t[:, 0] <= hi)
        g, f_ = ((t[s, n], np.nan_to_num(t[s, n] * t[s, p] / 100)) for n, p in ((3, 4), (5, 6)))
        say(f"{lo}-{hi}: gone {g[0].sum():.0f}, here {g[1].sum():.0f}; failed {f_[0].sum():.0f}, "
            f"here {f_[1].sum():.0f}")
    say("coverage", *[" ".join(f"{x:.0f}" for x in r) + ";" for r in t])

    # 4. Scaling, clipping, market.
    r = np.clip(np.nan_to_num(ret), -0.6, 0.6)
    e = r / np.sqrt(_expected_variance(r, np.isfinite(ret)))
    mean, top, hit, square, lost, over = np.full(len(days), np.nan), np.full(len(days), np.nan), 0, 0.0, 0.0, 0
    n = 0
    for g, k in enumerate(reb[:-1]):
        u = universe[g][universe[g] >= 0]
        x, raw = e[k:reb[g + 1], u], np.nan_to_num(ret[k:reb[g + 1], u])
        mean[k:reb[g + 1]], top[k:reb[g + 1]] = raw.mean(1), raw[:, :500].mean(1)
        n, hit, over = n + x.size, hit + (np.abs(x) > 5).sum(), over + (np.abs(raw) > 0.6).sum()
        square, lost = square + (x ** 2).sum(), lost + (x[np.abs(x) > 5] ** 2 - 25).sum()
    say(f"beyond 5 after scaling: {100 * hit / n:.3f} % of the values, {100 * lost / square:.1f} % of the sum of "
        f"squares; raw moves beyond 60 %: {100 * over / n:.4f} %")
    market = official(BILLS, days)[0]
    s = np.isfinite(market) & np.isfinite(mean) & (days >= np.datetime64("1998-01-01"))
    say(f"daily correlation with the market weighted by value (K. French), {days[s][0]} to {days[s][-1]}: equal "
        f"weights, all {np.corrcoef(mean[s], market[s])[0, 1]:.3f}, 500 most traded "
        f"{np.corrcoef(top[s], market[s])[0, 1]:.3f}")

    # 5. How many common movements exceed noise: window of 1,260 days, 500 most traded with a full history.
    say("date | stocks | eigenvalues beyond the Marchenko-Pastur edge, 504 days, 1260 days | variance held by 1, 10, "
        "30, 64 components (1260 days)")
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    for y, colour in zip((2005, 2010, 2015, 2020, 2026), plt.get_cmap("viridis")(np.linspace(0, 0.85, 5))):
        g = np.searchsorted(days[reb], np.datetime64(f"{y}-01-01"))
        k, u = int(reb[g]), universe[g][universe[g] >= 0]
        u = u[np.isfinite(ret[k - 1260:k, u]).all(0)][:500]
        found = []
        for w in (504, 1260):
            x = ret[k - w:k, u]
            lam = np.linalg.eigvalsh(np.corrcoef(((x - x.mean(0)) / x.std(0)).T))[::-1]
            found.append(int((lam > (1 + (len(u) / w) ** 0.5) ** 2).sum()))
        part = np.cumsum(lam) / lam.sum()
        say(y, len(u), *found, *(f"{100 * part[i - 1]:.0f}" for i in (1, 10, 30, 64)))
        ax.plot(np.arange(1, 129), lam[:128], color=colour, lw=1.2, label=str(y))
    ax.axhline((1 + (500 / 1260) ** 0.5) ** 2, color=RED, lw=0.8, ls="--", label="borne de Marchenko-Pastur")
    ax.axvline(64, color=GREY, lw=0.8, ls=":", label="K = 64")
    ax.set(xscale="log", yscale="log", xlabel="rang", ylabel="valeur propre")
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(f"{HERE}/fig/spectrum.pdf", bbox_inches="tight")

    # The instruments left out, for the annex.
    kinds: dict[str, list[str]] = {}
    for line in (x.strip().split(" | ") for x in open(bm.NOT_COMPANIES) if not x.startswith("#")):
        kinds.setdefault(line[1].strip(), []).append(line[0])
    with open(f"{HERE}/exclusions.tex", "w", encoding="utf-8") as f:
        for kind, some in sorted(kinds.items(), key=lambda x: -len(x[1])):
            f.write(f"{KINDS[kind]} & {len(some)} & {', '.join(sorted(some))} \\\\ \\midrule\n")

    # 6. Cost of a trade.
    x = np.geomspace(1e6, 1e10, 200)
    fig, ax = plt.subplots(figsize=(6.3, 2.3))
    for price, colour in ((100.0, BLUE), (5.0, RED), (1.0, GREY)):
        ax.plot(x, 1e4 * trading_cost(x, np.full(200, price)), color=colour, label=f"cours de {price:g} $")
    ax.set(xscale="log", yscale="log", xlabel="volume médian, dollars par jour", ylabel="coût, points de base")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(f"{HERE}/fig/costs.pdf", bbox_inches="tight")
    with open(f"{HERE}/facts.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
