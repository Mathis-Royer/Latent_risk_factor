"""Are the corrections of the data right, and which stocks does the portfolio criterion choose? No return is judged.

    python docs/pipeline/checks.py        # 1 min; writes docs/pipeline/checks.txt
"""

import csv
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

sys.path.insert(0, os.getcwd())

from src.risknet.reference import reconcile  # noqa: E402

HERE, W, OUT = "docs/pipeline", 1260, []
RAW = "data/tiingo_v2/tiingo_raw"


def say(*x: object) -> None:
    """Keep a line for checks.txt."""
    OUT.append(" ".join(map(str, x)))
    print(OUT[-1], flush=True)


def catalogue() -> None:
    """Does the vendor list the companies that stopped trading long ago?"""
    t = pd.read_csv("data/tiingo_v2/tiingo_meta/supported_tickers.csv", keep_default_na=False)
    say("catalogue columns", list(t.columns), "lines", len(t))
    t = t[(t["assetType"] == "Stock") & t["exchange"].isin(
        ["NYSE", "NASDAQ", "AMEX", "NYSE ARCA", "NYSE MKT", "BATS"]) & (t["endDate"] != "")]
    end, start = t["endDate"].str[:4].astype(int), t["startDate"].str[:4].astype(int)
    say("shares of the large exchanges:", len(t), "first quoted before 1995:", int((start < 1995).sum()),
        "of them gone before 1995:", int((end < 1995).sum()), "1995-2007:", int(((end > 1994) & (end < 2008)).sum()),
        "2008-2013:", int(((end > 2007) & (end < 2014)).sum()), "2014-2025:", int(((end > 2013) & (end < 2026)).sum()))


def rules(z: dict, fixes: list[dict]) -> np.ndarray:
    """What the monthly reference and the volume say of each automatic correction."""
    days, tick = z["dates"], {x: i for i, x in enumerate(z["ticker"])}
    month = np.searchsorted(z["months"], days.astype("datetime64[M]"))
    d = np.searchsorted(days, np.array([x["date"] for x in fixes], "datetime64[D]"))
    j = np.array([tick[x["symbole"]] for x in fixes])
    state = z["checked"][month[d], j]
    for why in sorted({x["raison"] for x in fixes}):
        s = np.array([x["raison"] == why for x in fixes])
        say(f"{why}: {s.sum()}, verdict of the month (0 no reference, 1 agrees, 2 repaired, 3 doubtful)",
            dict(sorted(Counter(state[s].tolist()).items())))
    return np.stack([d, j], 1)


def real_moves(z: dict) -> None:
    """Volume of the extreme moves that the reference confirms and that do not come back the next day."""
    r = z["ret"]
    month = np.searchsorted(z["months"], z["dates"].astype("datetime64[M]"))
    d, j = np.nonzero((np.abs(np.log1p(np.nan_to_num(r))) > np.log(1.5)) & (z["checked"][month] == 1))
    keep = (d > 63) & (d < len(r) - 1)
    d, j = d[keep], j[keep]
    back = np.abs((1 + r[d, j]) * (1 + np.nan_to_num(r[d + 1, j])) - 1) < 0.1
    d, j = d[~back], j[~back]
    usual = np.array([np.nanmedian(z["dollars"][a - 63:a, b] / z["price"][a - 63:a, b]) for a, b in zip(d, j)])
    x = z["dollars"][d, j] / z["price"][d, j] / np.maximum(usual, 1)
    up = r[d, j] > 1
    say(f"extreme moves confirmed by the reference: {len(x)}; volume under its usual level "
        f"{100 * (x < 1).mean():.1f} %, under twice {100 * (x < 2).mean():.1f} %, median "
        f"{np.median(x):.1f} times; prices doubled: {up.sum()}, "
        f"volume under its usual level {100 * (x[up] < 1).mean():.1f} %")


def policy(z: dict, fixes: list[dict], seen: np.ndarray) -> None:
    """Events by nature: a split nearby, a return trip with or without volume, a jump without volume."""
    tick, count, stocks, last = {x: i for i, x in enumerate(z["ticker"])}, Counter(), {}, {}
    raw: dict = {}
    for x in fixes:
        if x["raison"][:3] not in ("div", "fau", "sau"):
            continue
        name = x["symbole"]
        if name not in raw:
            raw = {name: pd.read_parquet(f"{RAW}/{name}.parquet").drop_duplicates("date")}
            raw["day"] = pd.to_datetime(raw[name]["date"]).dt.tz_localize(None).to_numpy().astype("datetime64[D]")
        t, k = raw[name], int(np.searchsorted(raw["day"], np.datetime64(x["date"])))
        if x["raison"].startswith("fau") and float(x["rendement_garde"]) != 0:
            continue  # second day of a return trip: same event
        cut = (t["splitFactor"].iloc[max(0, k - 1):k + 2] != 1).any()
        v = t["adjVolume"].to_numpy(float)
        level = v[k:k + 2].max() / max(np.median(v[max(0, k - 63):k]) if k else 1, 1)
        kind = ("split" if cut or x["raison"].startswith("div") else
                "jump without volume" if x["raison"].startswith("sau") else
                "return trip, usual volume" if level < 2 else "return trip, strong volume")
        i, j = int(np.searchsorted(z["dates"], np.datetime64(x["date"]))), tick[name]
        if last.get((name, kind), -9) >= i - 1:
            last[name, kind] = i
            continue  # same event, next day
        last[name, kind] = i
        count[kind] += 1
        stocks.setdefault(kind, set()).add(name)
        if seen[i, j]:
            count[kind + ", model"] += 1
            stocks.setdefault(kind + ", model", set()).add(name)
    say("events by nature:", {k: (v, len(stocks[k])) for k, v in sorted(count.items())}, "(events, stocks)")
    gap = np.array([abs(float(x["rendement_vendeur"]) - float(x["rendement_garde"])) for x in fixes])
    by = np.array([x["raison"].startswith("réparé") for x in fixes])
    hit = seen[np.searchsorted(z["dates"], np.array([x["date"] for x in fixes], "datetime64[D]")),
               np.array([tick[x["symbole"]] for x in fixes])]
    big = gap >= 0.1
    say(f"monthly gaps: 10 points or more {(by & big).sum()}, model {(by & big & hit).sum()}; less "
        f"{(by & ~big).sum()}, model {(by & ~big & hit).sum()}")


def inside(z: dict, fixes: list[dict], at: np.ndarray, first: str) -> np.ndarray:
    """How many corrections and doubtful months reach the 500 stocks of the model?"""
    seen = np.zeros((len(z["dates"]), len(z["ticker"])), bool)
    month = np.searchsorted(z["months"], z["dates"].astype("datetime64[M]"))
    for g in range(0, len(z["reb"]), 13):
        k = int(z["reb"][g])
        if k > W and z["dates"][k] >= np.datetime64(first):
            u = z["universe"][g][z["universe"][g] >= 0]
            seen[k - W:k, u[np.isfinite(z["ret"][k - W:k, u]).all(0)][:500]] = True
    hit = seen[at[:, 0], at[:, 1]]
    size = np.array([abs(float(x["rendement_vendeur"]) - float(x["rendement_garde"])) for x in fixes])
    say(f"decisions from {first}: days and stocks read by the model {seen.sum()}; corrected {hit.sum()} = "
        f"{100 * hit.sum() / seen.sum():.3f} %; median change {100 * np.median(size[hit]):.2f} points, "
        f"beyond 5 points {(size[hit] > 0.05).sum()}")
    say("  by reason", dict(Counter(x["raison"] for x, h in zip(fixes, hit) if h)))
    state = z["checked"][month]
    say("  share of the days in months (none, agrees, repaired, doubtful), %:",
        [round(100 * float((state[seen] == v).mean()), 2) for v in range(4)])
    for name, s in (("all", slice(None)), ("1996", z["months"].astype("datetime64[Y]") == np.datetime64("1996"))):
        say(f"  doubtful months, {name}: {(z['checked'][s] == 3).sum()}")
    return seen


def blame(z: dict) -> None:
    """Errors of known size put on known days of right months: does the repair find the day?"""
    g = np.random.default_rng(0)
    month = np.searchsorted(z["months"], z["dates"].astype("datetime64[M]"))
    good = np.argwhere(z["checked"] == 1)
    move = np.log1p(z["ret"].astype(float))
    for size in (0.01, 0.03, 0.05, 0.07, 0.1, 0.2, 0.3):
        found = refused = n = 0
        better = []
        for m, j in good[g.choice(len(good), 4000, replace=False)]:
            rows = np.flatnonzero(month == m)
            x = move[rows, j]
            if not np.isfinite(x).all():
                continue
            at, err = int(g.integers(len(x))), size * g.choice([-1, 1])
            bad = x.copy()
            bad[at] += err
            truth, fixed = np.full((13, 1), np.nan), np.tile(bad[:, None], (1, 1))
            truth[0, 0] = x.sum()
            state = reconcile(fixed, fixed.copy(), np.zeros(len(x), int), truth[:1])
            # A single month alone is always "wrong most of the time": the rule on neighbours is left out here.
            if state[0, 0] == 3:
                gap = -err
                left = np.abs(bad + gap)
                d = int(left.argmin())
                if left[d] > 0.35 or (abs(gap) > 0.1 and left[d] > abs(bad[d])):
                    refused, n = refused + 1, n + 1
                    continue
                fixed[d, 0] += gap
            n, found = n + 1, found + (abs(fixed[at, 0] - x[at]) < 1e-9)
            better.append(np.abs(fixed[:, 0] - x).max())
        say(f"error of {size:.2f} (log) put on one day, {n} months: day found {100 * found / n:.0f} %, "
            f"left as doubtful {100 * refused / n:.0f} %, largest daily error left, 95th centile "
            f"{100 * np.quantile(better, 0.95):.1f} points")


def solve(c: np.ndarray, b: np.ndarray, vol: np.ndarray, ratio: bool, alpha: float) -> np.ndarray:
    """Weights: log variance (or less twice the log of the mean volatility) less alpha times the entropy of shares."""
    cov, load = (torch.tensor(x, dtype=torch.float64) for x in (c * np.outer(vol, vol), b * vol[:, None]))
    s, x = torch.tensor(vol), torch.zeros(len(vol), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([x], 0.1)

    def weights() -> torch.Tensor:
        w = torch.softmax(x, 0)
        for _ in range(20):  # at most 5 % each
            over = w > 0.05
            if not bool(over.any()):
                break
            rest = torch.where(over, torch.zeros_like(w), w)
            w = torch.where(over, torch.full_like(w, 0.05), rest * (1 - 0.05 * over.sum()) / rest.sum())
        return w
    for _ in range(500):
        w = weights()
        q = (load.T @ w) ** 2
        q = q / q.sum()
        loss = torch.log(w @ cov @ w) + alpha * (q * torch.log(q + 1e-12)).sum()
        loss = loss - 2 * torch.log(w @ s) if ratio else loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    return weights().detach().numpy()


def held(z: dict) -> None:
    """Rank of volatility of what each criterion holds; map: PCA of 64 risks, 500 stocks, five dates."""
    found: dict = {}
    for year in (2002, 2006, 2010, 2016, 2022):
        g = int(np.searchsorted(z["dates"][z["reb"]], np.datetime64(f"{year}-01-01")))
        k, u = int(z["reb"][g]), z["universe"][g][z["universe"][g] >= 0]
        u = u[np.isfinite(z["ret"][k - W:k, u]).all(0)][:500]
        r = np.log1p(z["ret"][k - W:k, u].astype(float))
        vol = r.std(0)
        p = PCA(64, svd_solver="full").fit((r - r.mean(0)) / vol)
        noise = p.noise_variance_
        b = p.components_.T * np.sqrt(np.maximum(p.explained_variance_ - noise, 0))
        c = b @ b.T
        c += np.diag(np.maximum(1 - np.diag(c), 0.02))
        rank = vol.argsort().argsort() / (len(vol) - 1)
        sig = (b ** 2).sum(0) >= 1
        for name, ratio, alpha in (("variance", False, 0), ("variance, balance", False, 1), ("ratio", True, 0),
                                   ("ratio, balance", True, 1)):
            w = solve(c, b[:, sig], vol, ratio, alpha)
            q = (b[:, sig].T @ (w * vol)) ** 2
            q /= q.sum()
            found.setdefault(name, []).append((
                100 * w @ rank, 100 * w[rank < 0.2].sum(), 1 / (w ** 2).sum(),
                np.exp(-(q * np.log(q + 1e-12)).sum()),
                100 * q[0], 100 * np.sqrt(252 * (w * vol) @ c @ (w * vol)),
                w @ vol / np.sqrt((w * vol) @ c @ (w * vol))))
    say("criterion | mean rank of volatility of what is held (50 = neutral) | % in the calmest fifth | stocks that "
        "count | risks that count | % market | volatility a year, expected | diversification ratio")
    for name, x in found.items():
        say(f"{name} |", " | ".join(f"{v:.1f}" for v in np.mean(x, 0)))


def main() -> None:
    """All checks."""
    with np.load("data/panels/market.npz") as f:
        z = {k: f[k] for k in ("dates", "reb", "universe", "ticker", "months", "checked", "ret", "price", "dollars")}
    with open("data/fixes.csv", encoding="utf-8") as f:
        fixes = list(csv.DictReader(f))
    catalogue()
    at = rules(z, fixes)
    real_moves(z)
    inside(z, fixes, at, "2000-01-01")
    policy(z, fixes, inside(z, fixes, at, "2002-01-01"))
    blame(z)
    held(z)
    with open(f"{HERE}/checks.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    main()
