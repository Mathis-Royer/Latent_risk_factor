"""Which form of the volume can be compared between assets of any kind? Describes the data, no model, no return judged.

    python docs/pipeline/volume.py        # 1 min; writes docs/pipeline/volume.txt and fig/volume.pdf

Four forms of the dollars V traded each day: V over its past mean, log V scaled on the whole window, and log V less its
past mean, over its past deviation, with a past of 63 or 252 days (the day itself left out).
"""

import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
sys.path.insert(0, os.getcwd())

import matplotlib.pyplot as plt  # noqa: E402

from src.world import query  # noqa: E402

HERE, W, OUT = "docs/pipeline", 1260, []
FORMS = ("V / moyenne 63 j", "z-score, fenêtre", "z-score glissant 63 j", "z-score glissant 252 j")


def say(*x: object) -> None:
    """Keep a line for volume.txt."""
    OUT.append(" ".join(map(str, x)))
    print(OUT[-1], flush=True)


def rolling(x: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and deviation of the n days before each day."""
    out = []
    for y in (x, x ** 2):
        c = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(y, 0)])
        m = np.full(x.shape, np.nan)
        m[n:] = (c[n:-1] - c[:-n - 1]) / n
        out.append(m)
    return out[0], np.sqrt(np.maximum(out[1] - out[0] ** 2, 1e-12))


def forms(dollars: np.ndarray) -> list[np.ndarray]:
    """The four forms over the last W days of a table with W + 252 rows."""
    centre = np.log(dollars / np.median(dollars, 0))
    keep = [dollars / rolling(dollars / dollars.mean(0), 63)[0] / dollars.mean(0)]
    keep.append((centre - centre[-W:].mean(0)) / centre[-W:].std(0))
    for n in (63, 252):
        m, s = rolling(centre, n)
        keep.append((centre - m) / s)
    return [x[-W:] for x in keep]


def describe(name: str, ret: np.ndarray, dollars: np.ndarray) -> None:
    """One line per form: is it alike from one asset to the next, bell-shaped, without trend, linked to agitation?"""
    size = np.log10(np.median(dollars[-W:], 0))
    r = ret[-W:]
    move = np.abs(r - r.mean(0)) / r.std(0)
    say(f"{name}: {ret.shape[1]} assets, dollars a day from 10^{size.min():.1f} to 10^{size.max():.1f}")
    for label, v in zip(FORMS, forms(dollars)):
        z = (v - v.mean(0)) / v.std(0)
        lag = [np.median((z[n:] * z[:-n]).mean(0)) for n in (1, 63)]
        link = np.median((z * (move - move.mean(0)) / move.std(0)).mean(0))
        signed = np.median((z * (r - r.mean(0)) / r.std(0)).mean(0))
        say(f"  {label} | mean {np.median(v.mean(0)):.2f} | deviation {np.median(v.std(0)):.2f}, 5-95 % of assets "
            f"{np.quantile(v.std(0), 0.05):.2f}-{np.quantile(v.std(0), 0.95):.2f} | skewness "
            f"{np.median((z ** 3).mean(0)):.2f} | kurtosis {np.median((z ** 4).mean(0)):.1f} | link with itself 1 day "
            f"{lag[0]:.2f}, 63 days {lag[1]:.2f} | with |return| {link:.2f}, with return {signed:.2f}")


def structure(year: int, ret: np.ndarray, dollars: np.ndarray) -> None:
    """Do returns and volumes share factors? Principal components of the 2N columns, returns and volumes together."""
    r, v = ret[-W:], forms(dollars)[2]
    x, y = ((a - a.mean(0)) / a.std(0) for a in (r, v))
    n = x.shape[1]
    lam, vec = np.linalg.eigh(np.hstack([x, y]).T @ np.hstack([x, y]) / W)
    lam, share = lam[::-1][:64], (vec[:n] ** 2).sum(0)[::-1][:64]
    alone = [np.linalg.eigvalsh(a.T @ a / W)[::-1][:64] / n for a in (x, y)]
    say(f"{year}: first component {100 * alone[0][0]:.0f} % of returns, {100 * alone[1][0]:.0f} % of volumes; 64 "
        f"components {100 * alone[0].sum():.0f} and {100 * alone[1].sum():.0f} %; of the 64 joint components, "
        f"{(share > 0.9).sum()} are over 90 % returns, {(share < 0.1).sum()} over 90 % volumes, "
        f"{((share >= 0.1) & (share <= 0.9)).sum()} mixed; returns hold {100 * (lam * share).sum() / n:.0f} % told")


def main() -> None:
    """Shares of America and China, funds and coins, then the structure shared with returns."""
    z = np.load("data/panels/market.npz")
    days, reb, universe, ret, dollars = (z[k] for k in ("dates", "reb", "universe", "ret", "dollars"))
    zero = 0
    for year in (2005, 2010, 2015, 2020, 2026):
        g = np.searchsorted(days[reb], np.datetime64(f"{year}-01-01"))
        k, u = int(reb[g]), universe[g][universe[g] >= 0]
        a = slice(k - W - 252, k)
        u = u[(np.isfinite(ret[a, u])).all(0)][:500]
        d = dollars[a, u].astype(float)
        zero += int((~(d > 0)).sum())
        ok = (d > 0).all(0)
        if year in (2010, 2026):
            describe(f"America, {year}", ret[a, u][:, ok].astype(float), d[:, ok])
        structure(year, ret[a, u][:, ok].astype(float), d[:, ok])
    say(f"days without volume among the five lists of 500: {zero}")
    for family in query("select distinct family from asset")["family"]:
        if family in ("us", "america", "stock"):
            continue
        t = query(f"""select date, id, ret, dollars from price where id in (select id from asset where
            family = '{family}')""")
        d_, n_ = np.unique(t["date"].astype("datetime64[D]"), return_inverse=True)
        i_, c_ = np.unique(t["id"], return_inverse=True)
        wide = [np.full((len(d_), len(i_)), np.nan) for _ in range(2)]
        for w, name in zip(wide, ("ret", "dollars")):
            w[n_, c_] = np.ma.filled(t[name].astype(float), np.nan)
        usual = np.isfinite(wide[0]).sum(1)
        rows = np.flatnonzero(usual > 0.3 * usual[-300:].max())[-W - 252:]
        r, d = (w[rows] for w in wide)
        ok = np.isfinite(r).all(0) & (d > 0).all(0)
        if len(rows) == W + 252 and ok.sum() >= 5:
            describe(f"{family}, to {d_[rows[-1]]}", r[:, ok], d[:, ok])
        else:
            say(f"{family}: {ok.sum()} assets with a full past, not measured")
    k = int(reb[-1])
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5))
    for name, colour in (("AAPL", "#1f4e79"), ("KO", "#b03a2e")):
        j = int(np.flatnonzero(z["ticker"] == name)[0])
        d = dollars[k - W - 252:k, [j]].astype(float)
        axes[0].semilogy(days[k - W:k], d[-W:, 0] / 1e6, lw=0.5, color=colour, label=name)
        axes[1].plot(days[k - W:k], forms(d)[2][:, 0], lw=0.4, color=colour, alpha=0.8)
    axes[0].set_title("dollars échangés, M$ par jour", fontsize=9)
    axes[1].set_title("volume normalisé $v_{i,t}$", fontsize=9)
    axes[0].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.xaxis.set_major_locator(matplotlib.dates.YearLocator())
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    fig.tight_layout()
    fig.savefig(f"{HERE}/fig/volume.pdf", bbox_inches="tight")
    with open(f"{HERE}/volume.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(OUT) + "\n")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False})
    main()
