"""Judge the campaign: effect of each choice, a stronger simple rival, falls, companies and market never met.

    python docs/campaign/judge.py              # needs results/risknet/campaign; writes docs/campaign/result.txt

Ridge: a stronger simple rival (idea of Honig and Kircher). The links of each pair of stocks over the next quarter are
regressed on 24 measures of their past links (windows of one month to five years, by day, night and session, and
their main directions), then drawn towards "no link". Fitted on America before 2018 only, like the networks; the force
of the regression and of the last correction are chosen on 2014-2017.
"""

import glob
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

from src.risknet.data import Batch, Market  # noqa: E402
from src.risknet.model import fixed_kernels, gaussian_loss, kernel, rescale  # noqa: E402
from src.risknet.train import load  # noqa: E402

RUNS, STOCKS, SCALES = "results/risknet/campaign", 500, ("daily", "night", "intraday")
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
FALLS = {"2020": ("2020-01", "2020-05"), "2022": ("2022-01", "2022-10")}
FACTORS = {"A": "China added", "C": "each day counts the same", "D": "invented markets first",
           "E": "narrow market first"}


class Ridge:
    """Regression of the next links on the past ones, pair by pair."""

    def __init__(self, market: Market) -> None:
        g, sums, late = np.random.default_rng(5), None, []
        for one in market.grid("1998-01-01", "2018-01-01")[::13]:
            b = market.batch(np.array([one]), [g.choice(len(market.members(one)), 400, False)])
            x, beta = self.look(b)
            y, after = kernel(b.y)
            if market.dates[market.reb[one]] >= np.datetime64("2014-01-01"):
                late.append((x, beta, b.y))
                continue
            i, j = torch.triu_indices(400, 400, 1, device=y.device)
            a = torch.cat([x[0][:, i, j], torch.ones(1, len(i), device=y.device)]).cpu().double()
            part = (a @ a.T, a @ y[0, i, j].cpu().double(), float(after.mean() / beta.mean()))
            sums = part if sums is None else tuple(p + q for p, q in zip(sums, part))
            self.count = getattr(self, "count", 0) + 1
        xx, xy, level = sums  # type: ignore[misc]
        self.level, best = level / self.count, np.inf
        for force in (1e-4, 1e-3, 1e-2, 1e-1):
            w = torch.linalg.solve(xx + force * torch.trace(xx) / len(xx) * torch.eye(len(xx)).double(), xy)
            for shrink in (0.7, 0.8, 0.9, 1.0):
                self.w, self.shrink = w.float().to(DEVICE), shrink
                error = float(np.mean([gaussian_loss(self.build(x, beta), y).item() for x, beta, y in late]))
                if error < best:
                    best, kept = error, (self.w, shrink, force)
        self.w, self.shrink, self.force = kept

    @staticmethod
    def look(b: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Measures of the past links, and the link with the market."""
        kernels, betas = fixed_kernels(b, SCALES)
        more = [kernel(b.e[:, -21:])[0], kernel(b.e[:, -126:])[0], kernel(rescale(b.e, 5))[0]]
        return torch.cat([kernels, torch.stack(more, 1)], 1), betas[:, :2].mean(1)

    def build(self, x: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        """A valid table of correlations."""
        n = x.shape[2]
        R = self.shrink * (torch.einsum("k,bkij->bij", self.w[:-1], x) + self.w[-1])
        R = R - torch.diag_embed(torch.diagonal(R, dim1=1, dim2=2)) + torch.eye(n, device=x.device)
        size, u = torch.linalg.eigh(R.cpu())
        R = ((u * size.clamp(min=0.05)[:, None]) @ u.transpose(1, 2)).to(x.device)
        d = torch.diagonal(R, dim1=1, dim2=2).rsqrt()
        beta = (beta * self.level).clamp(-0.98, 0.98)
        s = (1 - beta ** 2).sqrt()
        return beta[:, :, None] * beta[:, None] + R * (d * s)[:, :, None] * (d * s)[:, None]

    def __call__(self, b: Batch) -> torch.Tensor:
        return self.build(*self.look(b))


@torch.no_grad()
def look(market: Market, models: dict, ridge: Ridge) -> list[dict]:
    """Errors of every model at each date, all companies and hidden ones."""
    g, rows = np.random.default_rng(0), []
    for one in market.grid("2018-01-01", "2027-01-01")[::13]:
        pool = market.members(one)
        who = np.sort(g.choice(len(pool), min(STOCKS, len(pool)), False))
        b, never = market.batch(np.array([one]), [who]), np.flatnonzero(market.witness[pool[who]])
        seen, row = fixed_kernels(b, SCALES), {"date": str(market.dates[market.reb[one]])}
        links = {n: m(b, seen=seen).C for n, m in models.items()} | {"ridge": ridge(b)}
        links["mean of the references"] = torch.stack([c for n, c in links.items() if n.startswith("ref")]).mean(0)
        for n, C in links.items():
            row["all", n] = gaussian_loss(C, b.y).item()
            row["never met", n] = gaussian_loss(C[:, never][:, :, never], b.y[:, :, never]).item()
        rows.append(row)
    return rows


def main() -> None:
    """Tables, then the effects and the decision."""
    america = Market("data/panels/market.npz", DEVICE)
    names = [os.path.basename(os.path.dirname(p)) for p in sorted(glob.glob(f"{RUNS}/*/model.pt"))]
    models = {n: load(f"{RUNS}/{n}/model.pt", DEVICE) for n in names}
    with torch.no_grad():
        ridge = Ridge(america)
    rows = {"America": look(america, models, ridge)}
    del america
    rows["China"] = look(Market("data/panels/china.npz", DEVICE), models, ridge)
    text = [f"ridge: force {ridge.force}, drawn towards no link {ridge.shrink}"]

    def gap(place: str, kind: str, n: str, a: str, b: str) -> np.ndarray:
        return 1000 * np.array([r[kind, n] - r[kind, "linear"] for r in rows[place] if a <= r["date"] < b])
    everyone = [k[1] for k in rows["America"][0] if k[0] == "all"]
    columns = [("America", "all", "2018", "2022"), ("China", "all", "2018", "2022"), ("America", "all", "2022", "2027"),
               ("China", "all", "2022", "2027"), ("America", "never met", "2018", "2027"),
               ("China", "never met", "2018", "2027"), *(("America", "all", *d) for d in FALLS.values())]
    text.append("surprise less that of the linear model, x 1,000 | " + " | ".join(
        f"{p}{', never met' if k != 'all' else ''} {a} to {b}" for p, k, a, b in columns))
    v = {n: np.array([gap(p, k, n, a, b).mean() for p, k, a, b in columns]) for n in everyone}
    text += [f"{n} | " + " | ".join(f"{x:+.1f}" for x in v[n]) for n in everyone]
    runs = [n for n in names if n.endswith("_s0") and set(n[:-3]) <= set("ACDE") or n == "ref_s0"]
    draws = [n for n in names if n.startswith("ref_s")]
    if len(runs) == 8 and len(draws) == 4:
        text.append("\neffect of each choice (four runs less four) | score 2018-2021 | what luck allows | America | "
                    "China | America since 2022 | China since 2022 | never met, America | never met, China | decision")
        noise = 3.18 * 0.5 ** 0.5 * np.array([v[n] for n in draws]).std(0, ddof=1)
        score = 3.18 * 0.5 ** 0.5 * np.std([v[n][:2].mean() for n in draws], ddof=1)
        for f, what in FACTORS.items():
            on = [n for n in runs if f in n[:-3] and n != "ref_s0"]
            e = np.mean([v[n] for n in on], 0) - np.mean([v[n] for n in runs if n not in on], 0)
            good = e[:2].mean() < -score and (e[:2] < noise[:2]).all()
            text.append(f"{f}: {what} | {e[:2].mean():+.2f} | {score:.2f} | " + " | ".join(f"{x:+.1f}" for x in e[:6])
                        + (" | ADOPTED" if good else " | the reference stays"))
    print("\n".join(text))
    with open("docs/campaign/result.txt", "w", encoding="utf-8") as out:
        out.write("\n".join(text) + "\n")


if __name__ == "__main__":
    main()
