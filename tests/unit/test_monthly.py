"""The monthly base rebuilt from published signals: returns, values and dead companies must come back as they were."""

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.returns.monthly import LEARN, build, month

N, END, DEAD = 40, 2016, month(2010, 6)


@pytest.fixture()
def library(tmp_path: Path) -> tuple[Path, np.ndarray, np.ndarray]:
    """Signals of 40 invented companies, computed as the library does. Company 3 fails in June 2010."""
    rng, n_m = np.random.default_rng(0), month(END + 1)
    ret = rng.normal(0.01, 0.06, (n_m, N))
    ret[DEAD - 20:DEAD + 1, 3] = np.where(np.arange(21) < 13, 0.01, -0.15)
    price, log = np.cumprod(1 + ret, 0), np.log1p(ret)
    value = 1e9 * np.exp(rng.normal(0, 1, N)) * price / price[0]
    dollars = value * 0.1
    company, date, x = [], [], {c: [] for c in ("MomSeasonShort", "Mom6m", "Mom12m", "High52", "DolVol", "VolMkt")}
    for j in range(N):
        for k in range(12, DEAD + 1 if j == 3 else n_m):
            company.append(100 + j)
            date.append((1963 + k // 12) * 100 + k % 12 + 1)
            x["MomSeasonShort"].append(ret[k - 11, j])
            x["Mom6m"].append(np.expm1(log[k - 5:k, j].sum()))
            x["Mom12m"].append(np.expm1(log[k - 11:k, j].sum()))
            x["High52"].append(price[k, j] / price[k - 11:k + 1, j].max())
            x["DolVol"].append(13.82 - np.log(dollars[k - 2, j]))
            x["VolMkt"].append(-dollars[k - 11:k + 1, j].mean() / value[k, j])
    pq.write_table(pa.table({"permno": company, "yyyymm": date, **x}), tmp_path / "signals.parquet")
    (tmp_path / "doc.csv").write_text("Acronym,Year,Cat.Data\nMom12m,1993,Price\nVolMkt,1998,Trading\n")
    return tmp_path, ret, value


def test_the_base_gives_back_what_the_signals_were_made_of(library: tuple[Path, np.ndarray, np.ndarray]) -> None:
    folder, ret, value = library
    b = build(str(folder / "signals.parquet"), str(folder / "doc.csv"), END)
    known = (b["route"] == 1) | (b["route"] == 2)
    np.testing.assert_allclose(b["ret"][known], ret[known], atol=1e-4)
    assert known[1:DEAD - 1, 3].all() and known[1:-1, 5].all() and not known[-1].any()
    assert b["route"][DEAD, 3] == 3 and b["last"][3] == DEAD and b["failed"].tolist() == [j == 3 for j in range(N)]
    np.testing.assert_allclose(b["ret"][DEAD, 3], -0.15, atol=1e-4)  # far from its high: the third route is exact
    late = slice(LEARN, len(ret) - 14)
    np.testing.assert_allclose(b["value"][late, 5], value[late, 5], rtol=1e-4)
    assert b["row"].min() == LEARN and not ((b["row"] > DEAD) & (b["stock"] == 3)).any()
    one = b["signals"][b["row"] == LEARN + 5]
    assert np.abs(one.mean(0)).max() < 1 and one.max() > 120 and one.min() < -120
    assert b["kind"][list(b["names"]).index("Mom12m")] == "Price"
