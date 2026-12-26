"""Write data/panels/monthly.npz: every ordinary American share since 1963, dead ones included, with 209 signals.

Usage:
    python scripts/build_monthly.py            # about two minutes, 4 GB of memory

Needs, in data/external (free, see data/findings.md): the library of Chen and Zimmermann (osap/) and the monthly
five-factor file of Kenneth French. What is known of the defects of the data goes into the file, key `findings`.
"""

import argparse
import os
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.returns.monthly import LEARN, build, month  # noqa: E402


def official(path: str, n_months: int) -> tuple[np.ndarray, np.ndarray]:
    """Monthly returns of the American market and of Treasury bills, from the library of Kenneth French."""
    with zipfile.ZipFile(path) as z:
        lines = z.read(z.namelist()[0]).decode("latin-1").splitlines()
    market, bill = np.full(n_months, np.nan), np.zeros(n_months)
    for x in (line.split(",") for line in lines):
        if len(x) == 7 and len(x[0].strip()) == 6 and x[0].strip().isdigit():
            k = month(int(x[0].strip()[:4]), int(x[0].strip()[4:]))
            if 0 <= k < n_months:
                market[k], bill[k] = (float(x[1]) + float(x[6])) / 100, float(x[6]) / 100
    return market, bill


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--library", default="data/external/osap")
    p.add_argument("--factors", default="data/external/french/F-F_Research_Data_5_Factors_2x3.zip")
    p.add_argument("--findings", default="data/findings.md")
    p.add_argument("--end", type=int, default=2025)
    p.add_argument("--out", default="data/panels/monthly.npz")
    a = p.parse_args()
    base = build(f"{a.library}/signed_predictors_dl_wide.parquet", f"{a.library}/SignalDoc.csv", a.end)
    market, bill = official(a.factors, len(base["ret"]))
    with open(a.findings, encoding="utf-8") as f:
        base.update(market=market, bill=bill, findings=np.array(f.read()))
    np.savez(a.out, **base)  # type: ignore[arg-type]

    weight = np.nan_to_num(base["value"]) * np.isfinite(base["dollars"])
    ours = np.array([weight[k - 1] @ np.nan_to_num(base["ret"][k]) / weight[k - 1].sum()
                     for k in range(LEARN, len(market))])
    known = np.isfinite(market[LEARN:])
    print(f"{len(base['permno'])} companies, {len(base['row'])} lines, {len(base['names'])} signals; "
          f"{base['failed'].sum()} companies failed")
    print(f"market rebuilt against the official one: correlation "
          f"{np.corrcoef(ours[known], market[LEARN:][known])[0, 1]:.4f}, "
          f"{1200 * ours[known].mean():.1f} against {1200 * market[LEARN:][known].mean():.1f} % a year")


if __name__ == "__main__":
    main()
