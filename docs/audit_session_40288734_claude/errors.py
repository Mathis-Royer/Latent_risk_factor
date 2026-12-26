"""Forecast error of every model, recomputed with independent code and with statistics that allow for linked quarters.

    python docs/audit_session_40288734_claude/errors.py FOLDER_OF_MATRICES [PANEL LEARNING_PANEL]

With the two panels: only the stocks the models never met while learning.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from shared import compare, files, loss, read, unknown  # noqa: E402


def main() -> None:
    """Command-line entry point."""
    E: dict[str, list[float]] = {}
    for f in files(sys.argv[1]):
        z = read(f)
        ok = unknown(z, *sys.argv[2:4]) if len(sys.argv) > 3 else np.ones(len(z["stocks"]), bool)
        C = {a[2:]: z[a][np.ix_(ok, ok)] for a in z if a.startswith("C_")}
        C["linear + network"] = (C["linear"] + C["network"]) / 2
        C["network, 9 repetitions"] = (C["network"] + C["network_simulated"] + C["network_portfolios"]) / 3
        for a, x in C.items():
            E.setdefault(a, []).append(loss(x, z["target"][:, ok]))
    e = {a: np.array(v) for a, v in E.items()}
    for ref in ("linear", "network", "network_simulated"):
        print(f"\nagainst {ref} ({e[ref].mean():.4f})")
        for a in sorted(e, key=lambda a: e[a].mean()):
            if a != ref:
                print(f"  {a:24s}{e[a].mean():.4f}  {compare(e[a] - e[ref])}")
    d = e["network"] - e["linear"]
    z = d - d.mean()
    print("\nlink between the gap of one quarter and the next:", round(float(z[1:] @ z[:-1] / (z @ z)), 2))


if __name__ == "__main__":
    main()
