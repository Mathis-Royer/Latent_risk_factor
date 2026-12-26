"""Run the quick tests again and rewrite docs/TESTS.md, the one table of everything that was tested.

Usage:
    python scripts/run_tests.py                 # rewrite the table; says which tests are out of date
    python scripts/run_tests.py --run stale     # run those that are out of date
    python scripts/run_tests.py --run heatmap ageing

A quick test is a script of docs/latent that needs no training and ends with a line "KEY ...". Each run is kept in
docs/tests/<test>/<date>_<data>.txt: an old answer is never erased. A test is out of date when the data or its script
changed since its last run. Long tests are described by hand in docs/tests/long.csv.
"""

import argparse
import csv
import glob
import hashlib
import os
import subprocess
import sys
import time

import duckdb

QUICK = {
    "heatmap": "How many risks per stock, and how many have a known name?",
    "how_many": "Does keeping more risks spoil the forecast?",
    "links": "Which length of return, from a day to a month, announces links best (2003-2025)?",
    "hourly": "Do hours do better than days (2020-2026)?",
    "ageing": "How fast do links change, is an old memory useful?",
    "transfer": "Do models trained on America work in China? How fast do they age?",
    "planted": "Which hidden risks are found in an invented market?",
    "upper_bound": "What would a perfect knowledge of links bring to a portfolio?",
}


def digest(text: str) -> str:
    """Six letters that change when the text changes."""
    return hashlib.sha1(text.encode()).hexdigest()[:6]


def version() -> str:
    """Six letters that change when the data change."""
    with duckdb.connect("data/world.duckdb", read_only=True) as db:
        return digest(str(db.sql("""select count(*), sum(days), sum(usable::int), sum(changed), max(last)
                                    from asset""").fetchall()))


def script(name: str) -> str:
    """Six letters that change when the script changes."""
    with open(f"docs/latent/{name}.py") as f:
        return digest(f.read())


def run(name: str, data: str) -> None:
    """Run one test and keep its answer."""
    start = time.time()
    done = subprocess.run([sys.executable, "-W", "ignore", f"docs/latent/{name}.py"], capture_output=True, text=True,
                          timeout=1800, check=False)
    if done.returncode or "KEY " not in done.stdout:
        print(f"{name}: FAILED\n{done.stderr[-1500:]}", flush=True)
        return
    os.makedirs(f"docs/tests/{name}", exist_ok=True)
    with open(f"docs/tests/{name}/{time.strftime('%Y-%m-%d_%H%M')}_{data}.txt", "w") as f:
        f.write(f"data {data} script {script(name)} seconds {time.time() - start:.0f}\n{done.stdout}")
    print(f"{name}: {time.time() - start:.0f} s", flush=True)


def answers(name: str) -> list[tuple[str, str, str, str]]:
    """Every kept answer, newest first: day, data, script, key line."""
    out = []
    for path in sorted(glob.glob(f"docs/tests/{name}/*.txt"), reverse=True):
        with open(path) as f:
            text = f.read()
        head = text.split("\n", 1)[0].split()
        key = next(x[4:] for x in text.splitlines() if x.startswith("KEY "))
        out.append((os.path.basename(path)[:10], head[1], head[3], key))
    return out


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", nargs="*", default=[], choices=[*QUICK, "stale", "all"])
    a = p.parse_args()
    data = version()

    def stale(name: str) -> bool:
        last = answers(name)
        return not last or last[0][1:3] != (data, script(name))
    for name in QUICK:
        if name in a.run or "all" in a.run or "stale" in a.run and stale(name):
            run(name, data)
    lines = ["# Everything that was tested", "", "Written by `scripts/run_tests.py`: do not edit. Older answers are "
             "kept in `docs/tests/`; the number of trials is in [trials.csv](trials.csv).", "",
             f"## Quick tests (data version {data})", "", "| Question | Answer | Before | State | Details |",
             "|---|---|---|---|---|"]
    for name, question in QUICK.items():
        kept = answers(name)
        old = next((x[3] for x in kept[1:] if x[3] != kept[0][3]), "")
        state = "**to run again**" if stale(name) else "up to date"
        lines.append(f"| {question} | {kept[0][3] if kept else 'never run'} | {old} | {state} | "
                     f"[{name}.py](latent/{name}.py) |")
    lines += ["", "## Long tests", "", "Run only with the agreement of the owner. A question is never closed by a "
              "quick test when a long one could answer otherwise.", "", "| Question | Answer | State | Details |",
              "|---|---|---|---|"]
    with open("docs/tests/long.csv") as f:
        lines += [f"| {x['question']} | {x['answer']} | {x['state']} | {x['where']} |" for x in csv.DictReader(f)]
    with open("docs/TESTS.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("out of date:", [n for n in QUICK if stale(n)] or "none")


if __name__ == "__main__":
    main()
