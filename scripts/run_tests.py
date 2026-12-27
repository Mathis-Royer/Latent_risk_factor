"""Run the quick tests again and rewrite docs/TESTS.md, the one table of everything that was tested.

Usage:
    python scripts/run_tests.py                 # rewrite the table; says which tests are out of date
    python scripts/run_tests.py --run stale     # run those that are out of date
    python scripts/run_tests.py --run heatmap ageing

A quick test is a script of docs/latent that needs no training and ends with a line "KEY ...". Each run is kept in
docs/tests/<test>/<date>_<data>.txt: an old answer is never erased. A test is out of date when the data or its script
changed since its last run. Long tests are described by hand in docs/tests/long.csv.

docs/tests/choices.csv lists every choice of method that could change the final result, and the value used today. `with`
names the choices on which its answer depends; `measured_with` is the state of those choices when it was last measured
(written by --measured CHOICE). When one of them moves, the choice is marked to measure again, and by which change.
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
    "crises": "Weak permanent risks or strong rare ones: who sees them, does the memory of past falls help?",
    "lifetimes": "How many risks exist in one, ten, a hundred years?",
    "naming": "Is a known group one risk found, or a combination of several?",
    "portfolio_map": "Can a portfolio be even on every risk found, does it last, does it protect?",
    "budgets": "Should every risk weigh the same, or should its weight depend on its impact?",
    "combinations": "Does a crossing of known groups carry a movement of its own?",
    "identity": "Do the risks found on one half of the companies exist in the other half, on later days?",
    "share": "How much of what other companies will do does each map tell, risks weighed by size?",
    "beyond": "Are there common risks beyond industries, even fine ones?",
    "abroad": "Does a network that learned on America only find real risks in China?",
    "register": "Does a register of old risks see something that the map of the day misses, above all in falls?",
    "resemblance": "Does a memory tied to what stocks look like, not to their names, add to the map of the day?",
    "layer": "Can the map be read in the model itself, rather than drawn from its links?",
    "same": "Is the map unique: two draws of the network, and a year later?",
    "falls": "Did the map drawn before a great fall tell which stocks would fall together?",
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


def choices(measured: list[str]) -> list[str]:
    """Lines of the table of choices; those just measured take the present state of the choices they depend on."""
    path = "docs/tests/choices.csv"
    with open(path) as f:
        rows = list(csv.DictReader(f))
    now = {x["choice"]: x["today"] for x in rows}
    lines, group = [], ""
    for x in rows:
        need = [c.strip() for c in x["with"].split(";") if c.strip()]
        unknown = [c for c in need if c not in now]
        if unknown:
            raise ValueError(f"{x['choice']}: unknown choices {unknown}")
        if x["choice"] in measured:
            x["measured_with"] = "; ".join(f"{c}={now[c]}" for c in need)
            x["state"] = "measured"
        old = dict(p.split("=", 1) for p in x["measured_with"].split("; ") if "=" in p)
        moved = [c for c in need if c in old and old[c] != now[c]]
        state = f"**measure again**: {', '.join(moved)} changed" if moved else x["state"]
        if x["group"] != group:
            group = x["group"]
            lines += ["", f"### {group}", "", "| Choice | Values to compare | Today | Cost | Depends on | State | "
                      "What we know |", "|---|---|---|---|---|---|---|"]
        lines.append(f"| {x['choice']} | {x['values']} | {x['today']} | {x['cost']} | {', '.join(need)} | {state} | "
                     f"{x['known']} |")
    with open(path, "w", newline="") as f:
        out = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    return lines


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
    p.add_argument("--measured", nargs="*", default=[], metavar="CHOICE")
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
    lines += ["", "## Every choice of method that may change the final model", "", "Filled by hand in "
              "`docs/tests/choices.csv`. Free: measured on forecasts already made. Paid: needs a training. "
              "The order of the campaign is in the "
              "[DVT](DVT.md), section 10.", *choices(a.measured)]
    with open("docs/TESTS.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("out of date:", [n for n in QUICK if stale(n)] or "none")


if __name__ == "__main__":
    main()
