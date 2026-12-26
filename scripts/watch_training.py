# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["modal", "tensorboard", "setuptools<81"]
# ///
"""Show the trainings now running on Modal in TensorBoard: http://localhost:8765

Usage (from the project root):
    uv run --no-project scripts/watch_training.py

Only the model being trained in each experiment is shown. It disappears when the next one starts, when the final scores
are written, or after 15 minutes of silence. The linear model stays visible as the zero line of the first chart.
The script reads the private Modal volume and serves this machine alone; it costs no GPU time.
"""

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import modal
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

RUN = re.compile(r"out/(?P<exp>.*)_(?P<arm>twin|direct|linlat|vaelocal|vae|untrained|"
                 r"(?:linear|attention|latent|student|learned|everything|wide|bottleneck)[a-z]*|"
                 r"(?:lin|net|free)[a-z0-9]*)_s(?P<seed>\d+)/history\.jsonl$")
JUDGE = re.compile(r"out/(?P<exp>.*)_(?:judge|alloc[a-z0-9]*)_s(?P<seed>\d+)\.json$")
NAMES = {"twin": "modèle linéaire", "direct": "réseau sans latent", "linlat": "linéaire + latent",
         "vae": "VAE latent", "vaelocal": "VAE latent + petits liens", "untrained": "VAE non entraîné",
         "lin": "portefeuille linéaire", "net": "portefeuille du VAE",
         "free": "portefeuille sans formule",
         "linear": "modèle linéaire", "attention": "réseau d'attention", "latent": "attention + couche latente",
         "student": "VAE à facteurs", "learned": "attention, mémoire apprise", "everything": "tout appris",
         "wide": "attention large", "bottleneck": "attention, tout par le latent"}
FOLDERS = {"pre_real": "préentraînement séries réelles, ", "pre_sim": "préentraînement marché simulé, ",
           "after_real": "actions après séries réelles, ", "after_sim": "actions après marché simulé, "}
# Chart name -> value from (row, best error of the linear model or None). Errors: lower is better.
CHARTS: dict[str, Any] = {
    "Suivi/1. Avance sur le linéaire": lambda r, ref: None if ref is None else ref - r["val_nll"],
    "Suivi/2. Erreur, dates nouvelles": lambda r, ref: r["val_nll"],
    "Suivi/3. Erreur, dates apprises": lambda r, ref: r["train_nll"],
    "Suivi/4. Risques latents actifs": lambda r, ref: sum(k > 0.01 for k in r["kl_dim"]) if any(r["kl_dim"]) else None}
PORTFOLIO_CHARTS: dict[str, Any] = {
    "Portefeuille/1. Paris indépendants, dates nouvelles": lambda r, _: math.exp(r["val"]["log_bets"]),
    "Portefeuille/2. Paris indépendants, dates apprises": lambda r, _: math.exp(r["train"]["log_bets"]),
    "Portefeuille/3. Volatilité annuelle, dates nouvelles (%)":
        lambda r, _: 100 * math.sqrt(252 * math.exp(r["val"]["log_var"])),
    "Portefeuille/4. Score, dates nouvelles (bas = mieux)": lambda r, _: r["val_nll"],
    "Portefeuille/5. Score, dates apprises (bas = mieux)": lambda r, _: r["train_nll"]}
STALE = 900


class Mirror:
    """Copies the curves of running experiments into a TensorBoard folder."""

    def __init__(self, folder: Path) -> None:
        self.folder, self.volume = folder, modal.Volume.from_name("fvae")
        self.writers: dict[str, EventFileWriter] = {}
        self.sent: dict[str, int] = {}
        self.sizes: dict[str, int] = {}

    def refresh(self) -> None:
        """Add new measures, and drop the experiments that are over."""
        files = [e for e in self.volume.listdir("out", recursive=True)]
        runs = [(m, e) for e in files if (m := RUN.search(e.path))]
        over = {(m["exp"], m["seed"]) for e in files if (m := JUDGE.search(e.path))}
        last: dict[tuple[str, str], float] = {}
        for m, e in runs:
            key = (m["exp"], m["seed"])
            last[key] = max(last.get(key, 0), e.mtime)
        live = set()
        for m, e in runs:
            key = (m["exp"], m["seed"])
            if key in over or time.time() - last[key] > STALE or e.mtime < last[key]:
                continue
            year = re.search(r"cross(\d{4})$", m["exp"])
            what = f"appris avant {year[1]}" if year else m["exp"].split("/")[-1]
            what = FOLDERS.get(m["exp"].split("/")[0], "") + what
            arm = re.match(r"linear|attention|latent|student|learned|everything|wide|bottleneck|lin(?!lat)|net|free",
                           m["arm"])
            label = NAMES[arm[0]] + m["arm"][len(arm[0]):] if arm else NAMES[m["arm"]]
            name = f"{label}, {what}, essai {int(m['seed']) + 1}"
            live.add(name)
            if self.sizes.get(name) != e.size:
                self.copy(name, e, m["arm"])
        for name in set(self.writers) - live:
            self.writers.pop(name).close()
            self.sent.pop(name), self.sizes.pop(name)
            shutil.rmtree(self.folder / name)

    def read(self, path: str) -> list[dict[str, Any]]:
        """Measures of one run."""
        text = b"".join(self.volume.read_file(path)).decode()
        return [json.loads(x) for x in text.splitlines() if x.strip()]

    def copy(self, name: str, entry: Any, arm: str) -> None:
        """Send the measures not sent yet."""
        rows, ref = self.read(entry.path), None
        if not rows:
            return
        portfolio = "val" in rows[0]
        first = "linear" if "/risknet/" in entry.path else "twin"
        if arm != first and not portfolio:
            twin = self.read(entry.path.replace(f"_{arm}_s", f"_{first}_s"))
            ref = min(r["val_nll"] for r in twin)
        w = self.writers.setdefault(name, EventFileWriter(str(self.folder / name)))
        for r in rows[self.sent.get(name, 0):]:
            for tag, value in (PORTFOLIO_CHARTS if portfolio else CHARTS).items():
                y = value(r, ref)
                if y is not None:
                    w.add_event(Event(step=r["step"], wall_time=time.time(),
                                      summary=Summary(value=[Summary.Value(tag=tag, simple_value=y)])))
        w.flush()
        self.sent[name], self.sizes[name] = len(rows), entry.size


def main() -> None:
    """Command-line entry point."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--hours", type=float, default=12.0, help="Stops by itself after this time")
    a = p.parse_args()
    end = time.time() + a.hours * 3600
    with tempfile.TemporaryDirectory(prefix="training-") as d:
        mirror = Mirror(Path(d))
        board = subprocess.Popen([sys.executable, "-m", "tensorboard.main", "--logdir", d, "--port", str(a.port),
                                  "--reload_interval", "15", "--window_title", "Entrainements en cours"])
        try:
            while time.time() < end and board.poll() is None:
                try:
                    mirror.refresh()
                except Exception as e:  # network or Modal hiccup: keep the last curves, try again at the next turn
                    print(f"{type(e).__name__}: {e}", flush=True)
                time.sleep(15)
        finally:
            board.terminate()


if __name__ == "__main__":
    main()
