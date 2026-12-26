"""Train the forecast VAE on a Modal GPU, driven from this machine and billed by the second.

Usage (from the project root):
    modal volume put fvae data/panels/top500.npz /panel.npz                     # send the data once
    modal run --detach scripts/modal_job.py::train --stage preflight            # synthetic gate
    modal run --detach scripts/modal_job.py::train --stage pilot                # short run: time and cost
    modal run --detach scripts/modal_job.py::cross --stage pilot --extra "--fold 2012"   # cross-stock model
    modal volume get --force fvae out results/fvae                              # copy curves and models here
    modal run scripts/modal_job.py::control --run pilot_pca0_vae_s0 --order '{"stop": true}'
    modal billing summary                                                       # money spent

With --detach the training survives a cut on this machine. Results are saved every 30 seconds in the private
volume `fvae`; starting the same stage again resumes it. Each stage has a hard time limit, so a run cannot spend
without end.
"""

import json
import os
import subprocess
import sys
import time

import modal

REMOTE = "/root/project"
STAGE_HOURS = {"preflight": 0.75, "pilot": 4.0, "full": 20.0}

app = modal.App("forecast-vae")
volume = modal.Volume.from_name("fvae", create_if_missing=True)
orders = modal.Dict.from_name("fvae-orders", create_if_missing=True)
# Only the training code is sent: no key, no licence.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("torch==2.10.0", "numpy==2.4.2")
    .add_local_file("src/__init__.py", f"{REMOTE}/src/__init__.py")
    .add_local_dir("src/forecast_vae", f"{REMOTE}/src/forecast_vae", ignore=["__pycache__"])
    .add_local_file("scripts/train_forecast_vae.py", f"{REMOTE}/scripts/train_forecast_vae.py")
    .add_local_file("scripts/train_cross_vae.py", f"{REMOTE}/scripts/train_cross_vae.py")
    .add_local_file("scripts/train_allocator.py", f"{REMOTE}/scripts/train_allocator.py")
)


def deliver_orders(out: str) -> None:
    """Write pending orders where the training loop reads them."""
    for run in list(orders.keys()):
        if os.path.isdir(f"{out}/{run}"):
            with open(f"{out}/{run}/control.json.tmp", "w") as f:
                json.dump(orders.pop(run), f)
            os.replace(f"{out}/{run}/control.json.tmp", f"{out}/{run}/control.json")
            print("order delivered to", run, flush=True)


@app.function(image=image, gpu="T4", cpu=4, memory=8192, volumes={"/vol": volume}, timeout=24 * 3600,
              max_containers=6)
def train(stage: str, n_pca: int = 0, steps: int = 0, tag: str = "", extra: str = "") -> int:
    """
    Run one stage and save its files as it goes.

    :param stage (str): preflight, pilot or full
    :param n_pca (int): PCA factors added next to the learned ones
    :param steps (int): Step budget; 0 keeps the default of the stage
    :param tag (str): Sub-folder of the volume, to keep several trials apart
    :param extra (str): More options for the training script, e.g. "--width 32"

    :return code (int): Exit code of the training script (0 = the stage passed)
    """
    cmd = [sys.executable, "-u", "scripts/train_forecast_vae.py", "--stage", stage,
           "--out", os.path.join("/vol/out", tag),
           "--panel", "/vol/panel.npz", "--n-pca", str(n_pca), "--device", "cuda"]
    cmd += (["--steps", str(steps)] if steps else []) + extra.split()
    return _run(cmd, os.path.join("/vol/out", tag), stage)


@app.function(image=image, gpu="T4", cpu=4, memory=8192, volumes={"/vol": volume}, timeout=3 * 3600,
              max_containers=6)
def cross(stage: str, tag: str = "cross", extra: str = "") -> int:
    """Run one stage of scripts/train_cross_vae.py; extra holds its options, e.g. "--fold 2010"."""
    out = os.path.join("/vol/out", tag)
    cmd = [sys.executable, "-u", "scripts/train_cross_vae.py", "--stage", stage, "--out", out,
           "--panel", "/vol/panel_old.npz", "--device", "cuda", *extra.split()]
    return _run(cmd, out, stage)


@app.function(image=image, gpu="T4", cpu=4, memory=8192, volumes={"/vol": volume}, timeout=3 * 3600,
              max_containers=6)
def pretrain(kind: str, seed: int, folds: str = "2014 2016 2018") -> int:
    """Pretrain on /vol/pre_<kind>.npz (dates before 2014), then learn the real stocks of each fold from there."""
    first, common = f"/vol/out/pre_{kind}", ["--stage", "pilot", "--device", "cuda", "--latents", "20", "--arms",
                                             "vaelocal", "--seed", str(seed)]
    code = _run([sys.executable, "-u", "scripts/train_cross_vae.py", *common, "--panel", f"/vol/pre_{kind}.npz",
                 "--out", first, "--fold", "2012", "--train-start", "1931-12-01", "--steps", "2500"], first, "pilot")
    for fold in folds.split():
        if code == 0:
            out = f"/vol/out/after_{kind}"
            code = _run([sys.executable, "-u", "scripts/train_cross_vae.py", *common, "--panel",
                         "/vol/panel_partial.npz", "--out", out, "--fold", fold, "--start-from",
                         f"{first}/pilot_cross2012"], out, "pilot")
    return code


def _allocator(tag: str, extra: str) -> int:
    out = os.path.join("/vol/out", tag)
    return _run([sys.executable, "-u", "scripts/train_allocator.py", "--panel", "/vol/panel_partial.npz", "--out", out,
                 *extra.split()], out, "preflight")


@app.function(image=image, gpu="T4", cpu=4, memory=8192, volumes={"/vol": volume}, timeout=3600, max_containers=6)
def alloc(tag: str, extra: str) -> int:
    """Forecast models, then portfolios learned end to end; extra holds "--fold 2010" and other options."""
    return _allocator(tag, extra)


@app.function(image=image, cpu=4, memory=6144, volumes={"/vol": volume}, timeout=3600, max_containers=8)
def alloc_cpu(tag: str, extra: str) -> int:
    """The same without a GPU, when the forecast models are already in the folder."""
    return _allocator(tag, extra)


def _run(cmd: list[str], out: str, stage: str) -> int:
    """Run a training script, saving its files and delivering live orders as it goes."""
    limit = time.time() + STAGE_HOURS[stage] * 3600
    os.makedirs(out, exist_ok=True)
    start = time.time()
    proc = subprocess.Popen(cmd, cwd=REMOTE)
    while proc.poll() is None:
        time.sleep(5)
        if time.time() > limit:
            print("time limit of the stage reached, stopping", flush=True)
            proc.kill()
            proc.wait()
        if int(time.time() - start) % 30 < 5:
            deliver_orders(out)
            volume.commit()
    volume.commit()
    print(f"stage {stage}: exit code {proc.returncode}, {(time.time() - start) / 60:.1f} minutes", flush=True)
    return int(proc.returncode)


@app.local_entrypoint()
def control(run: str, order: str) -> None:
    """Send a live order to a run: {"stop": true}, {"lr_scale": 0.5} or {"beta_kl": 0.05}."""
    orders[run] = json.loads(order)
    print("order queued for", run)
