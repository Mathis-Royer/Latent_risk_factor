"""Trainings of docs/campaign/quarters.py on rented GPUs, billed by the second; judged afterwards on the laptop.

Usage (from the project root; data once, under a new name so that nothing is overwritten):
    modal volume put fvae data/panels/market.npz /campaign/market.npz
    modal volume put fvae results/risknet/campaign/linear/model.pt /campaign/linear.pt
    modal run scripts/modal_campaign.py --jobs "time:quarters:384:0 time:reference:768:0"      # a few cents
    modal run --detach scripts/modal_campaign.py --jobs "exam:reference:384:0 exam:quarters:384:0"
    modal volume get --force fvae campaign/out/ results/risknet/modal/

    modal run --detach scripts/modal_campaign.py --jobs "campaign:DE:384:0"    # a run of docs/campaign/train.py

A job is kind:form:stocks:draw. Kinds: time (60 steps, prints the pace), exam (invented markets, 1,500 steps), real
(America until the end of 2017, 3,000 steps). A job stops at its time limit whatever happens: at most 1.1 dollars.
"""

import modal

REMOTE, MINUTES = "/root/project", 55

app = modal.App("risknet-campaign")
volume = modal.Volume.from_name("fvae")
# Only the code of the models is sent: no key, no licence.
image = (modal.Image.debian_slim(python_version="3.11").uv_pip_install("torch==2.10.0", "numpy==2.4.2")
         .add_local_file("docs/campaign/train.py", f"{REMOTE}/docs/campaign/train.py")
         .add_local_file("src/__init__.py", f"{REMOTE}/src/__init__.py")
         .add_local_dir("src/risknet", f"{REMOTE}/src/risknet", ignore=["__pycache__"]))


@app.function(image=image, gpu="A10G", cpu=3, memory=12288, volumes={"/vol": volume}, timeout=MINUTES * 60,
              max_containers=7, retries=0)
def work(job: str) -> str:
    """Train one model and keep it in the volume."""
    import os
    import shutil
    import subprocess
    import sys
    import time

    import torch
    sys.path.insert(0, REMOTE)
    from src.risknet.data import Market
    from src.risknet.invented import invent
    from src.risknet.model import Config
    from src.risknet.train import Lesson, Recipe, fit
    kind, form, stocks, seed = job.split(":")
    if kind == "campaign":  # the same script as on the laptop, its files in the volume
        begin, here = time.time(), f"{REMOTE}/results/risknet/campaign"
        for name in ("data", "results/risknet/campaign/linear"):
            os.makedirs(f"{REMOTE}/{name}", exist_ok=True)
        for there, name in (("", "data/panels"), ("/linear.pt", "results/risknet/campaign/linear/model.pt"),
                            ("/invented.npz", "results/risknet/campaign/invented.npz")):
            if not os.path.lexists(f"{REMOTE}/{name}"):  # a machine may serve several jobs
                os.symlink(f"/vol/campaign{there}", f"{REMOTE}/{name}")
        done = subprocess.run([sys.executable, "-u", "docs/campaign/train.py", "only", form, seed], cwd=REMOTE,
                              capture_output=True, text=True)
        if done.returncode == 0:
            shutil.copytree(f"{here}/{form}_s{seed}", f"/vol/campaign/out/{form}_s{seed}", dirs_exist_ok=True)
            volume.commit()
        return f"{job}: {(time.time() - begin) / 60:.1f} min, {(done.stdout + done.stderr)[-600:]}"
    out = f"/vol/campaign/out/{kind}_{form}{'' if stocks == '384' else stocks}_s{seed}"
    if os.path.exists(f"{out}/model.pt") and kind != "time":
        return f"{job}: exists already"
    cfg, begin = Config(latent=64, links=True, quarters=form == "quarters"), time.time()
    start = torch.load("/vol/campaign/linear.pt", map_location="cuda", weights_only=True)["model"]
    if kind == "exam":
        for s in (10, 11):
            invent(f"/tmp/{s}.npz", seed=s)
        places = [Market(f"/tmp/{s}.npz", "cuda") for s in (10, 11)]
        dates = [m.grid("1900-01-01", "2100-01-01") for m in places]
    else:
        places = [Market("/vol/campaign/market.npz", "cuda")]
        dates = [places[0].grid("1997-01-01", "2018-01-01")]
    steps = {"time": 60, "exam": 1500, "real": 3000}[kind]
    lessons = [Lesson(steps, [(m, d, 1 / len(places)) for m, d in zip(places, dates)])]
    ready = time.time()
    fit(places[0], cfg, dates[0], Recipe(steps=steps, dates=8, stocks=int(stocks)), int(seed), start,
        "/tmp/time" if kind == "time" else out, lessons=lessons)
    volume.commit()
    return (f"{job}: data {ready - begin:.0f} s, {steps} steps in {(time.time() - ready) / 60:.1f} min, "
            f"memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")


@app.local_entrypoint()
def main(jobs: str) -> None:
    """Start every job, one GPU each, and wait for all of them."""
    for line in work.map(jobs.split(), return_exceptions=True):
        print(line)
