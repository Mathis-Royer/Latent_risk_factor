"""Trainings of docs/campaign/quarters.py on rented GPUs, billed by the second; judged afterwards on the laptop.

Usage (from the project root; data once, under a new name so that nothing is overwritten):
    modal volume put fvae data/panels/market.npz /campaign/market.npz
    modal volume put fvae results/risknet/campaign/linear/model.pt /campaign/linear.pt
    modal run scripts/modal_campaign.py::main --jobs "time:quarters:384:0 time:reference:768:0"      # a few cents
    modal run --detach scripts/modal_campaign.py::main --jobs "exam:reference:384:0 exam:quarters:384:0"
    modal volume get --force fvae campaign/out/ results/risknet/modal/

    modal run --detach scripts/modal_campaign.py::main --jobs "campaign:DE:384:0"    # a run of docs/campaign/train.py

    modal run --detach scripts/modal_campaign.py::studies --jobs "docs/gap/one.py,draw,0 docs/campaign/memory.py"
    modal volume get --force fvae campaign/studies/ results/risknet/modal/

A job is kind:form:stocks:draw. Kinds: time (60 steps, prints the pace), exam (invented markets, 1,500 steps), real
(America until the end of 2017, 3,000 steps), short (the same, 1,000 steps), longer (9,000).
A job stops at its time limit whatever happens: at most 1.1 dollars.
"""

import modal

REMOTE, MINUTES = "/root/project", 55

app = modal.App("risknet-campaign")
volume = modal.Volume.from_name("fvae")
# Only the code of the models is sent: no key, no licence.
image = (modal.Image.debian_slim(python_version="3.11")
         .uv_pip_install("torch==2.10.0", "numpy==2.4.2", "duckdb", "pandas")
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
    from src.risknet.train import Lesson, Recipe, fit, load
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
    steps = {"time": 60, "exam": 1500, "real": 3000, "short": 1000, "longer": 9000}[kind]
    recipe = Recipe(steps=steps, dates=16 if form == "wide16" else 8, stocks=int(stocks),
                    ahead=126 if form == "ahead126" else 63)
    if form == "ahead126":  # nothing of 2018 in the target
        dates = [places[0].grid("1997-01-01", "2018-01-01", horizon=126)]
    count = {"short": 4, "real": 3}.get(kind, 0) if form == "taught" else 0
    teachers = [load(f"/vol/campaign/out/ref_s{s}/model.pt", "cuda") for s in range(count)] or None
    lessons = [Lesson(steps, [(m, d, 1 / len(places)) for m, d in zip(places, dates)])]
    ready = time.time()
    fit(places[0], cfg, dates[0], recipe, int(seed), start,
        "/tmp/time" if kind == "time" else out, lessons=lessons, teachers=teachers)
    volume.commit()
    return (f"{job}: data {ready - begin:.0f} s, {steps} steps in {(time.time() - ready) / 60:.1f} min, "
            f"memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")


STUDIES = {f: f"results/risknet/pilot/cross2010_{f}/model.pt" for f in (
    "linear_s0", "linear_s1", "linear_s2", "risks64linkslong_s0", *(f"attentionlong_s{s}" for s in range(3)))}
STUDIES |= {f"index_s{s}": f"results/gap/direct_index2005_s{s}.pt" for s in range(3)}
STUDIES["bills"] = "data/external/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip"  # public, K. French
extended = image
for folder in ("docs/gap", "docs/pilot", "docs/campaign", "docs/latent"):
    extended = extended.add_local_dir(folder, f"{REMOTE}/{folder}", ignore=["**/*", "!*.py"])
for file in STUDIES.values():
    extended = extended.add_local_file(file, f"{REMOTE}/{file}")


@app.function(image=extended, gpu="A10G", cpu=3, memory=16384, volumes={"/vol": volume}, timeout=MINUTES * 60,
              max_containers=7, retries=0)
def study(job: str, rows: list[int]) -> str:
    """Run one script of docs/ as on the laptop, then keep in the volume every file it wrote."""
    import os
    import shutil
    import subprocess
    import sys
    import time
    begin = time.time()
    os.chdir(REMOTE)
    if not os.path.lexists("data/panels"):
        os.symlink("/vol/campaign", "data/panels")
    if os.path.exists("/vol/campaign/studies/results"):  # what earlier studies made is not trained again
        shutil.copytree("/vol/campaign/studies/results", "results", dirs_exist_ok=True)
    begin = time.time()
    os.makedirs("results/gap/linear", exist_ok=True)
    for k in rows:  # their names are the dates of decision
        open(f"results/gap/linear/{k}.npy", "w", encoding="utf-8").close()
    done = subprocess.run([sys.executable, "-u", "-W", "ignore", *job.split(",")], capture_output=True, text=True)
    for folder in ("results", "docs"):
        for where, _, files in os.walk(folder):
            for f in files:
                path = f"{where}/{f}"
                if os.path.getmtime(path) > begin and "/linear/" not in path and not f.endswith(".pyc"):
                    os.makedirs(f"/vol/campaign/studies/{where}", exist_ok=True)
                    shutil.copyfile(path, f"/vol/campaign/studies/{path}")
    volume.commit()
    return f"{job}: {(time.time() - begin) / 60:.1f} min, code {done.returncode}\n{(done.stdout + done.stderr)[-3000:]}"


@app.local_entrypoint()
def studies(jobs: str) -> None:
    """Run scripts of docs/, one GPU each."""
    import os
    rows = sorted(int(f[:-4]) for f in os.listdir("results/gap/linear") if f.endswith(".npy"))
    for line in study.map(jobs.split(), kwargs={"rows": rows}, return_exceptions=True):
        print(line)


@app.local_entrypoint()
def main(jobs: str) -> None:
    """Start every job, one GPU each, and wait for all of them."""
    for line in work.map(jobs.split(), return_exceptions=True):
        print(line)
