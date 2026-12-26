"""Train and judge the risk models on a rented GPU, billed by the second.

Usage (from the project root):
    modal volume put fvae data/panels/market.npz /market.npz                       # send the data once
    modal run --detach scripts/modal_risknet.py --jobs "--before 2010 --arms linear attention --out dev"
    modal run --detach scripts/modal_risknet.py --jobs "measure --before 2010 --end 2014 --runs dev --out eval"
    modal volume get --force fvae out/risknet results/                             # copy everything here
    modal billing summary

Several jobs, separated by "|", run at the same time, one GPU each. Results are saved every 30 seconds in the private
volume; a job started again skips the models already finished. A job stops at its time limit whatever happens.
"""

import os
import subprocess
import sys
import time

import modal

REMOTE, HOURS = "/root/project", 1.5

app = modal.App("risknet")
volume = modal.Volume.from_name("fvae")
# Only the code of the models is sent: no key, no licence.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .uv_pip_install("torch==2.10.0", "numpy==2.4.2")
    .add_local_file("src/__init__.py", f"{REMOTE}/src/__init__.py")
    .add_local_dir("src/risknet", f"{REMOTE}/src/risknet", ignore=["__pycache__"])
    .add_local_file("scripts/train_risknet.py", f"{REMOTE}/scripts/train_risknet.py")
    .add_local_file("scripts/evaluate_risknet.py", f"{REMOTE}/scripts/evaluate_risknet.py")
)


@app.function(image=image, gpu=["A10G", "L4"], cpu=3, memory=9216, volumes={"/vol": volume},
              timeout=int(HOURS * 3600) + 120, max_containers=6)
def work(options: str) -> int:
    """Run train_risknet.py, or evaluate_risknet.py when the job starts with `measure`; folders are in the volume."""
    words = options.split()
    for i in (words.index(name) + 1 for name in ("--out", "--runs") if name in words):
        words[i] = os.path.join("/vol/out/risknet", words[i])
    script = "scripts/evaluate_risknet.py" if words[0] == "measure" else "scripts/train_risknet.py"
    start = time.time()
    job = subprocess.Popen([sys.executable, "-u", script, "--market", "/vol/market.npz", *words], cwd=REMOTE)
    while job.poll() is None:
        time.sleep(30)
        volume.commit()
        if time.time() - start > HOURS * 3600:
            print("time limit reached, stopping", flush=True)
            job.kill()
            job.wait()
    volume.commit()
    print(f"exit code {job.returncode}, {(time.time() - start) / 60:.1f} minutes", flush=True)
    return int(job.returncode)


@app.local_entrypoint()
def main(jobs: str) -> None:
    """Start every job and wait for all of them."""
    print(list(work.map([j.strip() for j in jobs.split("|")])))
