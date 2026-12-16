"""
Train PIAE-DT on the 5 known windows per fault class and write its signals. From the repository folder:

    python -m piae_dt.run --seeds 0 1 2 3 4        about 10 minutes per seed
    python -m piae_dt.run --seeds 0 --no-physics   the same network without the physics losses

One network covers all nine fault classes. It sees exactly the same windows as the calibrated model
(common/splits.py). Writes results/signals/piae_dt_seed<s>.npz and results/piae_dt/training.json.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse

import numpy as np

from common import cwru
from common.files import RESULTS, run_jobs, save_signals
from common.splits import time_split
from piae_dt import network

PATH = os.path.join(RESULTS, "piae_dt", "training.json")
N_PER_CLASS = 495


def job_run(job):
    seed, physics = job["seed"], job["physics"]
    known = time_split(cwru.load_signals(), seed)["C"]
    labels = np.array([cwru.CLASSES[k]["label"] for k in known["k"]])
    model, history = network.train(known["x"], labels, seed, physics)
    k_latent, c_latent = network.latents(model, known["x"], labels)
    rng = np.random.default_rng([seed, 1, 0])
    xs = [network.generate(model, k_latent[known["k"] == k], c_latent[known["k"] == k], cwru.CLASSES[k]["label"],
                           N_PER_CLASS, rng) for k in cwru.FAULT_K]
    save_signals("piae_dt" if physics else "piae_dt_no_physics", seed, x=np.concatenate(xs).astype(np.float32),
                 k=np.repeat(cwru.FAULT_K, N_PER_CLASS))
    return job["key"], {"history": history, "k": k_latent, "c": c_latent}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--no-physics", action="store_true")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    name = "no_physics" if args.no_physics else "physics"
    run_jobs([{"key": f"{name}|{s}", "seed": s, "physics": not args.no_physics} for s in args.seeds], job_run, PATH,
             args.workers)


if __name__ == "__main__":
    main()
