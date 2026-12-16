"""
Run the calibrated model. From the repository folder:

    python -m signal_generation.run measure  --seeds 0 1 2 3 4     housing modes and noise limits (minutes)
    python -m signal_generation.run train    --seeds 0             tune the settings (hours, see README.md)
    python -m signal_generation.run generate --seeds 0             write the signals

measure and train skip what results/calibrated_model/ already holds. That folder contains the settings of the
reported runs, so "generate" works without training. To train again, delete settings.json first.

The inner/outer-race classes and the ball classes are tuned in two separate runs, each with its own critic.
"""

import argparse
import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")                    # one thread per job: same numbers on every run

import numpy as np

from common import cwru
from common.files import RESULTS, load_json, run_jobs, save_json, save_signals
from common.splits import time_split
from signal_generation import measured
from signal_generation.model import PARAMS, CalibratedModel, make_windows
from signal_generation.training import TRAINING, train

FOLDER = os.path.join(RESULTS, "calibrated_model")
MEASURED = os.path.join(FOLDER, "measured.json")         # "seed|class" -> housing modes, noise limits
SETTINGS = os.path.join(FOLDER, "settings.json")         # "group|seed" -> tuned settings per class
GROUPS = {"race": [1, 2, 3, 4, 5, 6], "ball": [7, 8, 9]}
N_PER_CLASS = 495


def build(seed, group):
    """The model before tuning, with everything that is measured for this seed."""
    signals = cwru.load_signals()
    split = time_split(signals, seed)
    stored = load_json(MEASURED, {})
    return CalibratedModel([measured.measure(signals, split, k, stored.get(f"{seed}|{cwru.NAMES[k]}"))
                            for k in GROUPS[group]])


def tuned(seed, group):
    """The model with its saved settings."""
    saved = load_json(SETTINGS)[f"{group}|{seed}"]["classes"]
    model = build(seed, group)
    for c, cls in enumerate(model.classes):
        model.load_settings(c, saved[cls["name"]])
    return model


def measure_job(job):
    signals = cwru.load_signals()
    part = measured.measure(signals, time_split(signals, job["seed"]), job["k"])
    return job["key"], part["stored"]


def train_job(job):
    model = build(job["seed"], job["group"])

    def report(r, seconds):
        print(f"  {job['key']}: round {r}, {seconds / 60:.0f} min", flush=True)
    log = train(model, job["seed"], dict(TRAINING, rounds=job["rounds"]), report)
    return job["key"], {"classes": {cls["name"]: model.settings(c) for c, cls in enumerate(model.classes)},
                        "log": log}


def generate(seed):
    xs, ks, thetas = [], [], []
    for group in GROUPS:
        model = tuned(seed, group)
        for c, cls in enumerate(model.classes):
            x, theta = make_windows(model, c, seed, N_PER_CLASS)
            xs.append(x.astype(np.float32))
            ks.append(np.full(len(x), cls["k"]))
            thetas.append(theta)
    save_signals("calibrated_model", seed, x=np.concatenate(xs), k=np.concatenate(ks),
                 settings=np.concatenate(thetas), setting_names=np.array(PARAMS))
    print(f"seed {seed}: {sum(map(len, xs))} windows written")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["measure", "train", "generate"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    parser.add_argument("--rounds", type=int, default=TRAINING["rounds"], help="fewer rounds for a quick trial")
    args = parser.parse_args()
    if args.step in ("measure", "train"):
        jobs = [{"key": f"{s}|{cwru.NAMES[k]}", "seed": s, "k": k} for s in args.seeds for k in cwru.FAULT_K]
        run_jobs(jobs, measure_job, MEASURED, args.workers)
    if args.step == "train":
        jobs = [{"key": f"{g}|{s}", "seed": s, "group": g, "rounds": args.rounds}
                for s in args.seeds for g in GROUPS]
        run_jobs(jobs, train_job, SETTINGS, args.workers)
        save_json(TRAINING | {"rounds": args.rounds}, os.path.join(FOLDER, "training.json"))
    if args.step == "generate":
        for seed in args.seeds:
            generate(seed)


if __name__ == "__main__":
    main()
