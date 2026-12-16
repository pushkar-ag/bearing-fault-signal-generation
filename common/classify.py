"""
Use generated signals as extra training data for a fault classifier. From the repository folder:

    python -m common.classify --seeds 0 1 2 3 4

Training set: 500 healthy windows + the 5 known windows per fault class + n extra windows per fault class, for
n = 5, 15, 45, 95, 145, 495. The classifier is trained from scratch each time and scored on the real test windows.
Score: recall per class, averaged over the 10 classes, then over the six values of n.

Where the extra windows come from:
    none               no extra windows
    copies             the 5 known windows repeated
    calibrated_model, piae_dt      generated signals
    real               other real training windows: the upper reference

Writes results/classifier.json. About 340 trainings for all five seeds; use fewer seeds for a trial.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse

import numpy as np

from common import cwru
from common.classifier import train_and_score
from common.files import METHODS, RESULTS, load_json, load_signals, run_jobs, signal_file
from common.splits import of_class, time_split

PATH = os.path.join(RESULTS, "classifier.json")
EXTRA = [5, 15, 45, 95, 145, 495]
SOURCES = ["none", "copies"] + METHODS + ["real"]


def extra_windows(source, split, seed, n):
    """{k: n windows} for the nine fault classes."""
    if source in METHODS:
        return {k: w[:n] for k, w in load_signals(source, seed).items()}
    out = {}
    for k in cwru.FAULT_K:
        if source == "copies":
            known = of_class(split["C"], k)
            out[k] = np.concatenate([known] * (n // len(known)))
        else:
            real = of_class(split["D"], k)
            out[k] = real[np.random.default_rng([79, seed, k]).permutation(len(real))[:n]]
    return out


def score_job(job):
    split = time_split(cwru.load_signals(), job["seed"])
    xs, ks = [split["B"]["x"], split["C"]["x"]], [split["B"]["k"], split["C"]["k"]]
    if job["n"]:
        for k, w in sorted(extra_windows(job["source"], split, job["seed"], job["n"]).items()):
            xs.append(w)
            ks.append(np.full(len(w), k))
    return job["key"], train_and_score(np.concatenate(xs), np.concatenate(ks), split["A"]["x"], split["A"]["k"],
                                       job["seed"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=SOURCES)
    parser.add_argument("--extra", type=int, nargs="+", default=EXTRA)
    parser.add_argument("--out", default=PATH, help="scores already in this file are kept, not computed again")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    jobs = []
    for source in args.sources:
        for s in args.seeds:
            if source in METHODS and not os.path.exists(signal_file(source, s)):
                print(f"{source}, seed {s}: no signals, using stored scores if there are any")
            for n in ([0] if source == "none" else args.extra):
                jobs.append({"key": f"{source}|{n}|{s}", "source": source, "seed": s, "n": n})
    stored = load_json(args.out, {})
    jobs = [j for j in jobs if j["key"] in stored or j["source"] not in METHODS
            or os.path.exists(signal_file(j["source"], j["seed"]))]
    scores = run_jobs(jobs, score_job, args.out, args.workers)

    print("\nMean recall over the 10 classes [%], mean over the values of n, then over seeds")
    for source in args.sources:
        per_seed = [np.mean([scores[j["key"]]["score"] for j in jobs if j["source"] == source and j["seed"] == s])
                    for s in args.seeds if any(j["source"] == source and j["seed"] == s for j in jobs)]
        if per_seed:
            sd = f" +- {100 * np.std(per_seed, ddof=1):.1f}" if len(per_seed) > 1 else ""
            print(f"{source:18} {100 * np.mean(per_seed):5.1f}{sd}")


if __name__ == "__main__":
    main()
