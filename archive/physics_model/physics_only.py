"""
The "physics model alone" signals of the comparison (results/signals/physics_only_seed<s>.npz).

    python -m archive.physics_model.physics_only --seeds 0 1 2 3 4

The model with one housing mode is fitted to the first 60 % of each fault record, with the same part of the healthy
record as background. Five 1-s records are then simulated and cut into windows, of which 46 per class are kept.
The fit sees the whole training part, not only the 5 known windows, so the comparison favours this baseline.
"""

import argparse
import os

import numpy as np

from archive.physics_model import calibrate as cal
from common import cwru
from common.files import load_json, run_jobs, save_signals

FITS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "physics_only_fits.json")
N = 46


def training_part(x):
    return x[:int(np.floor(0.6 * len(x)))]


def prepare(k):
    healthy = training_part(cal.record("normal")["signal"])
    rec = cal.record(cwru.NAMES[k])
    rec["signal"] = training_part(rec["signal"])
    return rec, healthy, cal.describe_record(rec, healthy, cal.SEARCH_BAND, cal.EXCESS_NPERSEG)


def fit_job(job):
    rec, healthy, desc = prepare(job["k"])
    return job["key"], cal.fit(desc, rec["signal"], healthy, cal.FIT, job["seed"])["theta"]


def windows(theta, k, seed):
    """46 windows; no window crosses from one simulated record to the next."""
    _, healthy, desc = prepare(k)
    second = int(cwru.RATE_HZ)
    per_record = second // cwru.WIN
    x = cal.simulate_segments(theta, desc, healthy, 5, 15_000_000 + 1000 * k + seed)
    return np.concatenate([x[j * second:j * second + per_record * cwru.WIN].reshape(per_record, cwru.WIN)
                           for j in range(5)])[:N]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    jobs = [{"key": f"{s}|{cwru.NAMES[k]}", "seed": s, "k": k} for s in args.seeds for k in cwru.FAULT_K]
    run_jobs(jobs, fit_job, FITS, args.workers)
    fits = load_json(FITS)
    for s in args.seeds:
        x = np.concatenate([windows(fits[f"{s}|{cwru.NAMES[k]}"], k, s) for k in cwru.FAULT_K])
        save_signals("physics_only", s, x=x.astype(np.float32), k=np.repeat(cwru.FAULT_K, N))


if __name__ == "__main__":
    main()
