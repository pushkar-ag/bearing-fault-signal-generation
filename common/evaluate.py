"""
Score generated signals against the real test windows. From the repository folder:

    python -m common.evaluate --seeds 0 1 2 3 4

Writes results/closeness.json and prints the class means. For every seed and fault class, each set holds 46 windows
and is compared with the 46 real test windows of that class:

    real               46 other real windows of the same record, from its training part: the best possible score
    copies             the 5 known windows repeated
    physics_only       the physics model alone, fitted to the record by least squares (archive/physics_model)
    calibrated_model   the physics model tuned by the critic
    piae_dt            the auto-encoder method
    noise, healthy     white noise at the level of the known windows, and real healthy windows. A useful measure
                       must call these two far from the fault

A method whose signal file results/signals/<method>_seed<s>.npz is missing is left out.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse

import numpy as np

from common import cwru, metrics
from common.files import RESULTS, load_signals, run_jobs, signal_file
from common.splits import of_class, time_cut, time_split

N = 46                                                   # test windows per fault class
PATH = os.path.join(RESULTS, "closeness.json")
METHODS = ["physics_only", "calibrated_model", "piae_dt"]
SHOWN = ["spectral_rmse_db", "envelope_rmse_db", "kurtosis_error_pct", "mmd2", "c2st", "strike_scatter_error"]


def other_real_windows(signal, k, seed):
    """46 windows of the training part that share no samples with each other."""
    end = time_cut(len(signal))["train_end"]
    starts = np.arange(0, end - cwru.WIN + 1, cwru.WIN)
    if len(starts) < N:                                  # the short healthy record: allow about 23 % overlap
        starts = np.linspace(0, end - cwru.WIN, N).astype(int)
    else:
        starts = starts[np.sort(np.random.default_rng([15, 1, seed, k]).choice(len(starts), N, replace=False))]
    return np.stack([signal[s:s + cwru.WIN] for s in starts])


def pick(method, windows, k, seed):
    """The 46 windows of a method that are scored: a fixed random choice per seed and class."""
    if len(windows) <= N:
        return windows
    if method == "calibrated_model":
        rng = np.random.default_rng([26, 1, seed, k])
    else:
        rng = np.random.default_rng([15, 2, seed, k])
        rng.choice(N, N, replace=False)                  # two choices are skipped, so that the windows are the
        rng.choice(len(windows), N, replace=False)       # ones of the reported scores
    return windows[np.sort(rng.choice(len(windows), N, replace=False))]


def score_job(job):
    seed, k = job["seed"], job["k"]
    signals = cwru.load_signals()
    split = time_split(signals, seed)
    c = cwru.CLASSES[k]
    known, healthy = of_class(split["C"], k), of_class(split["B"], 0)
    ctx = metrics.class_context(c["fault_type"], signals[k][1], known, healthy)
    sets = {"real": other_real_windows(signals[k][0], k, seed), "copies": known[np.arange(N) % len(known)]}
    for method in METHODS:
        if os.path.exists(signal_file(method, seed)):
            sets[method] = pick(method, load_signals(method, seed)[k], k, seed)
    sets["noise"] = (np.random.default_rng([15, 3, seed, k]).standard_normal((N, cwru.WIN))
                     * np.sqrt((known ** 2).mean()))
    sets["healthy"] = other_real_windows(signals[0][0], 0, seed)
    test, known = (metrics.summarise(x, ctx) for x in (of_class(split["A"], k), known))
    return job["key"], {name: metrics.all_measures(metrics.summarise(x, ctx), test, known, ctx, seed)
                        for name, x in sets.items()}


def class_mean(scores, seed, name, measure):
    return float(np.mean([scores[f"{seed}|{cwru.NAMES[k]}"][name][measure] for k in cwru.FAULT_K]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", default=PATH, help="scores already in this file are kept, not computed again")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args()
    jobs = [{"key": f"{s}|{cwru.NAMES[k]}", "seed": s, "k": k} for s in args.seeds for k in cwru.FAULT_K]
    scores = run_jobs(jobs, score_job, args.out, args.workers)

    print(f"\nMean over the 9 fault classes, then mean and standard deviation over seeds {args.seeds}")
    print(f"{'':18}" + "".join(f"{m:>22}" for m in SHOWN))
    for name in scores[jobs[0]["key"]]:
        seeds = [s for s in args.seeds if all(name in scores[f"{s}|{cwru.NAMES[k]}"] for k in cwru.FAULT_K)]
        cells = []
        for m in SHOWN:
            v = [class_mean(scores, s, name, m) for s in seeds]
            cells.append(f"{np.mean(v):.3f}" + (f" +- {np.std(v, ddof=1):.3f}" if len(v) > 1 else ""))
        print(f"{name:18}" + "".join(f"{cell:>22}" for cell in cells))


if __name__ == "__main__":
    main()
