"""Where results are kept, and running many jobs side by side with resume."""

import json
import multiprocessing as mp
import os
import time

import numpy as np

from common.cwru import ROOT

RESULTS = os.path.join(ROOT, "results")
SIGNALS = os.path.join(RESULTS, "signals")               # generated windows, <method>_seed<s>.npz
METHODS = ["calibrated_model", "piae_dt"]


def to_builtin(obj):
    """numpy numbers and arrays -> plain JSON types."""
    if isinstance(obj, dict):
        return {str(key): to_builtin(v) for key, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_builtin(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def save_json(obj, path):
    """Written to a temporary file first, so a stopped run never leaves a damaged file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(to_builtin(obj), handle, indent=1)
    for attempt in range(60):                            # on Windows another program can briefly lock the file
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 59:
                raise
            time.sleep(0.5)


def load_json(path, default=None):
    if default is not None and not os.path.exists(path):
        return default
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def signal_file(method, seed):
    return os.path.join(SIGNALS, f"{method}_seed{seed}.npz")


def save_signals(method, seed, **arrays):
    os.makedirs(SIGNALS, exist_ok=True)
    np.savez_compressed(signal_file(method, seed), **arrays)


def load_signals(method, seed):
    """{k: windows} of one method and seed."""
    d = np.load(signal_file(method, seed))
    x, k = d["x"], d["k"]
    return {int(c): x[k == c].astype(float) for c in np.unique(k)}


def _one_thread():
    import torch
    torch.set_num_threads(1)


def run_jobs(jobs, worker, path, n_workers):
    """worker(job) -> (key, result) for every job whose key is not yet in the JSON file at path.

    Each worker uses one CPU thread, so a job gives the same numbers whatever runs beside it. Results are saved
    after every job: a stopped run continues where it stopped.
    """
    results = load_json(path, {})
    todo = [job for job in jobs if job["key"] not in results]
    print(f"{len(jobs) - len(todo)} done before, {len(todo)} to run", flush=True)
    if not todo:
        return results
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(n_workers, len(todo)), initializer=_one_thread) as pool:
        for i, (key, result) in enumerate(pool.imap_unordered(worker, todo)):
            results[key] = result
            save_json(results, path)
            print(f"{i + 1}/{len(todo)} {key} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return results
