"""
The time split: which windows may be learned from, and which only test.

    A  test windows                  never used for training, by anything
    B  500 healthy training windows  classifier training; background of the generated signals
    C  5 known windows per fault     the ONLY fault data a generator may learn from
    D  495 other training windows    only used to check modelling choices, and as the "real data" classifier row

Per record of n samples:
    training part  samples [0, 0.6 n)
    gap            1024 samples, never used, so no test window touches a training window
    test part      the rest, cut into windows without overlap
    B, C, D        500 windows spread evenly over the training part
    C              5 of the 500, drawn per seed, sharing no samples with each other
"""

import numpy as np

from common.cwru import CLASSES, WIN

TRAIN_FRACTION = 0.6
N_TRAIN_WINDOWS = 500
N_KNOWN = 5


def time_cut(n_samples):
    """The fixed (seed-independent) part of the split for one record."""
    train_end = int(np.floor(TRAIN_FRACTION * n_samples))
    step = (train_end - WIN) // (N_TRAIN_WINDOWS - 1)
    test_first = train_end + WIN
    n_test = (n_samples - test_first - WIN) // WIN + 1
    return {"train_end": train_end, "train_starts": np.arange(N_TRAIN_WINDOWS) * step,
            "test_starts": test_first + np.arange(n_test) * WIN}


def pick_known(train_starts, seed, k):
    """Indices of the 5 known windows: a seeded random order, kept only if no two share a sample."""
    rng = np.random.default_rng([30, seed, k])
    chosen = []
    for i in rng.permutation(len(train_starts)):
        if all(abs(int(train_starts[i]) - int(train_starts[j])) >= WIN for j in chosen):
            chosen.append(int(i))
            if len(chosen) == N_KNOWN:
                break
    return np.array(chosen)


def time_split(signals, seed):
    """{"A", "B", "C", "D"}, each with x (windows), k (class index) and start (first sample in the record)."""
    parts = {name: {"x": [], "k": [], "start": []} for name in "ABCD"}

    def add(name, signal, k, starts):
        parts[name]["x"].append(np.stack([signal[s:s + WIN] for s in starts]))
        parts[name]["k"].append(np.full(len(starts), k))
        parts[name]["start"].append(np.asarray(starts))

    for c in CLASSES:
        k = c["k"]
        signal, _ = signals[k]
        cut = time_cut(len(signal))
        add("A", signal, k, cut["test_starts"])
        if c["fault_type"] == "normal":
            add("B", signal, k, cut["train_starts"])
        else:
            known = pick_known(cut["train_starts"], seed, k)
            rest = np.setdiff1d(np.arange(N_TRAIN_WINDOWS), known)
            add("C", signal, k, cut["train_starts"][known])
            add("D", signal, k, cut["train_starts"][rest])
    return {name: {key: np.concatenate(v) for key, v in p.items()} for name, p in parts.items()}


def of_class(part, k):
    """The windows of class k in one part of the split, as float64."""
    return part["x"][part["k"] == k].astype(float)
