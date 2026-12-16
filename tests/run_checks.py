"""
Quick checks (about a minute). From the repository folder:

    python -m tests.run_checks

The first three need no data. The last one needs the CWRU files.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import math

import numpy as np
import torch

from archive.physics_model import impulse_model as im
from common import cwru
from common.files import load_signals
from signal_generation import physics as ph


def ring_against_direct_sum():
    """The fast recursive rendering equals adding up every ring sample by sample."""
    gen = torch.Generator().manual_seed(1)
    times = torch.sort(torch.rand(3, 25, generator=gen, dtype=torch.float64) * 0.16 - 0.08, dim=1).values
    sizes = torch.rand(3, 25, generator=gen, dtype=torch.float64)
    f = torch.tensor([900.0, 3300.0, 5000.0], dtype=torch.float64)
    zeta = torch.tensor([0.004, 0.05, 0.02], dtype=torch.float64)
    fast = ph.ring_mode(times, sizes, f, zeta)
    t = (torch.arange(ph.N_PRE + cwru.WIN, dtype=torch.float64) - ph.N_PRE) / cwru.RATE_HZ
    since = t[None, None, :] - times[:, :, None]
    each = ph.mode_response(since.clamp(min=0), f[:, None, None], zeta[:, None, None]) * (since >= 0)
    direct = (sizes[:, :, None] * each).sum(dim=1)
    return float((fast - direct).abs().max() / direct.abs().max()) < 1e-10


def same_as_numpy_model():
    """Mode response and load zone equal the numpy model of archive/physics_model."""
    t = np.linspace(0, 0.02, 500)
    a = ph.mode_response(torch.tensor(t), torch.tensor(3300.0, dtype=torch.float64),
                         torch.tensor(0.05, dtype=torch.float64)).numpy()
    psi = np.linspace(-np.pi, np.pi, 361)
    load = ph.load_at(torch.tensor(psi)[None, :], {"eps": torch.tensor([0.7], dtype=torch.float64)}, "inner")[0].numpy()
    return (np.abs(a - im.accelerance_impulse(t, 3300.0, 0.05)).max() < 1e-12
            and np.abs(load - im.load_factor_eps(psi, 0.7)).max() < 1e-12)


def gradients():
    """Derivatives with respect to the settings agree with finite differences."""
    cls = {"fault_type": "inner", "f_fault": 162.2, "f_turn": 29.95, "fixed_modes": [(1250.0, 0.06, 0.6)]}
    gen = torch.Generator().manual_seed(2)
    draws = {"u": torch.rand(1, generator=gen, dtype=torch.float64), "psi0": torch.ones(1, dtype=torch.float64),
             "e": torch.randn(1, ph.N_STRIKES, generator=gen, dtype=torch.float64),
             "nu": torch.randn(1, ph.N_STRIKES, generator=gen, dtype=torch.float64)}
    start = torch.tensor([1.5, 2.0, 3300.0, 0.05, 0.01, 0.3], dtype=torch.float64)

    def energy(v):
        theta = dict(zip(["A", "eps", "f1", "zeta1", "sigma_s", "sigma_a"], v[:, None]))
        return (ph.impacts(theta, cls, draws)[:, -cwru.WIN:] ** 2).mean()
    v = start.clone().requires_grad_(True)
    energy(v).backward()
    for j in range(len(start)):
        h = torch.zeros_like(start)
        h[j] = 1e-6 * start[j]
        slope = float((energy(start + h) - energy(start - h)) / (2 * h[j]))
        if not math.isclose(slope, float(v.grad[j]), rel_tol=1e-4):
            return False
    return True


def stored_signals():
    """The saved settings give the stored signals of seed 0 again."""
    from signal_generation.model import make_windows
    from signal_generation.run import GROUPS, tuned
    stored = load_signals("calibrated_model", 0)
    for group in GROUPS:
        model = tuned(0, group)
        for c, cls in enumerate(model.classes):
            x, _ = make_windows(model, c, 0, 5)
            reference = stored[cls["k"]][:5]
            if np.abs(x - reference).max() > 1e-4 * reference.std():
                return False
    return True


def main():
    checks = [ring_against_direct_sum, same_as_numpy_model, gradients]
    if os.path.exists(os.path.join(cwru.RAW_DIR, "normal", "97.mat")):
        checks.append(stored_signals)
    else:
        print("skip  stored_signals (no CWRU files found)")
    results = {check.__name__: check() for check in checks}
    for name, ok in results.items():
        print("pass " if ok else "FAIL ", name)
    if not all(results.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
