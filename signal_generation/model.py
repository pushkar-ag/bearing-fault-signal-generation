"""
The calibrated physics model: one set of physical settings per fault class, plus the code that draws windows.

Every window gets its own settings, drawn from the class's range:
    theta = lo (hi / lo)^sigmoid(centre + exp(spread) xi),   xi ~ N(0, 1)
so a draw never leaves [lo, hi], and the draws are spread evenly on a log scale.

Tuned per class: centre and spread of
    A        mean strike size [file units]            f1, zeta1  main housing mode [Hz], [-]
    eps      load-zone parameter (inner race, ball)   sigma_s    slip: relative jitter of the strike intervals [-]
    m        rotating load (outer race) [-]           sigma_a    scatter of the strike sizes [-]
    r_io     inner / outer strike size (ball) [-]
and one value each of rho (random share of the excitation), 10 gains of H [dB], 16 levels of eta [dB].
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.cwru import WIN
from signal_generation import physics as ph

RANGES = {"A": (1e-4, 1e3), "eps": (0.05, 100.0), "f1": (0.9, 1.1), "zeta1": (0.5, 2.0), "sigma_s": (0.001, 0.08),
          "m": (0.01, 5.0), "sigma_a": (0.01, 1.5), "r_io": (0.02, 1.0)}      # f1, zeta1: times the measured value
PARAMS = list(RANGES)
ZETA_LIMITS = (0.003, 0.3)
F1_MAX = 5400.0                        # [Hz]
SHARE_MAX, SHARE_START = 0.95, 0.25
GAIN_MAX_DB = 20.0

# Each window draws 14 standard-normal numbers, of which 8 are used (column of each setting below). The unused
# ones keep the random stream, and so the signals, identical to the reported results.
N_XI = 14
XI_COLUMN = [0, 1, 2, 3, 4, 5, 6, 13]


class CalibratedModel(nn.Module):
    def __init__(self, classes):
        """classes: one measured.measure() dict per fault class."""
        super().__init__()
        n = len(classes)
        lo, hi = np.zeros((n, len(PARAMS))), np.zeros((n, len(PARAMS)))
        for c, cls in enumerate(classes):
            f1, zeta1, _ = cls["modes"][0]
            for j, p in enumerate(PARAMS):
                lo[c, j], hi[c, j] = RANGES[p]
                if p == "f1":
                    lo[c, j], hi[c, j] = lo[c, j] * f1, min(hi[c, j] * f1, F1_MAX)
                if p == "zeta1":
                    lo[c, j], hi[c, j] = max(lo[c, j] * zeta1, ZETA_LIMITS[0]), min(hi[c, j] * zeta1, ZETA_LIMITS[1])
            cls["fixed_modes"] = cls["modes"][1:]
        self.classes = classes
        self.healthy_rms = classes[0]["healthy_rms"]
        self.rolloff = classes[0]["rolloff"]
        self.log_lo, self.log_hi = torch.tensor(np.log(lo)), torch.tensor(np.log(hi))
        self.background = torch.tensor(np.stack([cls["background"] for cls in classes]))
        self.noise_limits = torch.tensor(np.array([cls["noise_limits_db"] for cls in classes], dtype=np.float64))

        def tuned(shape, value):
            return nn.Parameter(torch.full(shape, value, dtype=torch.float64))
        self.centre = tuned((n, len(PARAMS)), 0.0)
        self.spread = tuned((n, len(PARAMS)), math.log(0.3))
        self.gain_raw = tuned((n, len(ph.H_BANDS)), 0.0)
        self.noise_raw = tuned((n, len(ph.ETA_BANDS)), -30.0)
        self.share_raw = tuned((n,), math.log(SHARE_START / SHARE_MAX / (1 - SHARE_START / SHARE_MAX)))

    # -- settings in physical units -------------------------------------------------
    def theta(self, c, xi):
        """Settings of class c for draws xi [n, 14]: {name: [n]}."""
        z = torch.sigmoid(self.centre[c] + torch.exp(self.spread[c]) * xi[:, XI_COLUMN])
        return {p: torch.exp(self.log_lo[c, j] + z[:, j] * (self.log_hi[c, j] - self.log_lo[c, j]))
                for j, p in enumerate(PARAMS)}

    def gains_db(self, c):
        return GAIN_MAX_DB * torch.tanh(self.gain_raw[c] / GAIN_MAX_DB)

    def noise_db(self, c):
        """Noise levels, held smoothly below their measured limits."""
        limit = self.noise_limits[c]
        return limit - F.softplus(limit - self.noise_raw[c])

    def random_share(self, c):
        return SHARE_MAX * torch.sigmoid(self.share_raw[c])

    # -- windows ----------------------------------------------------------------------
    def draws(self, n, gen):
        """Random numbers for n windows, for training."""
        normal = dict(generator=gen, dtype=torch.float64)
        return {"xi": torch.randn(n, N_XI, **normal), "u": torch.rand(n, **normal),
                "e": torch.randn(n, ph.N_STRIKES, **normal), "nu": torch.randn(n, ph.N_STRIKES, **normal),
                "first_race": torch.randint(0, 2, (n,), generator=gen), "psi0": 2 * math.pi * torch.rand(n, **normal),
                "background": torch.randint(0, self.background.shape[1], (n,), generator=gen),
                "white": torch.randn(n, WIN, **normal), "q": torch.randn(n, ph.N_PRE + WIN, **normal)}

    def render(self, c, draws):
        """n windows of class c, and their parts: impacts, random force, noise, background, settings."""
        cls = self.classes[c]
        theta = self.theta(c, draws["xi"])
        n = len(draws["u"])
        gains = self.gains_db(c)[None, :].expand(n, -1)
        struck = ph.path_filter(ph.impacts(theta, cls, draws), gains, theta["f1"], self.rolloff)
        shaken = ph.path_filter(ph.random_force(theta, cls, self.random_share(c), draws), gains, theta["f1"],
                                self.rolloff)
        eta = ph.noise(self.noise_db(c)[None, :].expand(n, -1), draws["white"], self.healthy_rms, self.rolloff)
        background = self.background[c][draws["background"]]
        return struck + shaken + background + eta, {"impacts": struck, "random": shaken, "noise": eta,
                                                    "background": background, "theta": theta}

    # -- saving and loading ------------------------------------------------------------
    def settings(self, c):
        """Everything tuned for class c, in physical units."""
        with torch.no_grad():
            theta = self.theta(c, torch.zeros(1, N_XI, dtype=torch.float64))
            return {"centre": {p: float(v[0]) for p, v in theta.items()},
                    "spread": {p: float(torch.exp(self.spread[c, j])) for j, p in enumerate(PARAMS)},
                    "random_share": float(self.random_share(c)), "filter_gains_db": self.gains_db(c).tolist(),
                    "noise_levels_db": self.noise_raw[c].tolist()}

    @torch.no_grad()
    def load_settings(self, c, s):
        def logit(p):
            p = np.clip(p, 1e-12, 1 - 1e-12)
            return math.log(p / (1 - p))
        for j, p in enumerate(PARAMS):
            lo, hi = float(self.log_lo[c, j]), float(self.log_hi[c, j])
            self.centre[c, j] = logit((math.log(s["centre"][p]) - lo) / (hi - lo))
            self.spread[c, j] = math.log(s["spread"][p])
        self.gain_raw[c] = torch.tensor(GAIN_MAX_DB * np.arctanh(np.array(s["filter_gains_db"]) / GAIN_MAX_DB))
        self.noise_raw[c] = torch.tensor(s["noise_levels_db"])
        self.share_raw[c] = logit(s["random_share"] / SHARE_MAX)


# ---------------------------------------------------------------------------
# Final signals
# ---------------------------------------------------------------------------

def window_draws(seed, k, i, n_background):
    """Random numbers of window i of class k, from its own streams: any window can be made again on its own."""
    r = np.random.default_rng([91, seed, k - 1, i])
    xi = [r.standard_normal(5)]
    # u and psi0 are rounded to 32 bits, as they were for the reported signals
    d = {"u": np.float32(r.uniform()), "e": r.standard_normal(ph.N_STRIKES),
         "psi0": np.float32(r.uniform(0, 2 * np.pi)),
         "background": int(r.integers(n_background)), "white": r.standard_normal(WIN)}
    xi.append([np.random.default_rng([92, seed, k - 1, i]).standard_normal()])
    r = np.random.default_rng([94, seed, k - 1, i])
    xi.append(r.standard_normal(N_XI - 6))
    d["xi"] = np.concatenate(xi)
    d["nu"] = r.standard_normal(ph.N_STRIKES)
    d["first_race"] = int(r.integers(2))
    d["q"] = np.random.default_rng([95, seed, k - 1, i]).standard_normal(ph.N_PRE + WIN)
    return d


@torch.no_grad()
def make_windows(model, c, seed, n, chunk=99):
    """n windows of class c: (windows [n, 1024], their settings [n, 8] in the order of PARAMS)."""
    k = model.classes[c]["k"]
    xs, thetas = [], []
    for start in range(0, n, chunk):
        ds = [window_draws(seed, k, i, model.background.shape[1]) for i in range(start, min(start + chunk, n))]
        draws = {key: torch.tensor(np.stack([d[key] for d in ds])) for key in ds[0]}
        x, parts = model.render(c, draws)
        xs.append(x.numpy())
        thetas.append(np.stack([parts["theta"][p].numpy() for p in PARAMS], axis=1))
    return np.concatenate(xs), np.concatenate(thetas)
