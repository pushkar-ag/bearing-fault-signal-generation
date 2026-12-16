"""
The physics model of a localised bearing fault: SOURCE -> PATH -> RECEIVER.

    x(t) = A * sum_i a_i * L(psi_i) * k(t - t_i)  +  b(t)

  SOURCE (the bearing; fixed physics plus sourced brackets)
    t_i     impact times. Mean spacing from the bearing kinematics at the
            record's own speed (common/bearing.py), with random slip: a
            renewal process
            t_i = t_{i-1} + T (1 + sigma_s * eps_i), eps_i ~ N(0, 1)
            (Antoni & Randall 2003, J. Vib. Acoust. 125(3)).
    L(psi)  load-zone factor: the load a ball carries at angle psi from the
            load direction, normalised to 1 at the centre. From the Hertz
            static equilibrium of the balls (Harris),
            which gives exactly the Stribeck form
                L(psi) = [(cos psi - cos psi_l) / (1 - cos psi_l)]^(3/2),  |psi| < psi_l
            psi_l is the load-zone half-angle. Impact strength proportional to
            ball load is the assumption of McFadden & Smith (1984, J. Sound
            Vib. 96(1)); reference_model.py tests it. psi turns at the shaft rate for an inner-race defect and at
            the cage rate for a ball defect; an outer-race defect sits still.
    a_i     optional per-impact scatter, lognormal with spread sigma_a.
    pulse   "impulse" (default): the impact is a force impulse.
            "rect": the ball unloads while it crosses the defect and reloads at
            the far edge -- a rectangular unloading of duration
            tau_d = 2 beta / omega_rel, from the defect width and the relative
            angular speed. This would give defect SIZE a physical role, but on
            the CWRU records it fitted worse than the impulse on 11 of 12, so
            the impulse is the default.

  PATH (housing and sensor; identified from data because physics cannot
  predict it)
    k(t)    the exact acceleration response of one mode (f_n, zeta) to the
            source pulse, for t > 0, normalised by omega_n so A is the peak
            acceleration of one centre-of-load-zone impact [file units].
            Derived from m x'' + c x' + k x = F(t); see accelerance_impulse().

  RECEIVER
    A       one lumped gain [file units]: impact force x path gain x the
            unknown unit of the CWRU files. Splitting it is not identifiable.
    b(t)    the measured healthy record at the same load and sampling rate,
            added unscaled (it is the rig's own background vibration).

Everything is evaluated at the EXACT impact times (no rounding to samples):
at 12 kHz, rounding alone would move each impact by up to +/-0.7 % of a BPFI
period, the same size as real slip.

Units: SI unless a name says otherwise. Angles in radians.
"""

import numpy as np
from scipy.optimize import brentq

from common.bearing import D_BALL, D_RACE_INNER, D_RACE_OUTER, N_BALLS, cage_speed, fault_frequencies, rates

# Kernel cut-off: the response is kept until e^(-zeta omega_n t) falls below this.
KERNEL_FLOOR = 1e-6
KERNEL_MAX_S = 2.0

FAULT_TYPES = ("outer", "inner", "ball")


# ---------------------------------------------------------------------------
# 1. KINEMATICS (rates: common/bearing.py)
# ---------------------------------------------------------------------------

def crossing_time(fault_type, size_m, rpm):
    """tau_d [s]: time for the rolling contact to cross a defect of width size_m.

    The defect subtends a full angle 2*beta on the race (or ball) that carries
    it, beta = arcsin(L / D).
    It is crossed at the relative angular speed between the ball contact and
    that surface:
        outer: omega_cage     inner: omega_shaft - omega_cage     ball: ball spin
    All three give tau_d ~ L / v_surface (rolling without sliding), about
    0.30 ms for a 21-mil (0.53 mm) defect at 1797 rpm.
    """
    carrier = {"outer": D_RACE_OUTER, "inner": D_RACE_INNER, "ball": D_BALL}[fault_type]
    beta = np.arcsin(size_m / carrier)
    w_s = 2.0 * np.pi * rpm / 60.0
    w_c = cage_speed(w_s)
    if fault_type == "outer":
        w_rel = w_c
    elif fault_type == "inner":
        w_rel = w_s - w_c
    else:
        f = fault_frequencies(w_s)
        w_rel = 2.0 * np.pi * f["BSF"]          # ball spin rate about its own axis
    return 2.0 * beta / w_rel


def impact_times(duration_s, period_s, slip, rng, t0=None):
    """Impact times [s] in [0, duration): a renewal process with relative jitter `slip`.

    t0 (the first impact) is drawn uniformly over one period when not given, so
    the impact phase is random, as it is for a real record cut at an arbitrary
    instant. Intervals are T (1 + slip * eps), eps ~ N(0, 1), floored at 0.2 T
    so a large slip can never produce a negative interval.
    """
    if t0 is None:
        t0 = rng.uniform(0.0, period_s)
    n = int(np.ceil(duration_s / period_s)) + 3
    eps = rng.standard_normal(n)
    intervals = period_s * np.maximum(1.0 + slip * eps, 0.2)
    times = t0 + np.concatenate([[0.0], np.cumsum(intervals[:-1])])
    return times[times < duration_s]


# ---------------------------------------------------------------------------
# 2. LOAD ZONE (Hertz static equilibrium -> Stribeck form)
# ---------------------------------------------------------------------------

def load_factor(psi, psi_l):
    """L(psi) = [(cos psi - cos psi_l) / (1 - cos psi_l)]^1.5 inside the load zone, else 0.

    psi_l in (0, pi]. psi_l = pi means every ball carries load (the ring is
    loaded all round, e.g. a preloaded or very heavily loaded bearing). This is
    the exact normalised Hertz ball load, see ball_loads(); written with
    2 eps = 1 - cos psi_l it is Harris's/Stribeck's
    [1 - (1 - cos psi) / (2 eps)]^1.5.
    """
    c = np.cos(psi_l)
    val = (np.cos(psi) - c) / (1.0 - c)
    return np.where(val > 0.0, np.abs(val) ** 1.5, 0.0)


def load_factor_eps(psi, eps):
    """L(psi) = [1 - (1 - cos psi) / (2 eps)]_+^1.5  (Harris's load-distribution factor eps).

    eps = (1 - gap / delta_r) / 2 covers every physical case:
        eps < 0.5        positive clearance: only balls within +/-psi_l are loaded,
                         cos psi_l = 1 - 2 eps (identical to load_factor(psi, psi_l))
        eps = 0.5        zero clearance, psi_l = 90 deg
        0.5 < eps <= 1   light preload, psi_l between 90 and 180 deg
        eps > 1          preload: EVERY ball is loaded, and the load varies less
                         and less around the ring as eps grows (L -> 1)
    The angle psi_l cannot describe eps > 1. The CWRU inner-race records at 0 HP need
    it: they show almost no shaft-rate modulation. So eps is the fitted parameter.
    """
    val = 1.0 - (1.0 - np.cos(psi)) / (2.0 * eps)
    return np.where(val > 0.0, np.abs(val) ** 1.5, 0.0)


def ball_loads(delta_r, gap, k_n, psi):
    """Hertz ball loads Q = K_n [delta_r cos psi - gap]_+^1.5 [N].

    delta_r  radial displacement of the inner ring towards the load [m]
    gap      per-ball radial gap = half the radial internal clearance [m]
             (NTN A-88 Sec. 8.1, Fig. 8.1: the radial internal clearance is
             the TOTAL radial play of one ring relative to the other, so each
             side gets half of it when centred; Harris writes delta_r cos psi -
             P_d / 2).
    k_n      ball load-deflection constant, inner and outer contact in series
             [N/m^1.5]; Hertz theory gives 7.80-10.39e9 for the 6205
    """
    d = delta_r * np.cos(psi) - gap
    return k_n * np.where(d > 0.0, np.abs(d) ** 1.5, 0.0)


def solve_equilibrium(load_n, gap, k_n, n_balls=N_BALLS, cage_angle=0.0):
    """delta_r [m] at which the ball loads carry the radial load W.

        W = sum_j Q(psi_j) cos psi_j,   psi_j = cage_angle + 2 pi j / Z

    Rigid rings, radial load only (Harris's radial-load equilibrium). The
    root is bracketed between "just touching" and a generous upper bound.
    """
    psi = cage_angle + 2.0 * np.pi * np.arange(n_balls) / n_balls

    def residual(delta_r):
        return np.sum(ball_loads(delta_r, gap, k_n, psi) * np.cos(psi)) - load_n

    lo = max(gap, 0.0) * (1.0 + 1e-12)
    hi = max(gap, 0.0) + 1e-3
    return brentq(residual, lo, hi, xtol=1e-18, rtol=1e-15, maxiter=500)


def eps_from_physics(load_n, gap, k_n, n_balls=N_BALLS, n_cage_angles=36):
    """Harris's eps = (1 - gap / delta_r) / 2 from the Hertz equilibrium (cage-averaged)."""
    angles = np.linspace(0.0, 2.0 * np.pi / n_balls, n_cage_angles, endpoint=False)
    delta = np.mean([solve_equilibrium(load_n, gap, k_n, n_balls, a) for a in angles])
    return float(0.5 * (1.0 - gap / delta)), float(delta)


def gap_for_eps(eps, load_n, k_n, n_balls=N_BALLS, lo_m=-300e-6, hi_m=60e-6):
    """The per-ball gap [m] that gives this eps under radial load W (Hertz equilibrium).

    The physical reading of a fitted eps: positive = clearance, negative = preload
    (interference). eps depends on the gap only through gap/delta_r, and delta_r
    on the load, so the same eps means a larger preload under a larger load.
    Returns nan if no gap in [lo_m, hi_m] gives this eps.
    """
    def f(gap):
        return eps_from_physics(load_n, gap, k_n, n_balls, n_cage_angles=4)[0] - eps
    try:
        return float(brentq(f, lo_m, hi_m, xtol=1e-12))
    except ValueError:
        return float("nan")


def defect_angle(fault_type, times_s, rates_hz, psi0):
    """Angle [rad] of the defect from the load direction at each impact time."""
    if fault_type == "outer":
        return np.full_like(times_s, psi0)
    if fault_type == "inner":
        return 2.0 * np.pi * rates_hz["f_shaft"] * times_s + psi0
    return 2.0 * np.pi * rates_hz["f_cage"] * times_s + psi0


# ---------------------------------------------------------------------------
# 3. PATH: the exact single-mode acceleration responses
# ---------------------------------------------------------------------------

def accelerance_impulse(t, f_n_hz, zeta):
    """Acceleration response of one mode to a unit force impulse, t > 0, / omega_n.

    From m x'' + c x' + k x = delta(t) with omega_n^2 = k/m, 2 zeta omega_n = c/m:
        x(t)  = e^(-s t) sin(w_d t) / (m w_d),       s = zeta w_n, w_d = w_n sqrt(1 - zeta^2)
        x''(t) = (w_n / (m sqrt(1 - zeta^2))) e^(-s t) [(2 zeta^2 - 1) sin(w_d t)
                                                       - 2 zeta sqrt(1 - zeta^2) cos(w_d t)]
    plus delta(t)/m at t = 0, which is dropped: it is broadband and is removed by
    the acquisition's anti-alias filter (assumption). Divided here by w_n/m, so
    the peak is about 1 and A carries the physical scale. For small zeta this is
    ~ -e^(-s t) sin(w_d t): the classic damped sine, with the sign and the small
    cosine term now exact.
    """
    t = np.asarray(t, dtype=float)
    w_n = 2.0 * np.pi * f_n_hz
    r = np.sqrt(1.0 - zeta ** 2)
    w_d = w_n * r
    out = np.exp(-zeta * w_n * t) * ((2.0 * zeta ** 2 - 1.0) * np.sin(w_d * t)
                                     - 2.0 * zeta * r * np.cos(w_d * t)) / r
    return np.where(t >= 0.0, out, 0.0)


def accelerance_step(t, f_n_hz, zeta):
    """Acceleration response of one mode to a unit force STEP, t >= 0 (times m).

        x''(t) = e^(-s t) [cos(w_d t) - (zeta / sqrt(1 - zeta^2)) sin(w_d t)] / m
    Its derivative is the impulse response above, as it must be.
    """
    t = np.asarray(t, dtype=float)
    w_n = 2.0 * np.pi * f_n_hz
    r = np.sqrt(1.0 - zeta ** 2)
    w_d = w_n * r
    out = np.exp(-zeta * w_n * t) * (np.cos(w_d * t) - (zeta / r) * np.sin(w_d * t))
    return np.where(t >= 0.0, out, 0.0)


def kernel_length_s(f_n_hz, zeta, tau_d=0.0):
    """How long a response is kept: until e^(-zeta omega_n t) < KERNEL_FLOOR."""
    decay = zeta * 2.0 * np.pi * f_n_hz
    return min(-np.log(KERNEL_FLOOR) / decay + tau_d, KERNEL_MAX_S)


def pulse_response(tau, f_n_hz, zeta, pulse="impulse", tau_d=0.0):
    """Response k(tau) to one source event, tau = time since the event starts."""
    if pulse == "impulse":
        return accelerance_impulse(tau, f_n_hz, zeta)
    if pulse == "rect":
        # unloading over [0, tau_d]: -step at entry, +step at exit
        return (-accelerance_step(tau, f_n_hz, zeta)
                + accelerance_step(tau - tau_d, f_n_hz, zeta))
    raise ValueError(f"unknown pulse {pulse!r}")


def path_modes(p):
    """The transfer path as a list of (f_n [Hz], zeta, weight).

    params["modes"] = [(f1, z1, 1.0), (f2, z2, w2), ...] (modal
    superposition of single-mode responses with real, signed weights). Without
    "modes", one mode (f_n_hz, zeta, 1.0).
    """
    if p.get("modes"):
        return [tuple(m) for m in p["modes"]]
    return [(p["f_n_hz"], p["zeta"], 1.0)]


def render(times_s, amplitudes, n_samples, rate_hz, f_n_hz, zeta, pulse="impulse",
           tau_d=0.0):
    """sum_i amplitude_i * k(t - t_i) on the sample grid, at the exact times t_i.

    Each response is evaluated analytically from its own start time, so no
    impact is ever moved to the nearest sample. Responses run until they decay
    below KERNEL_FLOOR or the record ends.
    """
    out = np.zeros(n_samples)
    if len(times_s) == 0:
        return out
    m = int(np.ceil(kernel_length_s(f_n_hz, zeta, tau_d) * rate_hz)) + 1
    first = np.ceil(np.asarray(times_s) * rate_hz).astype(np.int64)      # first sample at or after t_i
    idx = first[:, None] + np.arange(m)[None, :]
    tau = idx / rate_hz - np.asarray(times_s)[:, None]
    vals = np.asarray(amplitudes)[:, None] * pulse_response(tau, f_n_hz, zeta, pulse, tau_d)
    keep = idx < n_samples
    out += np.bincount(idx[keep], weights=vals[keep], minlength=n_samples)[:n_samples]
    return out


# ---------------------------------------------------------------------------
# 4. THE WHOLE MODEL
# ---------------------------------------------------------------------------

DEFAULTS = {
    "f_n_hz": 3400.0,     # transfer-path resonance [Hz] (measured on the 12 kHz data)
    "zeta": 0.05,         # damping ratio of that mode [-]
    "A": 1.0,             # peak acceleration of a centre-of-load-zone impact [file units]
    "psi_l": np.pi / 2,   # load-zone half-angle [rad] (90 deg = zero clearance)
    "slip": 0.01,         # relative spread of impact intervals [-]
    "amp_scatter": 0.0,   # lognormal spread of impact amplitudes [-]
    "psi0": 0.0,          # outer race: defect angle from the load direction [rad]
    "pulse": "impulse",
    "size_m": None,       # defect width [m]; needed only for pulse = "rect"
    "period_scale": 1.0,  # measured / kinematic fault period (real slip lowers the rate)
    "eps": None,          # Harris load-distribution factor; overrides psi_l when set
    "modes": None,        # [(f_n, zeta, weight), ...]; overrides f_n_hz/zeta when set
}


def simulate(duration_s, rate_hz, fault_type, rpm, params, rng, background=None):
    """One record of the model. Returns (x, parts).

    params: dict, any key of DEFAULTS may be overridden.
    rng:    numpy Generator; fixes the impact phase, slip and scatter draws.
    background: None, or an array of at least the record's length (already at
            rate_hz, mean removed by the caller if wanted).
    """
    p = dict(DEFAULTS, **params)
    if fault_type not in FAULT_TYPES:
        raise ValueError(f"fault_type must be one of {FAULT_TYPES}")
    r = rates(rpm)
    n = int(round(duration_s * rate_hz))
    period = p["period_scale"] / r["fault"][fault_type]
    times = impact_times(duration_s, period, p["slip"], rng)

    # where the defect is when it is struck
    if fault_type == "outer":
        psi = defect_angle("outer", times, r, p["psi0"])
    else:
        psi = defect_angle(fault_type, times, r, rng.uniform(0.0, 2.0 * np.pi))
    load = load_factor_eps(psi, p["eps"]) if p["eps"] is not None else load_factor(psi, p["psi_l"])
    scatter = (np.exp(p["amp_scatter"] * rng.standard_normal(len(times))
                      - 0.5 * p["amp_scatter"] ** 2)
               if p["amp_scatter"] > 0 else np.ones(len(times)))
    amplitudes = p["A"] * load * scatter

    tau_d = 0.0
    if p["pulse"] == "rect":
        tau_d = crossing_time(fault_type, p["size_m"], rpm)
    fault = np.zeros(n)
    for f_r, z_r, w_r in path_modes(p):
        fault += w_r * render(times, amplitudes, n, rate_hz, f_r, z_r, p["pulse"], tau_d)

    x = fault.copy()
    if background is not None:
        x = x + np.asarray(background[:n], dtype=float)
    return x, {"fault": fault, "times_s": times, "psi": psi, "load": load,
               "amplitudes": amplitudes, "tau_d": tau_d, "period_s": period,
               "rates": r}
