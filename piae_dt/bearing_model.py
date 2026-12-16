"""
The bearing model behind PIAE-DT: one degree of freedom, nine Hertz contacts.

    M s'' + C s' + K sum_j max(delta_j, 0)^1.5 cos(theta_j) = W
    delta_j = s cos(theta_j) - clearance - h_j        h_j: extra slack while ball j is in the defect

Shang, Wang, Pan, Li & Gao (2026), Eng. Appl. Artif. Intell. 163, 113017, Eqs. (5)-(13); called "the paper" here.
It is a reduction of the two-degree-of-freedom model of Qin, Liu, Wang & Mao (2024), Knowledge-Based Systems 292,
111641, which is followed where the paper is silent: one contact coefficient, and the projection cos(theta_j).

Against the CWRU recordings its fault frequencies are right, but its amplitude is several times too large and it
rings at one frequency only.
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from common.bearing import D_BALL, D_PITCH, D_RACE_INNER, D_RACE_OUTER, CONTACT_ANGLE, N_BALLS, cage_speed

CLEARANCE = 13.2e-6         # [m]  assumption: within the normal class for this bore (ISO 5753-1); not given by CWRU
K_CONTACT = 1.3e10          # [N/m^1.5]  Qin et al. (2024), Table 4
C_DAMPING = 300.0           # [N s/m]    Qin et al. (2024), Table 4
LOAD = 450.0                # W [N]      assumption: neither paper states it
RESONANCE_HZ = 3400.0       # measured: where the CWRU faults add the most power; sets the mass M


def wrapped(a, b):
    """Smallest signed angle from b to a, in (-pi, pi]."""
    return (a - b + np.pi) % (2.0 * np.pi) - np.pi


def ball_positions(t, shaft):
    """Angle of every ball from the load direction, [balls] or [balls, times]."""
    t = np.asarray(t, dtype=float)
    offsets = 2.0 * np.pi * np.arange(N_BALLS) / N_BALLS
    return cage_speed(shaft) * t + offsets.reshape(-1, *([1] * t.ndim))


def in_defect(t, fault_type, size_m, shaft):
    """Is ball j inside the defect at time t? Half-width of the defect: arcsin(size / diameter) (Eqs. 8-9).

    outer: defect fixed at the load-zone centre; inner: it turns with the shaft; ball: it is on ball 0, which
    meets a race twice per revolution about its own axis.
    """
    t = np.asarray(t, dtype=float)
    if fault_type == "outer":
        return np.abs(wrapped(ball_positions(t, shaft), 0.0)) < np.arcsin(size_m / D_RACE_OUTER)
    if fault_type == "inner":
        return np.abs(wrapped(shaft * t, ball_positions(t, shaft))) < np.arcsin(size_m / D_RACE_INNER)
    ratio = (D_BALL / D_PITCH) * np.cos(CONTACT_ANGLE)
    spin = 0.5 * shaft * (D_PITCH / D_BALL) * (1.0 - ratio ** 2) * t
    beta = np.arcsin(size_m / D_BALL)
    flags = np.zeros((N_BALLS,) + t.shape, dtype=bool)
    flags[0] = (np.abs(wrapped(spin, 0.5 * np.pi)) < beta) | (np.abs(wrapped(spin, 1.5 * np.pi)) < beta)
    return flags


def drop_depth(size_m):
    """How far a ball sinks into a defect of this width [m] (Eq. 10): the sagitta of the chord."""
    r = 0.5 * D_BALL
    return r - np.sqrt(r ** 2 - (0.5 * size_m) ** 2)


def contact_force(s, t, fault_type, size_m, shaft):
    """Force of all balls on the moving part, along the load [N]. A ball without contact gives none."""
    theta = ball_positions(t, shaft)
    slack = drop_depth(size_m) * in_defect(t, fault_type, size_m, shaft) if size_m else 0.0
    delta = s * np.cos(theta) - CLEARANCE - slack
    return K_CONTACT * np.sum(np.maximum(delta, 0.0) ** 1.5 * np.cos(theta), axis=0)


def mean_force(s, shaft, size_m=0.0):
    """Contact force averaged over one turn of the cage."""
    t = np.linspace(0.0, 2.0 * np.pi / cage_speed(shaft), 64, endpoint=False)
    return np.mean(contact_force(s, t, "outer", size_m, shaft))


def static_deflection(shaft, size_m=0.0):
    """Position s [m] at which the contacts carry the load W."""
    return brentq(lambda s: mean_force(s, shaft, size_m) - LOAD, CLEARANCE, CLEARANCE + 1e-3)


def effective_mass(shaft):
    """M [kg] that puts the resonance at RESONANCE_HZ: contact stiffness at the static position / omega^2."""
    s0, ds = static_deflection(shaft), 1e-9
    stiffness = (mean_force(s0 + ds, shaft) - mean_force(s0 - ds, shaft)) / (2.0 * ds)
    return stiffness / (2.0 * np.pi * RESONANCE_HZ) ** 2


def simulate(fault_type, size_m, rpm=1797.0, duration_s=0.5, rate_hz=12000.0, settle_s=0.05):
    """(time, acceleration [m/s^2]) of the model, started from its static position."""
    shaft = 2.0 * np.pi * rpm / 60.0
    mass = effective_mass(shaft)

    def acceleration(t, s, v):
        return (LOAD - C_DAMPING * v - contact_force(s, t, fault_type, size_m, shaft)) / mass
    total = settle_s + duration_s
    sol = solve_ivp(lambda t, y: [y[1], acceleration(t, y[0], y[1])], (0.0, total),
                    [static_deflection(shaft, size_m), 0.0], method="LSODA", rtol=1e-6, atol=1e-12,
                    t_eval=np.arange(0.0, total, 1.0 / rate_hz))
    if not sol.success:
        raise RuntimeError(sol.message)
    keep = sol.t >= settle_s
    return sol.t[keep] - settle_s, acceleration(sol.t, *sol.y)[keep]
