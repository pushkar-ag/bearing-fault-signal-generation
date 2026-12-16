"""
The SKF 6205-2RS bearing of the CWRU drive end: geometry and kinematics. Nothing here is fitted.

Geometry: Shang et al. (2026), Table 1. The pitch diameter is printed there as 39.00 mm; 39.04 mm is used
because it reproduces CWRU's published fault-frequency multiples (BPFO / f_shaft = 3.5848).
"""

import numpy as np

N_BALLS = 9
D_BALL = 7.94e-3            # ball diameter [m]
D_PITCH = 39.04e-3          # pitch diameter [m]
CONTACT_ANGLE = 0.0         # [rad]
D_RACE_INNER = D_PITCH - D_BALL     # [m]
D_RACE_OUTER = D_PITCH + D_BALL     # [m]
MIL = 25.4e-6               # 0.001 inch [m]


def cage_speed(shaft_rad_s):
    """omega_c = (omega_s / 2) (1 - (d / D) cos alpha)   [rad/s]"""
    return 0.5 * shaft_rad_s * (1.0 - (D_BALL / D_PITCH) * np.cos(CONTACT_ANGLE))


def fault_frequencies(shaft_rad_s):
    """Shaft, cage, BPFO, BPFI and BSF [Hz]. BSF is a ball's spin rate about its own axis."""
    f_s = shaft_rad_s / (2.0 * np.pi)
    f_c = cage_speed(shaft_rad_s) / (2.0 * np.pi)
    ratio = (D_BALL / D_PITCH) * np.cos(CONTACT_ANGLE)
    return {"f_shaft": f_s, "f_cage": f_c, "BPFO": N_BALLS * f_c, "BPFI": N_BALLS * (f_s - f_c),
            "BSF": (D_PITCH / (2.0 * D_BALL)) * (1.0 - ratio ** 2) * f_s}


def rates(rpm):
    """Strike rate per fault type, and the rate at which the defect passes through the load zone [Hz].

        outer  BPFO      the defect stands still in the load zone
        inner  BPFI      the defect turns with the shaft
        ball   2 x BSF   a spalled ball strikes the inner and the outer race in turn; it moves with the cage
    """
    f = fault_frequencies(2.0 * np.pi * rpm / 60.0)
    return {"f_shaft": f["f_shaft"], "f_cage": f["f_cage"],
            "fault": {"outer": f["BPFO"], "inner": f["BPFI"], "ball": 2.0 * f["BSF"]},
            "modulation": {"outer": 0.0, "inner": f["f_shaft"], "ball": f["f_cage"]}}
