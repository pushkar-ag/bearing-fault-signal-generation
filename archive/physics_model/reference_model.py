"""
Test of two assumptions of the physics model against a nonlinear dynamic model that does not make them.
From the repository folder (about 15 minutes):

    python -m archive.physics_model.reference_model

The physics model assumes the load-zone law L(psi) and that a strike is proportional to the load on the ball.
The reference is a lumped model of the same bearing with an inner-race slot, of the class of Sawalhi & Randall
(2008, MSSP 22(8):1924-1951) and Sopanen & Mikkola (2003), integrated in time (RK4):
    shaft (x, y) + pedestal (x, y) + one sensor resonator (y)
    9 massless balls, Hertz contacts Q = K_n [delta]_+^1.5 with clearance
    a slot of width L; how deep a ball can sink into it is limited by the curvature of ball and race
Its masses, stiffnesses and dampings are assumptions, chosen to be plausible for the CWRU motor.

Textbook checks first: fault-rate multiples against CWRU's published ones, Stribeck's 4.37, and the kurtosis
1.5 sigma T of a train of decaying rings. Then, for six combinations of defect size, load and gap:
    the exponent p in  strength ~ load^p           (the physics model assumes p = 1)
    the envelope sidebands at BPFI +/- shaft rate, against the physics model at the true eps
    the eps the physics model needs to match them, and the gap that eps implies, against the true gap
There is no slip and no random phase, so nothing is random. Output: results/reference_model.json.
"""

import os
import time

import numpy as np
from scipy.signal import decimate, hilbert

from archive.physics_model import impulse_model as im
from archive.physics_model import tools as tl
from common.bearing import D_BALL, D_PITCH, MIL, N_BALLS, cage_speed, fault_frequencies, rates
from common.files import save_json

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "reference_model.json")

CASES = {
    "kinematics": {"cwru_multiples": {"BPFI": 5.4152, "BPFO": 3.5848, "FTF": 0.39828, "2xBSF": 4.7135},
           "source": "CWRU Bearing Data Center, drive-end bearing page (6205-2RS JEM SKF)",
           "rel_tol": 1e-3},
    "stribeck": {"stribeck_constant": 4.37, "rel_tol": 0.03, "k_n": 9.0e9, "load_n": 450.0},
    "kurtosis": {"f_n_hz": 3200.0, "zeta": 0.03, "rate_hz": 192000.0, "rel_tol": 0.05},
    "reference": {
        "rpm": 1797.0, "k_n": 9.0e9, "gap_m": 4.0e-6,
        "cases": [{"size_mil": 7, "load_n": 200.0}, {"size_mil": 7, "load_n": 1000.0},
                  {"size_mil": 21, "load_n": 200.0}, {"size_mil": 21, "load_n": 1000.0},
                  # preloaded cases: the regime (eps > 1) that the CWRU records need
                  {"size_mil": 7, "load_n": 450.0, "gap_m": -3.0e-6},
                  {"size_mil": 21, "load_n": 450.0, "gap_m": -3.0e-6}],
        # Lumped parameters: ASSUMPTIONS, chosen to be plausible for the CWRU motor
        # and to put the sensor resonance where the fits put it (2.5-3 kHz).
        "m_shaft_kg": 3.0, "m_ped_kg": 5.0, "k_ped_n_m": 2.0e8, "zeta_ped": 0.05,
        "m_res_kg": 0.1, "f_res_hz": 3000.0, "zeta_res": 0.03,
        "c_contact_ns_m": 200.0,
        "internal_rate_hz": 192000.0, "output_rate_hz": 48000.0,
        "settle_s": 0.2, "record_s": 1.0, "convergence_rate_hz": 384000.0,
        "eps_grid": [0.05, 100.0, 120],
        "pass": {"sideband_rel_tol": 0.25, "gap_abs_tol_m": 2.0e-6, "exponent_abs_tol": 0.2},
    },
}


# ---------------------------------------------------------------------------
# Textbook checks
# ---------------------------------------------------------------------------

def kinematics(cfg):
    f = fault_frequencies(2.0 * np.pi)                   # 1 Hz shaft -> multiples
    ours = {"BPFI": f["BPFI"], "BPFO": f["BPFO"], "FTF": f["f_cage"], "2xBSF": 2.0 * f["BSF"]}
    err = {k: abs(ours[k] - v) / v for k, v in cfg["cwru_multiples"].items()}
    return {"ours": ours, "published": cfg["cwru_multiples"], "rel_err": err,
            "passed": bool(max(err.values()) < cfg["rel_tol"])}


def stribeck(cfg):
    """Zero clearance: Q_max / (W/Z) averaged over cage positions (ball on the load line)."""
    delta = im.solve_equilibrium(cfg["load_n"], 0.0, cfg["k_n"])
    psi = 2.0 * np.pi * np.arange(N_BALLS) / N_BALLS
    q = im.ball_loads(delta, 0.0, cfg["k_n"], psi)
    ratio = q.max() / (cfg["load_n"] / N_BALLS)
    return {"ratio": float(ratio), "stribeck": cfg["stribeck_constant"],
            "rel_err": float(abs(ratio - cfg["stribeck_constant"]) / cfg["stribeck_constant"]),
            "passed": bool(abs(ratio - cfg["stribeck_constant"]) / cfg["stribeck_constant"] < cfg["rel_tol"])}


def kurtosis(cfg):
    """Kurtosis of a non-overlapping ring train, no background, no modulation (outer race)."""
    rate = cfg["rate_hz"]
    x, parts = im.simulate(2.0, rate, "outer", 1797.0,
                           {"f_n_hz": cfg["f_n_hz"], "zeta": cfg["zeta"], "slip": 0.0},
                           np.random.default_rng(0))
    d = x - x.mean()
    kurt = float(np.mean(d ** 4) / np.mean(d ** 2) ** 2)
    sigma = cfg["zeta"] * 2.0 * np.pi * cfg["f_n_hz"]
    pred = 1.5 * sigma * parts["period_s"]
    return {"simulated": kurt, "closed_form": pred, "rel_err": abs(kurt - pred) / pred,
            "passed": bool(abs(kurt - pred) / pred < cfg["rel_tol"])}


# ---------------------------------------------------------------------------
# The nonlinear dynamic reference model
# ---------------------------------------------------------------------------

def slot_drop_max(size_m):
    """Deepest the ball's contact can sink into an inner-race slot of width L [m].

    A ball of radius r_b spanning a slot on a convex race of radius r_i sinks by
    (L^2 / 8) (1/r_b + 1/r_i) (small-angle chord geometry; the EDM slot itself,
    0.28 mm deep, is far deeper, so the curvature is the limit). This is the
    ball-size-limited depth of Sawalhi & Randall (2008, Part I).
    """
    r_b = D_BALL / 2.0
    r_i = (D_PITCH - D_BALL) / 2.0
    return size_m ** 2 / 8.0 * (1.0 / r_b + 1.0 / r_i)


def ref_simulate(case, cfg, rate_hz):
    """Time-integrate the reference model. Returns (resonator acceleration, info).

    Coordinates: y is the load direction (psi = 0). Ball j sits at angle psi_j
    from the load direction, unit vector n_j = (sin psi_j, cos psi_j). Contact
    compression delta_j = (u_shaft - u_ped) . n_j - gap - h_j, where h_j is the
    extra separation when ball j is over the slot. The radial load W pushes the
    shaft along +y.
    """
    W, gap, kn = case["load_n"], case.get("gap_m", cfg["gap_m"]), cfg["k_n"]
    L = case["size_mil"] * MIL
    h_max = slot_drop_max(L)
    r_i = (D_PITCH - D_BALL) / 2.0
    curv = 0.5 * (2.0 / D_BALL + 1.0 / r_i)               # drop = curv * u^2 near an edge
    w_s = 2.0 * np.pi * cfg["rpm"] / 60.0
    w_c = cage_speed(w_s)
    z = N_BALLS
    j_ang = 2.0 * np.pi * np.arange(z) / z
    ms, mp, kp = cfg["m_shaft_kg"], cfg["m_ped_kg"], cfg["k_ped_n_m"]
    cp = 2.0 * cfg["zeta_ped"] * np.sqrt(kp * mp)
    mr = cfg["m_res_kg"]
    kr = mr * (2.0 * np.pi * cfg["f_res_hz"]) ** 2
    cr = 2.0 * cfg["zeta_res"] * np.sqrt(kr * mr)
    cc = cfg["c_contact_ns_m"]
    phi0 = 0.3                                                 # defect start angle [rad]

    def drop(t):
        """Extra separation h_j [m] of each ball at time t (inner-race slot)."""
        psi = w_c * t + j_ang
        rel = (psi - (w_s * t + phi0) + np.pi) % (2.0 * np.pi) - np.pi
        s = rel * r_i                                          # arc position on the race [m]
        inside = np.abs(s) < L / 2.0
        u = np.minimum(L / 2.0 + s, L / 2.0 - s)               # distance to the nearer edge
        return np.where(inside, np.minimum(curv * u ** 2, h_max), 0.0), psi

    def rhs(t, y):
        xs, ys, xp, yp, yr, vxs, vys, vxp, vyp, vyr = y
        h, psi = drop(t)
        sn, cs = np.sin(psi), np.cos(psi)
        d = (xs - xp) * sn + (ys - yp) * cs - gap - h
        dv = (vxs - vxp) * sn + (vys - vyp) * cs
        on = d > 0.0
        q = np.where(on, kn * np.abs(d) ** 1.5 + cc * dv, 0.0)
        q = np.maximum(q, 0.0)                                 # contacts push, never pull
        fx, fy = np.sum(q * sn), np.sum(q * cs)
        f_res = kr * (yp - yr) + cr * (vyp - vyr)
        axs = -fx / ms
        ays = (W - fy) / ms
        axp = (fx - kp * xp - cp * vxp) / mp
        ayp = (fy - kp * yp - cp * vyp - f_res) / mp
        ayr = f_res / mr
        return np.array([vxs, vys, vxp, vyp, vyr, axs, ays, axp, ayp, ayr]), ayr

    # start from the static equilibrium of the ring (ped deflection W / k_p)
    delta0 = im.solve_equilibrium(W, gap, kn)
    yp0 = W / kp
    y = np.array([0.0, yp0 + delta0, 0.0, yp0, yp0, 0, 0, 0, 0, 0], dtype=float)
    dt = 1.0 / rate_hz
    n_settle = int(round(cfg["settle_s"] * rate_hz))
    n_rec = int(round(cfg["record_s"] * rate_hz))
    acc = np.empty(n_rec)
    t = 0.0
    for i in range(n_settle + n_rec):
        k1, a = rhs(t, y)
        k2, _ = rhs(t + dt / 2, y + dt / 2 * k1)
        k3, _ = rhs(t + dt / 2, y + dt / 2 * k2)
        k4, _ = rhs(t + dt, y + dt * k3)
        if i >= n_settle:
            acc[i - n_settle] = a
        y = y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += dt
    q_factor = int(round(rate_hz / cfg["output_rate_hz"]))
    out = decimate(acc, q_factor, ftype="fir", zero_phase=True) if q_factor > 1 else acc
    # pass times: the defect meets ball j when the relative angle crosses zero
    t0 = cfg["settle_s"]
    rel_rate = w_s - w_c
    n_pass = int(cfg["record_s"] * rel_rate * z / (2 * np.pi)) + 2
    k = np.arange(-1, n_pass + 1)
    # rel_j(t) = (w_c - w_s) t + j_ang - phi0 = -2 pi m  ->  pass times of ball j
    passes = []
    for jj in range(z):
        tj = (j_ang[jj] - phi0 + 2 * np.pi * k) / rel_rate
        passes += [tt for tt in tj if t0 <= tt < t0 + cfg["record_s"]]
    passes = np.sort(np.array(passes)) - t0
    psi_pass = (w_s * (passes + t0) + phi0) % (2 * np.pi)       # defect angle from load
    return out, {"pass_times_s": passes, "psi_pass": psi_pass, "h_max_m": h_max,
                 "delta_r0_m": delta0}


def per_pass_strength(x, rate, band, passes, window_s):
    env = np.abs(hilbert(tl.bandpass(x - x.mean(), rate, band)))
    out = []
    for tp in passes:
        a, b = int(tp * rate), int((tp + window_s) * rate)
        out.append(env[a:b].max() if b <= len(env) and b > a else np.nan)
    return np.array(out)


def sidebands(x, rate, band, ff, fm):
    f, s = tl.envelope_spectrum(x, rate, band)
    c = tl.line_amplitude(f, s, ff, tl.tolerance_for(ff))
    return (tl.line_amplitude(f, s, ff - fm, tl.tolerance_for(ff - fm)) / c,
            tl.line_amplitude(f, s, ff + fm, tl.tolerance_for(ff + fm)) / c)


def physics_record(eps, cfg, rate, rpm, psi0):
    """The physics model, same path mode as the reference resonator, no slip, no background."""
    p = {"f_n_hz": cfg["f_res_hz"], "zeta": cfg["zeta_res"], "slip": 0.0, "eps": eps}
    x, parts = im.simulate(cfg["record_s"], rate, "inner", rpm, p, np.random.default_rng(1))
    return x


def reference(cfg):
    rate = cfg["output_rate_hz"]
    r = rates(cfg["rpm"])
    ff, fm = r["fault"]["inner"], r["f_shaft"]
    band = tl.resonance_band(cfg["f_res_hz"], rate)
    psi_grid = np.linspace(-np.pi, np.pi, 4001)
    eps_grid = np.geomspace(cfg["eps_grid"][0], cfg["eps_grid"][1], int(cfg["eps_grid"][2]))
    # sideband ratio of the physics model as a function of eps (one curve serves every case)
    curve = np.array([np.mean(sidebands(physics_record(e, cfg, rate, cfg["rpm"], 0.0), rate, band, ff, fm))
                      for e in eps_grid])
    rows = []
    for case in cfg["cases"]:
        t_start = time.time()
        x, info = ref_simulate(case, cfg, cfg["internal_rate_hz"])
        W, gap, kn = case["load_n"], case.get("gap_m", cfg["gap_m"]), cfg["k_n"]
        eps_true, delta_r = im.eps_from_physics(W, gap, kn)
        # (a) per-impact strength vs psi
        strength = per_pass_strength(x, rate, band, info["pass_times_s"], 0.4 / ff)
        psi_c = (info["psi_pass"] + np.pi) % (2 * np.pi) - np.pi
        load_static = im.load_factor_eps(psi_c, eps_true)           # Q / Q_max
        q_abs = kn * np.maximum(delta_r * np.cos(psi_c) - gap, 0.0) ** 1.5
        d_abs = np.maximum(delta_r * np.cos(psi_c) - gap, 0.0)
        h = info["h_max_m"]
        drop_partial = kn * (d_abs ** 1.5 - np.maximum(d_abs - h, 0.0) ** 1.5)   # Ashtekar 2009 Eq. 14-15
        sel = (load_static > 0.05) & np.isfinite(strength)
        ok = sel & (strength > 0)
        p_exp = float(np.polyfit(np.log(load_static[ok]), np.log(strength[ok]), 1)[0])
        s_norm = strength / np.nanmax(strength[sel])
        err_law = float(np.sqrt(np.nanmean((s_norm[sel] - load_static[sel]) ** 2)))
        dp = drop_partial / drop_partial[sel].max()
        err_partial = float(np.sqrt(np.nanmean((s_norm[sel] - dp[sel]) ** 2)))
        # (b) sidebands: reference vs physics model at the TRUE eps
        sb_ref = sidebands(x, rate, band, ff, fm)
        sb_phys = sidebands(physics_record(eps_true, cfg, rate, cfg["rpm"], 0.0), rate, band, ff, fm)
        # (c) eps the physics model needs to match the reference's mean sideband ratio, and its gap
        target = float(np.mean(sb_ref))
        i = int(np.argmin(np.abs(np.log(curve / target))))
        eps_fit = float(eps_grid[i])
        gap_fit = im.gap_for_eps(eps_fit, W, kn)
        rows.append({
            "case": case, "h_max_um": h * 1e6, "delta_r_um": delta_r * 1e6,
            "max_ball_deflection_um": float((delta_r - gap) * 1e6),
            "eps_true": eps_true, "n_passes": int(sel.sum()),
            "strength_exponent_p": p_exp,
            "shape_rms_err_vs_load_law": err_law, "shape_rms_err_vs_partial_unloading": err_partial,
            "sb_ref": list(sb_ref), "sidebands_physics_at_true_eps": list(sb_phys),
            "sb_rel_err": float(abs(np.mean(sb_phys) - target) / target),
            "lower_sideband_larger_ref": bool(sb_ref[0] > sb_ref[1]),
            "eps_fit": eps_fit, "gap_true_um": gap * 1e6,
            "gap_from_eps_fit_um": gap_fit * 1e6,
            "seconds": time.time() - t_start,
            "curves": {"psi": psi_c[sel].tolist(), "strength_norm": s_norm[sel].tolist(),
                       "load_law": load_static[sel].tolist(), "partial_law": dp[sel].tolist()},
        })
        print(f"  {case}: eps_true={eps_true:.3f} h={h*1e6:.2f}um p={p_exp:.2f} "
              f"sb_ref={sb_ref[0]:.3f}/{sb_ref[1]:.3f} sb_phys={sb_phys[0]:.3f}/{sb_phys[1]:.3f} "
              f"eps_fit={eps_fit:.3f} gap_fit={gap_fit*1e6:.2f}um ({time.time()-t_start:.0f}s)")
    # convergence: the first 21-mil case at twice the internal rate
    case = next(c for c in cfg["cases"] if c["size_mil"] == 21)
    xa, _ = ref_simulate(case, cfg, cfg["internal_rate_hz"])
    xb, _ = ref_simulate(case, cfg, cfg["convergence_rate_hz"])
    conv = float(abs(np.mean(sidebands(xa, rate, band, ff, fm)) - np.mean(sidebands(xb, rate, band, ff, fm)))
                 / np.mean(sidebands(xb, rate, band, ff, fm)))
    tol = cfg["pass"]
    for row in rows:
        row["passes"] = {
            "sidebands_agree": row["sb_rel_err"] < tol["sideband_rel_tol"],
            "gap_recovered": bool(np.isfinite(row["gap_from_eps_fit_um"]) and
                                  abs(row["gap_from_eps_fit_um"] - row["gap_true_um"]) * 1e-6 < tol["gap_abs_tol_m"]),
            "strength_exponent_is_1": abs(row["strength_exponent_p"] - 1.0) < tol["exponent_abs_tol"],
        }
    return {"cases": rows, "convergence_sideband_rel_diff": conv,
            "physics_sideband_curve": {"eps": eps_grid.tolist(), "sb_mean": curve.tolist()}}


def main():
    out = {"kinematics": kinematics(CASES["kinematics"]), "stribeck": stribeck(CASES["stribeck"]), "kurtosis": kurtosis(CASES["kurtosis"])}
    for name, res in out.items():
        print("pass" if res["passed"] else "FAIL", name)
    out["reference"] = reference(CASES["reference"])
    save_json(out, OUT)


if __name__ == "__main__":
    main()
