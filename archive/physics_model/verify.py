"""
Checks of the physics model against answers that are known without the model: closed forms, a numerical ODE
solution, rolling kinematics, Stribeck's constant. No measured data is used. From the repository folder:

    python -m archive.physics_model.verify

    timing         exact strike spacing without slip; the set slip is recovered
    housing        the closed-form response equals an ODE solution; frequency and damping are recovered from it
    causality      nothing before the first strike
    load zone      the Hertz equilibrium holds; zero clearance gives a 90 degree half-angle and Stribeck's 4.37
    preload        the closed form with eps holds for negative gaps too; a large eps removes the modulation
    envelope       lines at multiples of the fault rate; sidebands as the Fourier series of the load zone predicts
    crossing       spectrum of the finite-crossing pulse, with its notch at 1 / crossing time
    linearity      output proportional to the strike size; a repeated run is identical
    two modes      the two-mode response is the sum of the single-mode responses
"""

import numpy as np
from scipy.integrate import solve_ivp

from archive.physics_model import impulse_model as im
from archive.physics_model import tools as tl
from common.bearing import MIL, N_BALLS, rates

# Settings and limits of each check, fixed before the checks were run.
CASES = {'timing': {'rpm': 1772.0,
            'rate_hz': 48000.0,
            'duration_s': 60.0,
            'slip_set': 0.01,
            'spacing_rel_tol': 1e-09,
            'slip_rel_tol': 0.1,
            'detect_mean_rel_tol': 0.001},
 'housing': {'cases': [[3400.0, 0.05], [2600.0, 0.02], [8000.0, 0.15]],
             'ode_max_rel_err': 1e-06,
             'spectrum_rel_tol': 0.01,
             'peak_rel_tol': 0.005,
             'zeta_rel_tol': 0.02,
             'step_derivative_rel_tol': 1e-05},
 'load zone': {'loads_n': [50.0, 450.0, 2000.0],
               'gaps_m': [0.0, 2.5e-06, 1e-05],
               'k_n': 9000000000.0,
               'residual_rel_tol': 1e-09,
               'stribeck': 4.37,
               'stribeck_rel_tol': 0.01,
               'closed_form_abs_tol': 1e-09},
 'envelope': {'rpm': 1797.0,
              'rate_hz': 12000.0,
              'duration_s': 10.0,
              'f_n_hz': 3400.0,
              'zeta': 0.05,
              'psi_l_deg': 90.0,
              'outer_max_sideband': 0.02,
              'sideband_rel_tol': 0.1,
              'line_tol_bins': 1},
 'crossing': {'f_n_hz': 3400.0,
              'zeta': 0.05,
              'rate_hz': 480000.0,
              'size_mil': 21,
              'rpm': 1797.0,
              'spectrum_rel_tol': 0.02,
              'notch_max_fraction': 0.05,
              'crossing_agreement': 0.005},
 'linearity': {'linearity_abs_tol': 1e-12},
 'preload': {'load_n': 450.0,
             'gaps_m': [-5e-06, -2e-06, 0.0, 2.5e-06, 1e-05],
             'k_n': 9000000000.0,
             'closed_form_abs_tol': 1e-09,
             'two_forms_abs_tol': 1e-12,
             'large_eps': 100.0,
             'large_eps_max_modulation': 0.02,
             'sideband_eps': 2.0,
             'sideband_rel_tol': 0.1},
 'two modes': {'modes': [[2900.0, 0.04, 1.0], [3500.0, 0.06, -0.6]], 'spectrum_rel_tol': 0.01}}


def timing(cfg):
    r = rates(cfg["rpm"])
    period = 1.0 / r["fault"]["inner"]
    rng = np.random.default_rng(1)
    t0 = im.impact_times(cfg["duration_s"], period, 0.0, rng)
    spacing_err = float(np.max(np.abs(np.diff(t0) - period)) / period)
    rng = np.random.default_rng(2)
    t1 = im.impact_times(cfg["duration_s"], period, cfg["slip_set"], rng)
    iv = np.diff(t1)
    slip_hat = float(np.std(iv) / np.mean(iv))
    x, parts = im.simulate(10.0, cfg["rate_hz"], "inner", cfg["rpm"],
                           {"f_n_hz": 2600.0, "zeta": 0.05, "slip": 0.0, "psi_l": np.pi}, np.random.default_rng(3))
    det = tl.impact_statistics(x, cfg["rate_hz"], tl.resonance_band(2600.0, cfg["rate_hz"]), 1.0 / period)
    det_err = abs(det["mean_interval_s"] - period) / period
    ok = (spacing_err < cfg["spacing_rel_tol"]
          and abs(slip_hat - cfg["slip_set"]) / cfg["slip_set"] < cfg["slip_rel_tol"]
          and det_err < cfg["detect_mean_rel_tol"])
    return {"spacing_max_rel_err": spacing_err, "slip_set": cfg["slip_set"], "slip_measured": slip_hat,
            "detected_mean_interval_rel_err": det_err, "n_detected": det["n_impacts"], "passed": ok}


def kernel_spectrum_analytic(f, f_n, zeta):
    """FT of accelerance_impulse(): (H_a - 1) / omega_n with H_a = -w^2 / (w_n^2 - w^2 + 2 i zeta w_n w).

    The "- 1" is the delta(t) term the kernel drops (m = 1), so this is the exact
    expectation for the kernel, not for the full accelerance.
    """
    w = 2.0 * np.pi * np.asarray(f)
    w_n = 2.0 * np.pi * f_n
    den = w_n ** 2 - w ** 2 + 2j * zeta * w_n * w
    return -(w_n ** 2 + 2j * zeta * w_n * w) / (w_n * den)


def log_decrement_zeta(f_n, zeta):
    """zeta from successive maxima of the response (the textbook log decrement).

    Maxima of e^(-s t) sin(w_d t + phi) are exactly one damped period apart and
    their ratio is exactly e^(s T_d), so delta = ln(x_k / x_k+1) and
    zeta = delta / sqrt(4 pi^2 + delta^2), whatever zeta is.
    """
    fs = 400.0 * f_n
    w_n = 2.0 * np.pi * f_n
    t = np.arange(int(fs * 3.0 / (zeta * w_n))) / fs
    h = im.accelerance_impulse(t, f_n, zeta)
    i = np.where((h[1:-1] > h[:-2]) & (h[1:-1] >= h[2:]))[0] + 1
    i = i[i > 2][:6]
    y0, y1, y2 = h[i - 1], h[i], h[i + 1]
    peak = y1 - 0.25 * (y0 - y2) ** 2 / (y0 - 2 * y1 + y2)       # parabolic refinement
    delta = float(np.mean(np.log(peak[:-1] / peak[1:])))
    return delta / np.sqrt(4.0 * np.pi ** 2 + delta ** 2)


def housing(cfg):
    rows = []
    ok = True
    for f_n, zeta in cfg["cases"]:
        w_n = 2.0 * np.pi * f_n
        # (a) the closed form equals an ODE solution of m x'' + c x' + k x = delta(t)
        t = np.linspace(0.0, 60.0 / f_n, 6001)
        sol = solve_ivp(lambda tt, y: [y[1], -(2 * zeta * w_n * y[1] + w_n ** 2 * y[0])],
                        (0.0, t[-1]), [0.0, 1.0], t_eval=t, rtol=1e-12, atol=1e-14, method="DOP853")
        a_ode = -(2 * zeta * w_n * sol.y[1] + w_n ** 2 * sol.y[0])
        a_cf = im.accelerance_impulse(t, f_n, zeta) * w_n
        ode_err = float(np.max(np.abs(a_cf - a_ode)) / np.max(np.abs(a_ode)))
        # (b) its spectrum equals the analytic one, and peaks where that one peaks
        fs = 50.0 * f_n
        tt = np.arange(int(fs * 40.0 / (zeta * w_n))) / fs
        h = im.accelerance_impulse(tt, f_n, zeta)
        nfft = 8 * len(h)
        spec = np.abs(np.fft.rfft(h, n=nfft)) / fs
        freqs = np.fft.rfftfreq(nfft, 1.0 / fs)
        sel = (freqs > 0.3 * f_n) & (freqs < 3.0 * f_n)
        ana = np.abs(kernel_spectrum_analytic(freqs[sel], f_n, zeta))
        spec_err = float(np.max(np.abs(spec[sel] - ana)) / np.max(ana))
        f_peak = float(freqs[sel][np.argmax(spec[sel])])
        f_expected = float(freqs[sel][np.argmax(ana)])
        peak_err = abs(f_peak - f_expected) / f_expected
        # (c) zeta recovered by log decrement
        zeta_hat = log_decrement_zeta(f_n, zeta)
        zeta_err = abs(zeta_hat - zeta) / zeta
        # (d) the step response's derivative is the impulse response
        t3 = np.linspace(0.0, 10.0 / f_n, 200001)
        g = im.accelerance_step(t3, f_n, zeta)
        d_err = float(np.max(np.abs(np.gradient(g, t3)[10:-10] - a_cf_interp(t3, f_n, zeta)[10:-10])) / w_n)
        row_ok = (ode_err < cfg["ode_max_rel_err"] and spec_err < cfg["spectrum_rel_tol"]
                  and peak_err < cfg["peak_rel_tol"] and zeta_err < cfg["zeta_rel_tol"]
                  and d_err < cfg["step_derivative_rel_tol"])
        ok &= row_ok
        rows.append({"f_n_hz": f_n, "zeta": zeta, "ode_max_rel_err": ode_err,
                     "spectrum_max_rel_err": spec_err, "peak_hz": f_peak, "peak_expected_hz": f_expected,
                     "peak_rel_err": peak_err, "zeta_measured": zeta_hat, "zeta_rel_err": zeta_err,
                     "step_derivative_rel_err": d_err, "passed": row_ok})
    return {"cases": rows, "passed": ok}


def a_cf_interp(t, f_n, zeta):
    return im.accelerance_impulse(t, f_n, zeta) * 2.0 * np.pi * f_n


def causality():
    rate = 48000.0
    x, parts = im.simulate(1.0, rate, "outer", 1772.0, {"f_n_hz": 2600.0, "zeta": 0.05, "slip": 0.01},
                           np.random.default_rng(4))
    t_first = parts["times_s"][0]
    before = x[: int(np.ceil(t_first * rate))]
    after = x[int(np.ceil(t_first * rate)): int(np.ceil(t_first * rate)) + 20]
    ok = bool(np.all(before == 0.0) and np.any(after != 0.0))
    return {"first_impact_s": float(t_first), "samples_before": len(before),
            "max_abs_before": float(np.max(np.abs(before))) if len(before) else 0.0, "passed": ok}


def load_zone(cfg):
    rows = []
    ok = True
    for w in cfg["loads_n"]:
        for gap in cfg["gaps_m"]:
            delta = im.solve_equilibrium(w, gap, cfg["k_n"])
            psi = 2.0 * np.pi * np.arange(N_BALLS) / N_BALLS
            q = im.ball_loads(delta, gap, cfg["k_n"], psi)
            resid = abs(np.sum(q * np.cos(psi)) - w) / w
            psi_l = float(np.arccos(gap / delta))
            grid = np.linspace(-np.pi, np.pi, 2001)
            q_grid = im.ball_loads(delta, gap, cfg["k_n"], grid)
            closed = im.load_factor(grid, psi_l)
            cf_err = float(np.max(np.abs(q_grid / q_grid.max() - closed)))
            row = {"W_n": w, "gap_m": gap, "delta_r_m": delta, "psi_l_deg": float(np.degrees(psi_l)),
                   "equilibrium_rel_residual": float(resid), "closed_form_max_abs_err": cf_err}
            row_ok = resid < cfg["residual_rel_tol"] and cf_err < cfg["closed_form_abs_tol"]
            if gap == 0.0:
                exact = N_BALLS / np.sum(np.clip(np.cos(psi), 0, None) ** 2.5)
                ratio = float(q.max() * N_BALLS / w)
                row.update({"Qmax_Z_over_W": ratio, "exact_Z_over_sum_cos2.5": float(exact),
                            "psi_l_is_90deg": abs(np.degrees(psi_l) - 90.0) < 1e-6,
                            "vs_stribeck_rel": abs(ratio - cfg["stribeck"]) / cfg["stribeck"]})
                row_ok &= (abs(ratio - exact) / exact < 1e-9 and row["psi_l_is_90deg"]
                           and row["vs_stribeck_rel"] < cfg["stribeck_rel_tol"])
            row["passed"] = bool(row_ok)
            ok &= row_ok
            rows.append(row)
    # physical monotonicity: wider load zone with more load, narrower with more gap
    pl = [[r["psi_l_deg"] for r in rows if r["gap_m"] == g] for g in cfg["gaps_m"]]
    mono_w = all(np.all(np.diff(p) >= -1e-9) for p in pl)
    mono_g = all(np.all(np.diff([r["psi_l_deg"] for r in rows if r["W_n"] == w]) <= 1e-9)
                 for w in cfg["loads_n"])
    return {"cases": rows, "monotone_in_load": bool(mono_w), "monotone_in_gap": bool(mono_g),
            "passed": bool(ok and mono_w and mono_g)}


def envelope_pulse_spectrum(f_n, zeta, rate, band, freqs):
    """|P(f)|: spectrum of the envelope of ONE isolated impact, processed exactly as
    the envelope spectrum processes a record (band-pass, Hilbert, magnitude)."""
    n = int(4.0 * rate)
    x = np.zeros(n)
    t0 = 1.0
    i0 = int(np.ceil(t0 * rate))
    tau = (np.arange(n - i0)) / rate + (i0 / rate - t0)
    x[i0:] = im.accelerance_impulse(tau, f_n, zeta)
    env = tl.envelope(x, rate, band)
    spec = np.abs(np.fft.rfft(env))
    f = np.fft.rfftfreq(n, 1.0 / rate)
    return np.interp(freqs, f, spec)


def fourier_coefficients(psi_l, m_max=3):
    """|c_m| of L(psi) over one revolution, m = 0..m_max."""
    psi = np.linspace(-np.pi, np.pi, 1 << 16, endpoint=False)
    lv = im.load_factor(psi, psi_l)
    c = np.fft.fft(lv) / len(lv)
    return np.abs(c[: m_max + 1])


def envelope(cfg):
    rate = cfg["rate_hz"]
    band = tl.resonance_band(cfg["f_n_hz"], rate)
    r = rates(cfg["rpm"])
    psi_l = np.radians(cfg["psi_l_deg"])
    out = {}
    ok = True
    for ft in ("outer", "inner", "ball"):
        x, parts = im.simulate(cfg["duration_s"], rate, ft, cfg["rpm"],
                               {"f_n_hz": cfg["f_n_hz"], "zeta": cfg["zeta"], "slip": 0.0,
                                "psi_l": psi_l}, np.random.default_rng(5))
        f, s = tl.envelope_spectrum(x, rate, band)
        df = f[1] - f[0]
        ff = r["fault"][ft]
        line_err = []
        for k in (1, 2, 3):
            near = np.abs(f - k * ff) <= 3 * df
            f_pk = f[near][np.argmax(s[near])]
            line_err.append(float(abs(f_pk - k * ff) / df))
        lines_ok = all(e <= cfg["line_tol_bins"] for e in line_err)
        carrier = tl.line_amplitude(f, s, ff)
        fm = r["f_shaft"] if ft == "outer" else r["modulation"][ft]
        sb = [tl.line_amplitude(f, s, ff - fm) / carrier, tl.line_amplitude(f, s, ff + fm) / carrier]
        row = {"line_offsets_bins": line_err, "lines_ok": lines_ok, "sideband_ratios": sb}
        if ft == "outer":
            row_ok = lines_ok and max(sb) < cfg["outer_max_sideband"]
        else:
            c = fourier_coefficients(psi_l)
            p = envelope_pulse_spectrum(cfg["f_n_hz"], cfg["zeta"], rate, band, np.array([ff - fm, ff, ff + fm]))
            pred = [c[1] / c[0] * p[0] / p[1], c[1] / c[0] * p[2] / p[1]]
            err = [abs(a - b) / b for a, b in zip(sb, pred)]
            row.update({"predicted_ratios": pred, "rel_errors": err, "c1_over_c0": float(c[1] / c[0])})
            row_ok = lines_ok and max(err) < cfg["sideband_rel_tol"]
        row["passed"] = bool(row_ok)
        ok &= row_ok
        out[ft] = row
    out["passed"] = bool(ok)
    return out


def crossing(cfg):
    rate = cfg["rate_hz"]
    size = cfg["size_mil"] * MIL
    taus = {ft: im.crossing_time(ft, size, cfg["rpm"]) for ft in ("outer", "inner", "ball")}
    spread = (max(taus.values()) - min(taus.values())) / np.mean(list(taus.values()))
    tau = taus["outer"]
    n = int(rate * 0.2)
    t = np.arange(n) / rate
    k_rect = im.pulse_response(t, cfg["f_n_hz"], cfg["zeta"], "rect", tau)
    spec = np.fft.rfft(k_rect) / rate
    f = np.fft.rfftfreq(n, 1.0 / rate)
    w_n = 2 * np.pi * cfg["f_n_hz"]
    s = 2j * np.pi * f
    analytic = s / (s ** 2 + 2 * cfg["zeta"] * w_n * s + w_n ** 2) * (np.exp(-s * tau) - 1.0)
    sel = (f > 0.5 * cfg["f_n_hz"]) & (f < 1.5 * cfg["f_n_hz"])
    rel = np.abs(np.abs(spec[sel]) - np.abs(analytic[sel])) / np.max(np.abs(analytic[sel]))
    notch_f = 1.0 / tau
    near = np.abs(f - notch_f) <= (f[1] - f[0])
    notch_frac = float(np.min(np.abs(spec[near])) / np.max(np.abs(spec[sel])))
    ok = (float(np.max(rel)) < cfg["spectrum_rel_tol"] and notch_frac < cfg["notch_max_fraction"]
          and spread < cfg["crossing_agreement"])
    return {"crossing_times_s": taus, "crossing_spread_rel": float(spread), "tau_d_s": tau,
            "notch_hz": notch_f, "notch_fraction": notch_frac,
            "spectrum_max_rel_err": float(np.max(rel)), "passed": bool(ok)}


def linearity(cfg):
    rate = 12000.0
    bg = np.random.default_rng(6).standard_normal(int(rate))
    p = {"f_n_hz": 3400.0, "zeta": 0.05, "slip": 0.01, "psi_l": 1.2}
    x1, _ = im.simulate(1.0, rate, "inner", 1797.0, {**p, "A": 1.0}, np.random.default_rng(7), bg)
    x2, _ = im.simulate(1.0, rate, "inner", 1797.0, {**p, "A": 2.0}, np.random.default_rng(7), bg)
    x1b, _ = im.simulate(1.0, rate, "inner", 1797.0, {**p, "A": 1.0}, np.random.default_rng(7), bg)
    lin = float(np.max(np.abs((x2 - bg) - 2.0 * (x1 - bg))))
    same = bool(np.array_equal(x1, x1b))
    return {"linearity_max_abs": lin, "bit_identical_repeat": same,
            "passed": bool(lin < cfg["linearity_abs_tol"] and same)}


def preload(cfg):
    psi = np.linspace(-np.pi, np.pi, 2001)
    rows, ok = [], True
    for gap in cfg["gaps_m"]:
        delta = im.solve_equilibrium(cfg["load_n"], gap, cfg["k_n"])
        q = im.ball_loads(delta, gap, cfg["k_n"], psi)
        eps = 0.5 * (1.0 - gap / delta)
        err = float(np.max(np.abs(q / q.max() - im.load_factor_eps(psi, eps))))
        rows.append({"gap_m": gap, "delta_r_m": delta, "eps": eps, "closed_form_max_abs_err": err})
        ok &= err < cfg["closed_form_abs_tol"]
    forms = max(float(np.max(np.abs(im.load_factor_eps(psi, (1 - np.cos(pl)) / 2) - im.load_factor(psi, pl))))
              for pl in np.radians([20.0, 60.0, 90.0, 140.0, 180.0]))
    ok &= forms < cfg["two_forms_abs_tol"]
    big = float(1.0 - np.min(im.load_factor_eps(psi, cfg["large_eps"])))
    ok &= big < cfg["large_eps_max_modulation"]
    # sideband prediction in the preloaded regime (as in envelope())
    rate, rpm, f_n, zeta = 12000.0, 1797.0, 3400.0, 0.05
    band = tl.resonance_band(f_n, rate)
    r = rates(rpm)
    x, _ = im.simulate(10.0, rate, "inner", rpm, {"f_n_hz": f_n, "zeta": zeta, "slip": 0.0,
                                                    "eps": cfg["sideband_eps"]}, np.random.default_rng(5))
    f, s = tl.envelope_spectrum(x, rate, band)
    ff, fm = r["fault"]["inner"], r["f_shaft"]
    carrier = tl.line_amplitude(f, s, ff)
    meas = [tl.line_amplitude(f, s, ff - fm) / carrier, tl.line_amplitude(f, s, ff + fm) / carrier]
    grid = np.linspace(-np.pi, np.pi, 1 << 16, endpoint=False)
    c = np.abs(np.fft.fft(im.load_factor_eps(grid, cfg["sideband_eps"])) / len(grid))
    p = envelope_pulse_spectrum(f_n, zeta, rate, band, np.array([ff - fm, ff, ff + fm]))
    pred = [c[1] / c[0] * p[0] / p[1], c[1] / c[0] * p[2] / p[1]]
    sb_err = [abs(a - b) / b for a, b in zip(meas, pred)]
    ok &= max(sb_err) < cfg["sideband_rel_tol"]
    return {"equilibrium_cases": rows, "two_forms_max_abs_diff": forms, "large_eps_modulation": big,
            "sideband_measured": meas, "sideband_predicted": pred, "sideband_rel_err": sb_err,
            "passed": bool(ok)}


def two_modes(cfg):
    rate = 480000.0
    modes = [tuple(m) for m in cfg["modes"]]
    t = np.arange(int(0.2 * rate)) / rate
    times = np.array([0.0])
    one = sum(w * im.render(times, np.array([1.0]), len(t), rate, f, z) for f, z, w in modes)
    x, _ = im.simulate(0.2, rate, "outer", 1797.0, {"modes": modes, "slip": 0.0}, np.random.default_rng(1))
    # (a) the rendered two-mode response's spectrum equals the analytic modal sum
    spec = np.fft.rfft(one) / rate
    f = np.fft.rfftfreq(len(one), 1.0 / rate)
    sel = (f > 1500) & (f < 6000)
    ana = sum(w * kernel_spectrum_analytic(f[sel], fr, zr) for fr, zr, w in modes)
    rel = float(np.max(np.abs(np.abs(spec[sel]) - np.abs(ana))) / np.max(np.abs(ana)))
    # (b) simulate() with modes = sum of single-mode simulate() calls (same draws)
    xs = [w * im.simulate(0.2, rate, "outer", 1797.0, {"f_n_hz": fr, "zeta": zr, "slip": 0.0},
                          np.random.default_rng(1))[0] for fr, zr, w in modes]
    lin = float(np.max(np.abs(x - sum(xs))))
    return {"spectrum_max_rel_err": rel, "superposition_max_abs_diff": lin,
            "passed": bool(rel < cfg["spectrum_rel_tol"] and lin < 1e-12)}


def main():
    checks = {"timing": timing, "housing": housing, "load zone": load_zone, "preload": preload, "envelope": envelope,
              "crossing": crossing, "linearity": linearity, "two modes": two_modes}
    passed = {"causality": causality()["passed"]}
    passed.update({name: check(CASES[name])["passed"] for name, check in checks.items()})
    for name, ok in passed.items():
        print(f"{'pass' if ok else 'FAIL'}  {name}")
    if not all(passed.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
