"""
Fitting the physics model to a real CWRU record by least squares. From the repository folder:

    python -m archive.physics_model.calibrate --classes IR007 --seeds 0      one record
    python -m archive.physics_model.calibrate                                all nine, five starts each (slow)

1. What is known is fixed, what can be measured is measured; only the rest is fitted.
     fixed     geometry, speed of the record, fault type
     measured  resonance band, actual fault rate (position of the envelope lines), background, and which
               frequency bands the fault dominates
     fitted    path: f_n, zeta (and f_n2, zeta2, w2 with two modes); source: A, eps (inner race, ball), slip
2. There are more targets than parameters. Each is scaled by the standard error of the difference of segment means
   plus an allowance for model error.
3. Several starts; the Jacobian at the solution shows how well each parameter is determined.
4. Quantities that were not fitted serve as the check.
5. A second path mode is kept only if it lowers the median chi2 by more than 3 ln(number of targets).

Targets, per 1-s segment and averaged over segments:
    rms, kurtosis            energy and impulsiveness
    env1, env2, env3         envelope lines at 1, 2, 3 x the fault rate
    sb_minus, sb_plus        first load-zone sidebands over the carrier (inner race, ball)
    band_centroid            power centroid in the resonance band
    logbp_<f>                log10 power of each one-third-octave band that the fault dominates
Not fitted: rms frequency, band fraction, seven features of Farhat et al. (2021) Table 2, env4, env5, outer-race
sidebands, and the dB error of the whole spectrum.

Results of the five-start run are in results/calibration.json.
"""

import argparse
import os

import numpy as np
from scipy.optimize import least_squares

from archive.physics_model import impulse_model as im
from archive.physics_model import tools as tl
from common import cwru
from common.bearing import MIL
from common.files import load_json, save_json

FIT = {"n_segments_sim": 5, "n_segments_eval": 10, "kappa": 0.05, "kappa_log": 0.1,
       "f_n_range": [0.6, 1.5], "f_n2_range_hz": [300.0, 1.0e9], "zeta_range": [0.003, 0.3],
       "A_range": [1e-4, 1e3], "eps_range": [0.05, 100.0], "w2_range": [-3.0, 3.0],
       "slip_range": [0.001, 0.08], "start_spread": 0.15, "eps_start_spread": 1.0,
       "diff_step": 1e-4, "max_nfev": 200, "tol": 1e-8, "psd_nperseg": 512}
SEARCH_BAND, EXCESS_NPERSEG = (500.0, 5500.0), 128
SEGMENT_S = 1.0
CORE_TARGETS = ["rms", "kurtosis", "env1", "env2", "env3", "band_centroid"]
SIDEBAND_TARGETS = ["sb_minus", "sb_plus"]
HELD_OUT_FARHAT = ["Peak", "CF", "SK", "MF", "FC", "Stdf", "PE"]
LOG_PARAMS = {"f_n_hz", "zeta", "A", "slip", "eps", "f_n2_hz", "zeta2"}


# ---------------------------------------------------------------------------
# Frequency bands
# ---------------------------------------------------------------------------

def third_octave_bands(rate_hz, f_lo=500.0, top_fraction=0.45):
    """One-third-octave bands (centres 1000 * 2^(k/3) Hz) between f_lo and top_fraction * rate."""
    centres = 1000.0 * 2.0 ** (np.arange(-12, 30) / 3.0)
    lo, hi = centres * 2 ** (-1 / 6), centres * 2 ** (1 / 6)
    keep = (centres >= f_lo) & (hi <= top_fraction * rate_hz)
    return [(float(c), float(a), float(b)) for c, a, b in zip(centres[keep], lo[keep], hi[keep])]


def welch_nperseg(rate_hz):
    return int(2 ** round(np.log2(rate_hz / 50.0)))           # ~50 Hz resolution


def band_powers(x, rate_hz, bands):
    f, p = tl.welch_psd(x, rate_hz, welch_nperseg(rate_hz))
    return np.array([np.mean(p[(f >= a) & (f < b)]) for _, a, b in bands])


# ---------------------------------------------------------------------------
# Record description: what is fixed or measured before any fitting
# ---------------------------------------------------------------------------

def measure_fault_rate(x, rate_hz, band_hz, f_kin_hz, search=0.03, n_harmonics=3):
    """Actual fault rate: the scale s in [1-search, 1+search] maximising the summed
    envelope-spectrum amplitude at s * k * f_kin, k = 1..n_harmonics.

    Real bearings slip, so the true rate is usually 1-2 % below the kinematic
    value (Randall & Antoni 2011). Using several harmonics
    makes the estimate robust when the first line is weak.
    """
    f, s = tl.envelope_spectrum(x, rate_hz, band_hz)          # full length: fine bins
    df = f[1] - f[0]
    scales = np.arange(1.0 - search, 1.0 + search + 1e-12, max(df / (n_harmonics * f_kin_hz) / 2, 2e-5))
    score = [sum(np.interp(sc * k * f_kin_hz, f, s) for k in range(1, n_harmonics + 1)) for sc in scales]
    best = float(scales[int(np.argmax(score))])
    return best * f_kin_hz, best


def second_mode_guess(x_fault, x_healthy, rate_hz, search_band_hz, f1_hz, exclusion=0.2):
    """Start value for a second path mode: the largest local maximum of the
    fault-excess PSD (~50 Hz resolution) at least `exclusion` x f1 away from f1."""
    f, p = tl.welch_psd(x_fault, rate_hz, welch_nperseg(rate_hz))
    _, q = tl.welch_psd(x_healthy, rate_hz, welch_nperseg(rate_hz))
    e = np.convolve(p - q, np.ones(5) / 5.0, mode="same")
    lo, hi = search_band_hz
    cand = [i for i in range(1, len(f) - 1)
            if lo <= f[i] <= hi and e[i] > e[i - 1] and e[i] >= e[i + 1]
            and abs(f[i] - f1_hz) > exclusion * f1_hz and e[i] > 0]
    if not cand:
        return float(1.25 * f1_hz)
    return float(f[max(cand, key=lambda i: e[i])])


def describe_record(record, healthy, search_band_hz, nperseg, min_band_ratio=2.0,
                    max_band_drop_db=20.0):
    """Everything fixed or measured about a record before fitting.

    Fitted band powers: a one-third-octave band is fitted only if (a) the real
    record has at least min_band_ratio x the healthy record's power there (the
    fault dominates) and (b) its fault-excess power is within max_band_drop_db of
    the strongest excess band (it belongs to the fault-excited resonance region the
    path model describes). Content outside is not fitted; it shows in the held-out
    spectrum-shape error.
    """
    x, rate = record["signal"], record["rate_hz"]
    r = im.rates(record["rpm"])
    ft = record["fault_type"]
    peak, _ = tl.excess_peak(x, healthy, rate, search_band_hz, nperseg)
    band = tl.resonance_band(peak["f_n_hz"], rate)
    f_kin = r["fault"][ft]
    f_meas, scale = measure_fault_rate(x, rate, band, f_kin)
    f_mod = r["modulation"][ft] if ft != "outer" else r["f_shaft"]
    bands = third_octave_bands(rate)
    p_real, p_healthy = band_powers(x, rate, bands), band_powers(healthy, rate, bands)
    ratio = p_real / p_healthy
    excess = p_real - p_healthy
    floor = np.max(excess) * 10.0 ** (-max_band_drop_db / 10.0)
    fit_bands = [i for i in range(len(bands)) if ratio[i] >= min_band_ratio and excess[i] >= floor]
    return {"name": record["name"], "fault_type": ft, "rpm": record["rpm"], "rate_hz": rate,
            "size_mil": record["size_mil"], "excess_peak": peak, "band_hz": band,
            "f_fault_kinematic_hz": f_kin, "f_fault_measured_hz": f_meas,
            "rate_ratio_measured_over_kinematic": scale, "f_mod_hz": f_mod, "rates": r,
            "third_octave_bands": bands, "band_power_ratio_to_healthy": ratio.tolist(),
            "fit_bands": fit_bands,
            "second_mode_guess_hz": second_mode_guess(x, healthy, rate, search_band_hz, peak["f_n_hz"])}


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

def band_name(desc, i):
    return f"logbp_{desc['third_octave_bands'][i][0]:.0f}"


def segment_targets(seg, desc):
    """All fitted and held-out quantities of one segment."""
    rate = desc["rate_hz"]
    d = seg - seg.mean()
    out = {"rms": tl.rms(d), "kurtosis": tl.kurtosis(d), "rmsf": tl.rms_frequency(d, rate)}
    f, s = tl.envelope_spectrum(d, rate, desc["band_hz"])
    ff, fm = desc["f_fault_measured_hz"], desc["f_mod_hz"]
    for k in range(1, 6):
        out[f"env{k}"] = tl.line_amplitude(f, s, k * ff, tl.tolerance_for(k * ff))
    carrier = out["env1"]
    out["sb_minus"] = tl.line_amplitude(f, s, ff - fm, tl.tolerance_for(ff - fm)) / max(carrier, 1e-30)
    out["sb_plus"] = tl.line_amplitude(f, s, ff + fm, tl.tolerance_for(ff + fm)) / max(carrier, 1e-30)
    out["band_fraction"] = tl.rms(tl.bandpass(d, rate, desc["band_hz"])) / out["rms"]
    fw, pw = tl.welch_psd(d, rate, welch_nperseg(rate))
    inb = (fw >= desc["band_hz"][0]) & (fw <= desc["band_hz"][1])
    out["band_centroid"] = float(np.sum(fw[inb] * pw[inb]) / np.sum(pw[inb]))
    for i, (_, a, b) in enumerate(desc["third_octave_bands"]):
        out[band_name(desc, i)] = float(np.log10(np.mean(pw[(fw >= a) & (fw < b)])))
    out.update({f"farhat_{k}": v for k, v in tl.farhat_features(d, rate).items()})
    return out


def targets_over_segments(x, desc):
    segs = tl.segments(np.asarray(x, dtype=float), desc["rate_hz"], SEGMENT_S)
    rows = [segment_targets(s, desc) for s in segs]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def fit_target_names(desc):
    names = list(CORE_TARGETS)
    if desc["fault_type"] in ("inner", "ball"):
        names += SIDEBAND_TARGETS
    names += [band_name(desc, i) for i in desc["fit_bands"]]
    return names


def target_scales(real_table, names, cfg, n_sim):
    """The uncertainty of (simulated mean - real mean) for each target.

        linear targets:   sigma^2 = s^2 (1/n_sim + 1/n_real) + (kappa |m|)^2
        log band powers:  sigma^2 = s^2 (1/n_sim + 1/n_real) + kappa_log^2

    s is the spread over the real record's 1-s segments, so the first term is
    the standard error of a difference of two segment means. The second is a
    stated model-discrepancy allowance (chosen before fitting): 5 % for linear targets,
    0.1 decades (1 dB) for band powers. A fit consistent with the data then has
    chi2 of about the number of targets.
    """
    out = {}
    for n in names:
        v = np.asarray(real_table[n])
        allowance = cfg["kappa_log"] if n.startswith("logbp_") else cfg["kappa"] * abs(np.mean(v))
        out[n] = float(np.sqrt(np.var(v, ddof=1) * (1.0 / n_sim + 1.0 / len(v)) + allowance ** 2))
    return out


def psd_shape_error_db(x_sim, x_real, rate_hz, nperseg, f_lo=100.0, f_hi_fraction=0.45):
    """RMS difference [dB] between Welch PSDs over [f_lo, f_hi_fraction * rate]."""
    f, p_sim = tl.welch_psd(x_sim, rate_hz, nperseg)
    _, p_real = tl.welch_psd(x_real, rate_hz, nperseg)
    sel = (f >= f_lo) & (f <= f_hi_fraction * rate_hz)
    return float(np.sqrt(np.mean((10.0 * np.log10(p_sim[sel] / p_real[sel])) ** 2)))


# ---------------------------------------------------------------------------
# The model run behind every evaluation
# ---------------------------------------------------------------------------

def model_params(theta, desc, pulse="impulse", size_m=None):
    """Turn a fitted theta into impulse_model parameters."""
    p = {"A": theta["A"], "slip": theta["slip"],
         "period_scale": 1.0 / desc["rate_ratio_measured_over_kinematic"],
         "pulse": pulse, "size_m": size_m, "amp_scatter": theta.get("amp_scatter", 0.0),
         "f_n_hz": theta["f_n_hz"], "zeta": theta["zeta"]}
    if "eps" in theta:
        p["eps"] = theta["eps"]
    elif "psi_l" in theta:
        p["psi_l"] = theta["psi_l"]
    if "f_n2_hz" in theta:
        p["modes"] = [(theta["f_n_hz"], theta["zeta"], 1.0),
                      (theta["f_n2_hz"], theta["zeta2"], theta["w2"])]
    return p


def simulate_segments(theta, desc, healthy, n_segments, seed, pulse="impulse", size_m=None):
    """n_segments independent 1-s records with common random numbers for `seed`.

    Each segment draws its own background offset in the healthy record and its
    own impact phase and slip sequence, from numpy Generators seeded by
    (seed, segment). The same theta and seed reproduce the record exactly, so
    finite-difference Jacobians are smooth.
    """
    rate = desc["rate_hz"]
    n = int(round(SEGMENT_S * rate))
    params = model_params(theta, desc, pulse, size_m)
    h = np.asarray(healthy, dtype=float)
    h = h - h.mean()
    segs = []
    for j in range(n_segments):
        rng = np.random.default_rng([seed, j])
        off = int(rng.integers(0, len(h) - n))
        x, _ = im.simulate(SEGMENT_S, rate, desc["fault_type"], desc["rpm"], params, rng,
                           background=h[off:off + n])
        segs.append(x)
    return np.concatenate(segs)


# ---------------------------------------------------------------------------
# Parameters and the fit
# ---------------------------------------------------------------------------

def free_names(desc, n_modes=1):
    names = ["f_n_hz", "zeta", "A", "slip"]
    if desc["fault_type"] in ("inner", "ball"):
        names.insert(3, "eps")
    if n_modes == 2:
        names += ["f_n2_hz", "zeta2", "w2"]
    return names


def to_u(theta, names):
    return np.array([np.log(theta[n]) if n in LOG_PARAMS else theta[n] for n in names])


def from_u(u, names, fixed=None):
    theta = dict(fixed or {})
    for v, n in zip(u, names):
        theta[n] = float(np.exp(v)) if n in LOG_PARAMS else float(v)
    return theta


def bounds_u(desc, cfg, n_modes=1):
    names = free_names(desc, n_modes)
    f0 = desc["excess_peak"]["f_n_hz"]
    top = 0.45 * desc["rate_hz"]
    lo = {"f_n_hz": f0 * cfg["f_n_range"][0], "zeta": cfg["zeta_range"][0], "A": cfg["A_range"][0],
          "eps": cfg["eps_range"][0], "slip": cfg["slip_range"][0],
          "f_n2_hz": cfg["f_n2_range_hz"][0], "zeta2": cfg["zeta_range"][0], "w2": cfg["w2_range"][0]}
    hi = {"f_n_hz": min(f0 * cfg["f_n_range"][1], top), "zeta": cfg["zeta_range"][1], "A": cfg["A_range"][1],
          "eps": cfg["eps_range"][1], "slip": cfg["slip_range"][1],
          "f_n2_hz": min(cfg["f_n2_range_hz"][1], top), "zeta2": cfg["zeta_range"][1], "w2": cfg["w2_range"][1]}
    return to_u(lo, names), to_u(hi, names)


def initial_theta(desc, real_table, healthy, cfg, seed, n_modes=1, pulse="impulse", size_m=None):
    """Start values from direct measurement, perturbed per seed (seed 0 unperturbed)."""
    peak = desc["excess_peak"]
    theta = {"f_n_hz": peak["f_n_hz"], "zeta": float(np.clip(peak["zeta_from_width"], 0.01, 0.15)),
             "A": 1.0, "slip": 0.01}
    if desc["fault_type"] in ("inner", "ball"):
        theta["eps"] = 0.5
    if n_modes == 2:
        theta.update({"f_n2_hz": desc["second_mode_guess_hz"], "zeta2": 0.05, "w2": 0.5})
    unit = simulate_segments(theta, desc, np.zeros_like(healthy), 2, seed=10_000 + seed,
                             pulse=pulse, size_m=size_m)
    h = np.asarray(healthy, dtype=float)
    need = np.sqrt(max(np.mean(real_table["rms"]) ** 2 - tl.rms(h) ** 2,
                       (0.1 * np.mean(real_table["rms"])) ** 2))
    theta["A"] = need / tl.rms(unit)
    if seed > 0:
        rng = np.random.default_rng([99, seed])
        for n in ("f_n_hz", "zeta", "A", "slip", "f_n2_hz", "zeta2"):
            if n in theta:
                theta[n] *= float(np.exp(cfg["start_spread"] * rng.standard_normal()))
        if "eps" in theta:
            theta["eps"] *= float(np.exp(cfg["eps_start_spread"] * rng.standard_normal()))
        if "w2" in theta:
            theta["w2"] += 0.3 * rng.standard_normal()
    lo, hi = bounds_u(desc, cfg, n_modes)
    names = free_names(desc, n_modes)
    u = np.clip(to_u(theta, names), lo + 1e-6, hi - 1e-6)
    return from_u(u, names)


def fit(desc, real_x, healthy, cfg, seed, n_modes=1, pulse="impulse", size_m=None):
    """One multi-start member: least squares from a seed-specific start."""
    real_table = targets_over_segments(real_x, desc)
    names_t = fit_target_names(desc)
    scales = target_scales(real_table, names_t, cfg, cfg["n_segments_sim"])
    real_mean = {n: float(np.mean(real_table[n])) for n in real_table}
    names_p = free_names(desc, n_modes)
    lo, hi = bounds_u(desc, cfg, n_modes)
    theta0 = initial_theta(desc, real_table, healthy, cfg, seed, n_modes, pulse, size_m)

    def residual(u):
        theta = from_u(u, names_p)
        x = simulate_segments(theta, desc, healthy, cfg["n_segments_sim"], seed, pulse, size_m)
        table = targets_over_segments(x, desc)
        return np.array([(np.mean(table[n]) - real_mean[n]) / scales[n] for n in names_t])

    res = least_squares(residual, to_u(theta0, names_p), bounds=(lo, hi), method="trf",
                        x_scale="jac", diff_step=cfg["diff_step"], max_nfev=cfg["max_nfev"],
                        ftol=cfg["tol"], xtol=cfg["tol"], gtol=cfg["tol"])
    theta = from_u(res.x, names_p)
    sv = np.linalg.svd(res.jac, compute_uv=False)
    try:  # approximate 1-sigma of each fitted quantity (log quantities: relative)
        cov = np.linalg.inv(res.jac.T @ res.jac)
        u_std = dict(zip(names_p, np.sqrt(np.clip(np.diag(cov), 0, None)).tolist()))
    except np.linalg.LinAlgError:
        u_std = {n: float("inf") for n in names_p}
    return {"seed": seed, "n_modes": n_modes, "pulse": pulse, "theta0": theta0, "theta": theta,
            "cost": float(res.cost), "chi2": float(2.0 * res.cost), "n_targets": len(names_t),
            "residuals": dict(zip(names_t, res.fun.tolist())),
            "status": int(res.status), "nfev": int(res.nfev),
            "jacobian_singular_values": sv.tolist(),
            "jacobian_condition": float(sv[0] / sv[-1]) if sv[-1] > 0 else float("inf"),
            "param_std_u": u_std, "param_names": names_p, "target_names": names_t,
            "target_scales": scales}


def evaluate(x_sim, real_x, desc, cfg):
    """Compare a simulated record with the real one on fitted AND held-out quantities."""
    t_sim = targets_over_segments(x_sim, desc)
    t_real = targets_over_segments(real_x, desc)
    names_t = fit_target_names(desc)
    n_sim = len(tl.segments(np.asarray(x_sim), desc["rate_hz"], SEGMENT_S))
    scales = target_scales(t_real, names_t, cfg, n_sim)
    fitted = {n: {"sim": float(np.mean(t_sim[n])), "real": float(np.mean(t_real[n])),
                  "z": float((np.mean(t_sim[n]) - np.mean(t_real[n])) / scales[n])} for n in names_t}
    held_names = ["rmsf", "band_fraction"] + [f"farhat_{k}" for k in HELD_OUT_FARHAT] + ["env4", "env5"]
    if desc["fault_type"] == "outer":
        held_names += SIDEBAND_TARGETS
    held = {}
    for n in held_names:
        s, r = float(np.mean(t_sim[n])), float(np.mean(t_real[n]))
        held[n] = {"sim": s, "real": r, "rel_error": abs(s - r) / max(abs(r), 1e-30)}
    rel = [v["rel_error"] for k, v in held.items()
           if (k.startswith("farhat_") and k != "farhat_SK") or k == "rmsf"]
    return {"fitted": fitted, "chi2": float(sum(v["z"] ** 2 for v in fitted.values())),
            "n_targets": len(names_t), "held_out": held,
            "held_out_median_rel_error": float(np.median(rel)),
            "psd_shape_error_db": psd_shape_error_db(x_sim, real_x, desc["rate_hz"], cfg["psd_nperseg"])}


# ---------------------------------------------------------------------------
# Running it
# ---------------------------------------------------------------------------

def record(name):
    """One CWRU record of the ten classes as the dict that describe_record() expects."""
    c = next(c for c in cwru.CLASSES if c["name"] == name)
    signal, rpm = cwru.load_class(c)
    return {"name": name, "signal": signal, "rpm": rpm, "rate_hz": cwru.RATE_HZ, "fault_type": c["fault_type"],
            "size_mil": c["size_mil"]}


def fit_and_check(rec, healthy, desc, seeds, n_modes, pulse="impulse"):
    """Fits from several starts; each is checked on fresh random draws."""
    size_m = rec["size_mil"] * MIL
    out = []
    for seed in seeds:
        res = fit(desc, rec["signal"], healthy, FIT, seed, n_modes=n_modes, pulse=pulse, size_m=size_m)
        x = simulate_segments(res["theta"], desc, healthy, FIT["n_segments_eval"], 1000 + seed, pulse, size_m)
        res["evaluation"] = evaluate(x, rec["signal"], desc, FIT)
        print(f"  {rec['name']} {n_modes} mode(s) start {seed}: chi2 {res['chi2']:.1f} on {res['n_targets']} targets, "
              f"not-fitted features off by {100 * res['evaluation']['held_out_median_rel_error']:.1f} % (median)",
              flush=True)
        out.append(res)
    return out


def choose_modes(one, two):
    c1, c2 = (float(np.median([f["chi2"] for f in fits])) for fits in (one, two))
    limit = 3 * np.log(one[0]["n_targets"])
    return {"median_chi2_one_mode": c1, "median_chi2_two_modes": c2, "needed_improvement": float(limit),
            "chosen": 2 if c1 - c2 > limit else 1}


def main():
    faults = [c["name"] for c in cwru.CLASSES if c["fault_type"] != "normal"]
    parser = argparse.ArgumentParser()
    parser.add_argument("--classes", nargs="+", choices=faults, default=faults)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                                                      "my_calibration.json"))
    args = parser.parse_args()
    healthy = record("normal")["signal"]
    results = load_json(args.out, {})
    for name in args.classes:
        rec = record(name)
        desc = describe_record(rec, healthy, SEARCH_BAND, EXCESS_NPERSEG)
        one = fit_and_check(rec, healthy, desc, args.seeds, 1)
        two = fit_and_check(rec, healthy, desc, args.seeds, 2)
        modes = choose_modes(one, two)
        print(f"  {name}: {modes['chosen']} mode(s) kept")
        results[name] = {"description": desc, "modes": modes, "one_mode": one, "two_modes": two}
        save_json(results, args.out)


if __name__ == "__main__":
    main()
