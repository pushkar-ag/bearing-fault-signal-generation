"""
How close is a set of generated windows G to a set of real windows R?

A generated and a real window are never lined up in time (random first strike, slip, noise), so sample-by-
sample errors say nothing: white noise scores as well as a second real recording. The measures here compare
summaries that do not depend on timing. docs/3_closeness_metrics.pdf gives the reasons and the validity check.

    raw_rmse             sample-by-sample RMSE; kept only to show that it fails
    feature_error_pct    error of the mean RMS, kurtosis and crest factor [%]
    feature_w1           Wasserstein-1 distance of the per-window features, over the real spread [-]
    sorted_amplitude     RMSE of the mean sorted amplitudes, over the real RMS [-]
    spectral_rmse_db     RMS dB difference of the mean power spectra, 100-5400 Hz
    spectral_corr        correlation of the log mean power spectra, same band
    fault_line_db        dB error of the envelope lines at 1, 2, 3 x the fault rate; sidebands separately
    envelope_rmse_db     RMS dB difference of the mean envelope spectra, 5-500 Hz
    mmd2                 squared maximum mean discrepancy on 22 physical features
    c2st                 accuracy of a random forest that tries to tell G from R on those features (0.5 = it cannot)
    spread               ratio (generated / real) of the window-to-window spread of RMS [dB] and kurtosis
    strike_scatter_error |ln(s_generated / s_real)| of the strike-height scatter
    shape_factor_pct     error of the mean RMS / mean |x| [%]
    skewness_error       difference of the mean skewness
    memorisation         distance to the 5 known windows, generated over real; far below 1 = copying
    envelope_dtw         dynamic time warping of envelopes; kept only to show that it fails

G and R are [windows, 1024] arrays. ctx (see class_context) holds the band and rates of the fault class. It is
measured from the 5 known windows and the healthy windows only, so both sets are measured with the same ruler.
"""

import numpy as np
from scipy.signal import butter, filtfilt, welch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold

from common import signals as sg
from common.bearing import rates
from common.cwru import RATE_HZ

NPERSEG = 256                          # Welch segment: 46.9 Hz bins
PSD_BAND = (100.0, 5400.0)
ENV_BAND = (5.0, 500.0)                # covers 3 x BPFI and 4.6 x BPFO
THIRD_OCTAVES = sg.third_octave_centres(500.0)
FEATURES = (["rms_db", "kurtosis", "crest", "rms_frequency", "band_centroid"]
            + [f"log_band_power_{c:.0f}" for c in THIRD_OCTAVES]
            + [f"env{i}_db" for i in range(1, 6)] + ["sideband_low_db", "sideband_high_db"])


def db10(power):
    return 10.0 * np.log10(np.maximum(power, 1e-30))


def db20(amplitude):
    return 20.0 * np.log10(np.maximum(amplitude, 1e-30))


def class_context(fault_type, rpm, known, healthy):
    r = rates(rpm)
    return {"fault_type": fault_type, "band": sg.resonance_band(sg.excess_peak(known, healthy)),
            "f_fault": float(r["fault"][fault_type]),
            "f_mod": float(r["f_cage"] if fault_type == "ball" else r["f_shaft"])}


# ---------------------------------------------------------------------------
# Summaries of one set
# ---------------------------------------------------------------------------

def statistics(X):
    """Per-window RMS, kurtosis and crest factor (mean removed)."""
    Xc = X - X.mean(axis=1, keepdims=True)
    rms = np.sqrt((Xc ** 2).mean(axis=1))
    return {"rms": rms, "rms_db": db20(rms), "kurtosis": (Xc ** 4).mean(axis=1) / rms ** 4,
            "crest": np.abs(Xc).max(axis=1) / rms}


def physical_features(x, ctx):
    """The 22 features of one window, in the order of FEATURES."""
    d = x - x.mean()
    rms = np.sqrt(np.mean(d ** 2))
    amp = np.abs(np.fft.rfft(d)) * 2.0 / len(d)
    f = np.fft.rfftfreq(len(d), 1.0 / RATE_HZ)
    weights = amp[1:] / (amp[1:].sum() + np.finfo(float).eps)
    rms_frequency = np.sqrt(np.sum(f[1:] ** 2 * weights))

    fw, pw = welch(d - d.mean(), fs=RATE_HZ, nperseg=256)
    inside = (fw >= ctx["band"][0]) & (fw <= ctx["band"][1])
    centroid = np.sum(fw[inside] * pw[inside]) / np.sum(pw[inside])
    bands = [np.log10(np.mean(pw[(fw >= c * 2 ** (-1 / 6)) & (fw < c * 2 ** (1 / 6))])) for c in THIRD_OCTAVES]

    fe, env = sg.envelope_spectrum(d, ctx["band"])

    def line(target):                                   # tallest value within 1.5 % (at least one bin)
        tol = max(0.015 * target, 1.0, fe[1] - fe[0])
        return env[np.abs(fe - target) <= tol].max()

    fault, mod = ctx["f_fault"], ctx["f_mod"]
    lines = [line(i * fault) for i in range(1, 6)]
    sides = [line(fault + sign * mod) / max(lines[0], 1e-30) for sign in (-1, 1)]
    return np.array([db20(rms), np.mean(d ** 4) / np.mean(d ** 2) ** 2, np.max(np.abs(d)) / rms, rms_frequency,
                     centroid, *bands, *[db20(v) for v in lines], *[db20(v) for v in sides]], dtype=float)


def summarise(X, ctx):
    """Everything the measures need, computed once per set."""
    f, psd = sg.mean_psd(X, NPERSEG)
    fe, env = sg.mean_envelope_spectrum(X, ctx["band"])
    b, a = butter(4, 900.0 / (0.5 * RATE_HZ))
    return {"X": X, "f": f, "psd": psd, "fe": fe, "env": env, "stat": statistics(X),
            "features": np.array([physical_features(x, ctx) for x in X]),
            "slow_envelopes": [filtfilt(b, a, sg.envelope(x, ctx["band"]))[::6] for x in X]}


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------

def raw_rmse(g, r):
    return float(np.mean(np.sqrt(((g["X"] - r["X"]) ** 2).mean(axis=1))))


def feature_error_pct(g, r):
    return {name: float(100.0 * abs(g["stat"][name].mean() - r["stat"][name].mean()) / abs(r["stat"][name].mean()))
            for name in ("rms", "kurtosis", "crest")}


def feature_w1(g, r):
    out = []
    for name in ("rms_db", "kurtosis", "crest"):
        a, b = np.sort(g["stat"][name]), np.sort(r["stat"][name])
        out.append(np.mean(np.abs(a - b)) / (b.std() + 1e-12))
    return float(np.mean(out))


def sorted_amplitude(g, r):
    a, b = (np.sort(s["X"] - s["X"].mean(axis=1, keepdims=True), axis=1).mean(axis=0) for s in (g, r))
    return float(np.sqrt(np.mean((a - b) ** 2)) / r["stat"]["rms"].mean())


def spectral_rmse_db(g, r):
    m = (g["f"] >= PSD_BAND[0]) & (g["f"] <= PSD_BAND[1])
    return float(np.sqrt(np.mean((db10(g["psd"][m]) - db10(r["psd"][m])) ** 2)))


def spectral_corr(g, r):
    m = (g["f"] >= PSD_BAND[0]) & (g["f"] <= PSD_BAND[1])
    return float(np.corrcoef(db10(g["psd"][m]), db10(r["psd"][m]))[0, 1])


def fault_line_db(g, r, ctx):
    def diff(f0):
        sel = np.abs(g["fe"] - f0) <= 0.02 * f0
        return db20(g["env"][sel].max()) - db20(r["env"][sel].max())
    fault, mod = ctx["f_fault"], ctx["f_mod"]
    return {"lines": float(np.sqrt(np.mean([diff(i * fault) ** 2 for i in (1, 2, 3)]))),
            "sidebands": float(np.sqrt(np.mean([diff(fault + s * mod) ** 2 for s in (-1, 1)])))}


def envelope_rmse_db(g, r):
    """A floor of 1 % of the real median keeps empty bins from dominating."""
    m = (g["fe"] >= ENV_BAND[0]) & (g["fe"] <= ENV_BAND[1])
    eps = 0.01 * np.median(r["env"][m])
    return float(np.sqrt(np.mean((db20(g["env"][m] + eps) - db20(r["env"][m] + eps)) ** 2)))


def standardise(s, r):
    return (s["features"] - r["features"].mean(axis=0)) / (r["features"].std(axis=0) + 1e-12)


def mmd2(g, r):
    """Unbiased estimator, Gaussian kernel, width = median distance between real windows."""
    zg, zr = standardise(g, r), standardise(r, r)
    d = np.sqrt(((zr[:, None] - zr[None]) ** 2).sum(-1))
    sigma = np.median(d[np.triu_indices(len(zr), 1)])

    def kernel(a, b):
        return np.exp(-((a[:, None] - b[None]) ** 2).sum(-1) / (2 * sigma * sigma))
    kgg, krr, kgr = kernel(zg, zg), kernel(zr, zr), kernel(zg, zr)
    n, m = len(zg), len(zr)
    return float((kgg.sum() - np.trace(kgg)) / (n * (n - 1)) + (krr.sum() - np.trace(krr)) / (m * (m - 1))
                 - 2 * kgr.mean())


def c2st(g, r, seed):
    """Classifier two-sample test (Lopez-Paz & Oquab 2017): 5-fold balanced accuracy."""
    X = np.vstack([standardise(g, r), standardise(r, r)])
    y = np.r_[np.ones(len(g["X"])), np.zeros(len(r["X"]))]
    acc = []
    for train, test in StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y):
        forest = RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=seed, n_jobs=1)
        forest.fit(X[train], y[train])
        acc.append(balanced_accuracy_score(y[test], forest.predict(X[test])))
    return float(np.mean(acc))


def spread(g, r):
    return {name: float(np.std(g["stat"][name]) / np.std(r["stat"][name])) for name in ("rms_db", "kurtosis")}


def shape_errors(g, r, ctx):
    """Measures the critic of the calibrated model is not given directly, except the strike scatter."""
    def shape(s):
        Xc = s["X"] - s["X"].mean(axis=1, keepdims=True)
        rms = s["stat"]["rms"]
        return (rms / np.abs(Xc).mean(axis=1)).mean(), ((Xc ** 3).mean(axis=1) / rms ** 3).mean()
    args = (ctx["band"], ctx["f_fault"], ctx["f_mod"], ctx["fault_type"] == "ball")
    scatter_g, scatter_r = sg.strike_scatter(g["X"], *args), sg.strike_scatter(r["X"], *args)
    (sf_g, sk_g), (sf_r, sk_r) = shape(g), shape(r)
    return {"strike_scatter": scatter_g, "strike_scatter_real": scatter_r,
            "strike_scatter_error": float(abs(np.log(scatter_g / scatter_r))),
            "shape_factor_pct": float(100 * abs(sf_g - sf_r) / sf_r), "skewness_error": float(abs(sk_g - sk_r))}


def memorisation(g, r, known):
    def nearest(a, b):
        return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
    zk = standardise(known, r)
    return float(np.median(nearest(standardise(g, r), zk)) / np.median(nearest(standardise(r, r), zk)))


def envelope_dtw(g, r, ctx):
    """Window i against window i, warping limited to one fault period, over the mean real envelope level."""
    band = int(round(RATE_HZ / 6 / ctx["f_fault"]))

    def dtw(a, b):
        n, m = len(a), len(b)
        D = np.full((n + 1, m + 1), np.inf)
        D[0, 0] = 0.0
        for i in range(1, n + 1):
            for j in range(max(1, i - band), min(m, i + band) + 1):
                D[i, j] = abs(a[i - 1] - b[j - 1]) + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
        return D[n, m] / (n + m)
    level = np.mean([e.mean() for e in r["slow_envelopes"]])
    return float(np.mean([dtw(a, b) for a, b in zip(g["slow_envelopes"], r["slow_envelopes"])]) / level)


def all_measures(g, r, known, ctx, seed):
    """Every measure of set g against the real set r. All arguments are outputs of summarise()."""
    lines = fault_line_db(g, r, ctx)
    feature = feature_error_pct(g, r)
    ratio = spread(g, r)
    return {"raw_rmse": raw_rmse(g, r), "rms_error_pct": feature["rms"], "kurtosis_error_pct": feature["kurtosis"],
            "crest_error_pct": feature["crest"], "feature_w1": feature_w1(g, r),
            "sorted_amplitude": sorted_amplitude(g, r), "spectral_rmse_db": spectral_rmse_db(g, r),
            "spectral_corr": spectral_corr(g, r), "fault_line_db": lines["lines"], "sideband_db": lines["sidebands"],
            "envelope_rmse_db": envelope_rmse_db(g, r), "mmd2": mmd2(g, r), "c2st": c2st(g, r, seed),
            "spread_rms_db": ratio["rms_db"], "spread_kurtosis": ratio["kurtosis"], **shape_errors(g, r, ctx),
            "memorisation": memorisation(g, r, known), "envelope_dtw": envelope_dtw(g, r, ctx)}
