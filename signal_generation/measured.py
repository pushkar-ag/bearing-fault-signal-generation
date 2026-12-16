"""
What is measured before the settings are tuned. Only two sets are read: the 5 known windows of each fault class
(part C of the split) and the healthy training windows (part B).

    main resonance     where the known windows have the most power above the healthy ones
    housing modes      frequency, damping and relative strength of 4 to 8 modes, fitted to the known windows' spectrum
    background         real healthy vibration, attenuated so it never exceeds half the known windows' power
    recorder roll-off  drop of the spectrum above 5.4 kHz, the same for every class
    noise limits       the residual noise may not exceed the power the background leaves free
The last two use the rule that powers of independent parts add: no part can be louder than the measured total.
"""

import math

import numpy as np
import torch
from scipy.optimize import least_squares
from scipy.signal import find_peaks

from common import signals as sg
from common.bearing import rates
from common.cwru import CLASSES, RATE_HZ, WIN
from common.metrics import db10
from common.splits import of_class, time_cut
from signal_generation import physics as ph

NPERSEG = 256                          # Welch segment: 46.9 Hz bins


# ---------------------------------------------------------------------------
# Background and recorder
# ---------------------------------------------------------------------------

def attenuated_background(known, healthy_windows, healthy_signal, starts, limit=0.5):
    """Healthy windows through the gain G(f) = min(1, sqrt(limit P_known / P_healthy)).

    The healthy record is in places louder than the fault records, which is impossible for a part of them. The
    factor 0.5 is a chosen limit. The gain is applied once (zero phase) to the training part of the healthy record.
    """
    f, p_known = sg.mean_psd(known, NPERSEG)
    _, p_healthy = sg.mean_psd(healthy_windows, NPERSEG)
    gain = np.minimum(1.0, np.sqrt(limit * p_known / np.maximum(p_healthy, 1e-30)))
    x = np.asarray(healthy_signal[:time_cut(len(healthy_signal))["train_end"]], dtype=float)
    X = np.fft.rfft(x - x.mean())
    y = np.fft.irfft(X * np.interp(np.fft.rfftfreq(len(x), 1.0 / RATE_HZ), f, gain), n=len(x))
    windows = np.stack([y[s:s + WIN] for s in starts])
    return windows - windows.mean(axis=1, keepdims=True)


def recorder_rolloff(known_all):
    """(f, gain [dB]): 0 dB up to 5.4 kHz, then the drop of the pooled spectrum below its 4.8-5.4 kHz mean.

    Assumption: the vibration itself is about flat there, so the steep drop, found in all nine fault records, is
    the recorder's anti-alias filter. No data sheet confirms it.
    """
    f, p = sg.mean_psd(known_all, NPERSEG)
    reference = p[(f >= 4800.0) & (f <= 5400.0)].mean()
    r = np.minimum.accumulate(np.where(f > 5400.0, np.minimum(1.0, p / reference), 1.0))
    return f, 10 * np.log10(np.maximum(r, 1e-8))


def noise_limits(known, background, healthy_rms, rolloff):
    """Highest allowed level [dB] of each noise band: P_noise(f) <= P_known(f) - P_background(f), 40-5400 Hz."""
    white = torch.randn(2000, WIN, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
    unit = ph.noise(torch.zeros(2000, len(ph.ETA_BANDS), dtype=torch.float64), white, healthy_rms, rolloff)
    f, p_unit = sg.mean_psd(unit.numpy(), NPERSEG)
    _, p_known = sg.mean_psd(known, NPERSEG)
    _, p_background = sg.mean_psd(background, NPERSEG)
    limit = db10(p_known - p_background) - db10(p_unit)
    # The Welch window spreads a level over about one bin, so each bin is also limited by its neighbours.
    limit = np.array([limit[max(0, i - 1): i + 2].min() for i in range(len(limit))])
    edges = np.concatenate([[0.0], ph.ETA_BANDS, [f[-1] + 1.0]])
    used = (f >= 40.0) & (f <= 5400.0)
    return np.array([limit[(f >= edges[b]) & (f <= edges[b + 2]) & used].min() for b in range(len(ph.ETA_BANDS))])


# ---------------------------------------------------------------------------
# Housing modes
# ---------------------------------------------------------------------------
# Well above the fault rate the spectrum of a jittered strike train is nearly flat, so the measured fault power is
#     P(f) = S0 |sum_j r_j K(f; f_j, zeta_j)|^2 + P_background(f)
# K: response of one mode (physics.mode_response). r_1 = 1; the others are signed, because the modes of one strike
# add with their phase. The fit is in dB on 600-5400 Hz. Modes are added one at a time at the largest remaining peak
# until the fit improves by less than 0.2 dB. Below 600 Hz the single lines of the strike train are visible.

FIT_BAND = (600.0, 5400.0)
MAX_MODES = 10
N_FINE = 8192                          # 1.46 Hz grid; every 32nd point is on the Welch grid


def extra_peaks(known, healthy, f1, n=2, separation=0.15):
    """The n most prominent peaks of the known-to-healthy power ratio, at least 15 % from f1 and each other."""
    f, p = sg.mean_psd(known, 128)
    _, q = sg.mean_psd(healthy, 128)
    band = (f >= 500.0) & (f <= 5500.0)
    ratio = 10 * np.log10(p / q)[band]
    idx, props = find_peaks(ratio, prominence=0.0)
    ranked = sorted(zip(f[band][idx], props["prominences"]), key=lambda t: -t[1])
    chosen = []
    for peak, _ in ranked:
        if abs(peak / f1 - 1) >= separation and all(abs(peak / g - 1) >= separation for g in chosen):
            chosen.append(float(peak))
        if len(chosen) == n:
            break
    return chosen


def smoothed_response(modes):
    """|sum_j r_j K_j(f)|^2 as a Welch estimate with a 256-sample Hann window shows it."""
    t = np.arange(N_FINE) / RATE_HZ
    h = np.zeros(N_FINE)
    for f, z, r in modes:
        w, q = 2 * math.pi * f, math.sqrt(1 - z * z)
        h += r * np.exp(-z * w * t) * ((2 * z * z - 1) * np.sin(w * q * t) - 2 * z * q * np.cos(w * q * t)) / q
    kernel = np.abs(np.fft.fft(np.hanning(NPERSEG + 1)[:-1], n=N_FINE)) ** 2
    power = np.abs(np.fft.fft(h)) ** 2
    smooth = np.real(np.fft.ifft(np.fft.fft(power) * np.fft.fft(kernel / kernel.sum())))
    return smooth[: N_FINE // 2 + 1: N_FINE // NPERSEG]


def unpack(x, n):
    f, z = np.exp(x[:n]), np.exp(x[n:2 * n])
    r = np.concatenate([[1.0], x[2 * n:3 * n - 1]])
    return [(f[j], z[j], r[j]) for j in range(n)], math.exp(x[-1])


def fit_modes(peaks, f, p_known, p_background, x0=None):
    """Least-squares fit in dB. Each frequency stays within 4 % of its peak, damping within 0.002-0.2."""
    n = len(peaks)
    peaks = np.asarray(peaks)
    sel = (f >= FIT_BAND[0]) & (f <= FIT_BAND[1])
    target = db10(p_known[sel])
    if x0 is None:
        x0 = np.concatenate([np.log(peaks), np.full(n, math.log(0.02)), np.full(n - 1, 0.5), [0.0]])
        shape = smoothed_response(unpack(x0, n)[0])
        x0[-1] = math.log(np.median(np.maximum(p_known[sel] - p_background[sel], 1e-30) / shape[sel]))
    lo = np.concatenate([np.log(peaks * 0.96), np.full(n, math.log(0.002)), np.full(n - 1, -30.0), [-200.0]])
    hi = np.concatenate([np.log(np.minimum(peaks * 1.04, 0.49 * RATE_HZ)), np.full(n, math.log(0.2)),
                         np.full(n - 1, 30.0), [200.0]])

    def residual(x):
        modes, s0 = unpack(x, n)
        return db10(s0 * smoothed_response(modes)[sel] + p_background[sel]) - target
    fit = least_squares(residual, np.clip(x0, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), x_scale="jac", max_nfev=400)
    return fit.x, float(np.sqrt(np.mean(fit.fun ** 2)))


def fit_housing(known, background, peaks):
    """[(f [Hz], zeta, r), ...] of the housing, mode 1 first, and the remaining misfit [dB]."""
    f, p_known = sg.mean_psd(known, NPERSEG)
    _, p_background = sg.mean_psd(background, NPERSEG)
    outside = (f < FIT_BAND[0]) | (f > FIT_BAND[1])
    peaks = list(peaks)
    x, misfit = fit_modes(peaks, f, p_known, p_background)
    while len(peaks) < MAX_MODES:
        n = len(peaks)
        modes, s0 = unpack(x, n)
        left = db10(p_known) - db10(s0 * smoothed_response(modes) + p_background)
        left[outside] = -1e9
        idx = [i for i in find_peaks(left)[0] if left[i] > 0 and all(abs(f[i] / p - 1) >= 0.08 for p in peaks)]
        if not idx:
            break
        new = float(f[max(idx, key=lambda i: left[i])])
        trials = []
        for zeta in (0.005, 0.02, 0.08):                 # old modes start at their fit, the new one from 6 points
            for r in (0.5, -0.5):
                x0 = np.concatenate([x[:n], [math.log(new)], x[n:2 * n], [math.log(zeta)], x[2 * n:3 * n - 1], [r],
                                     x[-1:]])
                trials.append(fit_modes(peaks + [new], f, p_known, p_background, x0))
        best = min(trials, key=lambda trial: trial[1])
        if misfit - best[1] < 0.2:
            break
        peaks.append(new)
        x, misfit = best
    return [tuple(float(v) for v in mode) for mode in unpack(x, len(peaks))[0]], misfit


# ---------------------------------------------------------------------------
# Everything for one seed
# ---------------------------------------------------------------------------

def measure(signals, split, k, stored=None):
    """All measured parts of fault class k as a dict.

    stored: {"modes": ..., "noise_limits_db": ...} from an earlier call. These two take the most time.
    """
    c = CLASSES[k]
    healthy = split["B"]["x"].astype(float)
    centred = healthy - healthy.mean(axis=1, keepdims=True)
    healthy_rms = float(np.sqrt(np.mean(centred ** 2)))
    rolloff = recorder_rolloff(split["C"]["x"].astype(float))
    known = of_class(split["C"], k)
    background = attenuated_background(known, healthy, signals[0][0], split["B"]["start"])
    if stored is None:
        f1 = sg.excess_peak(known, healthy)
        modes, misfit = fit_housing(known, background, [f1] + extra_peaks(known, healthy, f1))
        stored = {"modes": modes, "misfit_db": misfit,
                  "noise_limits_db": noise_limits(known, background, healthy_rms, rolloff).tolist()}
    r = rates(signals[k][1])
    return {"k": k, "name": c["name"], "fault_type": c["fault_type"], "stored": stored,
            "f_fault": r["fault"][c["fault_type"]],
            "f_turn": r["f_cage"] if c["fault_type"] == "ball" else r["f_shaft"],
            "modes": [tuple(m) for m in stored["modes"]], "noise_limits_db": stored["noise_limits_db"],
            "resonance_hz": sg.excess_peak(known, healthy), "background": background, "known": known,
            "known_mean_square": float(np.mean((known - known.mean(axis=1, keepdims=True)) ** 2)),
            "healthy_rms": healthy_rms, "rolloff": rolloff}
