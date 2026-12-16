"""
Signal-analysis tools and features, used in the same way on real and simulated records.
They take the sampling rate as an argument; common/signals.py holds the 12 kHz versions for short windows.
"""

import numpy as np
from scipy.signal import butter, filtfilt, hilbert, welch, find_peaks


# ---------------------------------------------------------------------------
# Filtering and envelopes
# ---------------------------------------------------------------------------

def bandpass(x, rate_hz, band_hz, order=4):
    """Zero-phase Butterworth band-pass (4th order)."""
    nyquist = 0.5 * rate_hz
    lo, hi = band_hz
    hi = min(hi, 0.98 * nyquist)
    b, a = butter(order, [lo / nyquist, hi / nyquist], btype="band")
    return filtfilt(b, a, x)


def resonance_band(f_n_hz, rate_hz):
    """Band around a resonance: [2/3, 4/3] x f_n, capped below Nyquist."""
    return (f_n_hz * 2.0 / 3.0, min(f_n_hz * 4.0 / 3.0, 0.95 * 0.5 * rate_hz))


def envelope(x, rate_hz, band_hz):
    """Amplitude envelope of the band-passed, mean-removed signal (file units)."""
    x = np.asarray(x, dtype=float)
    return np.abs(hilbert(bandpass(x - x.mean(), rate_hz, band_hz)))


def envelope_spectrum(x, rate_hz, band_hz):
    """(freqs_hz, amplitude): the standard envelope spectrum, amplitude-normalised.

    The envelope's mean is removed (the DC pedestal), a Hann window is applied,
    and the FFT magnitude is scaled by 2 / sum(window). A pure sinusoidal
    envelope modulation of amplitude m then shows as a line of height m,
    whatever the record length, so real and simulated records of different
    lengths can be compared line by line.
    """
    env = envelope(x, rate_hz, band_hz)
    env = env - env.mean()
    window = np.hanning(len(env))
    spec = 2.0 * np.abs(np.fft.rfft(env * window)) / window.sum()
    return np.fft.rfftfreq(len(env), 1.0 / rate_hz), spec


def tolerance_for(target_hz, fraction=0.015, minimum_hz=1.0):
    """Search half-width for a fault line: 1.5 % of its frequency, at least 1 Hz.

    1.5 % covers the real speed's drift and slip without reaching the shaft-rate sidebands
    (f_shaft / BPFI ~ 18 %).
    """
    return max(fraction * target_hz, minimum_hz)


def line_amplitude(freqs, spectrum, target_hz, tolerance_hz=None):
    """Tallest spectrum value within +/- tolerance of target_hz (>= 1 bin)."""
    bin_width = freqs[1] - freqs[0]
    tol = bin_width if tolerance_hz is None else max(tolerance_hz, bin_width)
    near = np.abs(freqs - target_hz) <= tol
    return float(spectrum[near].max())


# ---------------------------------------------------------------------------
# Resonance and damping identification
# ---------------------------------------------------------------------------

def welch_psd(x, rate_hz, nperseg):
    x = np.asarray(x, dtype=float)
    return welch(x - x.mean(), fs=rate_hz, nperseg=nperseg)


def excess_peak(x_fault, x_healthy, rate_hz, search_band_hz, nperseg):
    """Peak of the fault-excess PSD and its half-power width.

    Returns f_n [Hz], the half-power width [Hz] of the excess peak, and the
    implied damping ratio zeta ~ width / (2 f_n) (valid for a lightly damped
    single mode: the power spectrum |H|^2 of a mode has half-power width
    2 zeta f_n). The width is a STARTING estimate only; it is broadened by
    the Welch resolution and by neighbouring modes.
    """
    f, p = welch_psd(x_fault, rate_hz, nperseg)
    _, p_ref = welch_psd(x_healthy, rate_hz, nperseg)
    excess = p - p_ref
    lo, hi = search_band_hz
    inside = np.where((f >= lo) & (f <= hi))[0]
    i_peak = inside[np.argmax(excess[inside])]
    peak = excess[i_peak]
    half = 0.5 * peak
    i_lo = i_peak
    while i_lo > inside[0] and excess[i_lo] > half:
        i_lo -= 1
    i_hi = i_peak
    while i_hi < inside[-1] and excess[i_hi] > half:
        i_hi += 1
    width = float(f[i_hi] - f[i_lo])
    f_n = float(f[i_peak])
    return {"f_n_hz": f_n, "half_power_width_hz": width,
            "zeta_from_width": width / (2.0 * f_n),
            "resolution_hz": float(f[1] - f[0])}, (f, excess)


def impact_statistics(x, rate_hz, band_hz, f_fault_hz, min_separation=0.7,
                      relative_height=0.25):
    """Impacts as peaks of the band-passed envelope.

    A peak counts if it is at least `min_separation` fault periods from the
    previous one and at least `relative_height` x the envelope's 99th
    percentile.

    Returns impact times [s], heights [file units], the intervals between
    consecutive impacts that are within +/-30 % of the nominal period, and the
    relative spread of those intervals (the slip estimate). Detection jitter
    (about one sample, plus the envelope's rise time) inflates the slip
    estimate slightly; it is an upper bound.
    """
    env = envelope(x, rate_hz, band_hz)
    period = 1.0 / f_fault_hz
    distance = max(1, int(min_separation * period * rate_hz))
    height = relative_height * np.percentile(env, 99)
    peaks, props = find_peaks(env, distance=distance, height=height)
    times = peaks / rate_hz
    intervals = np.diff(times)
    near = intervals[np.abs(intervals - period) <= 0.3 * period]
    slip = float(np.std(near) / np.mean(near)) if len(near) > 5 else float("nan")
    return {"times_s": times, "heights": props["peak_heights"],
            "intervals_s": near, "n_impacts": len(peaks),
            "mean_interval_s": float(np.mean(near)) if len(near) else float("nan"),
            "slip_fraction": slip}


def segments(x, rate_hz, seconds):
    """Non-overlapping segments of `seconds` length (the remainder is dropped)."""
    n = int(round(seconds * rate_hz))
    count = len(x) // n
    return [x[i * n:(i + 1) * n] for i in range(count)]


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def rms(x):
    """RMS about the mean: vibration energy without the sensor's DC offset."""
    x = np.asarray(x, dtype=float)
    return float(np.sqrt(np.mean((x - x.mean()) ** 2)))


def kurtosis(x):
    """4th standardised moment: a Gaussian gives 3. Same as MATLAB's kurtosis(x)."""
    d = np.asarray(x, dtype=float)
    d = d - d.mean()
    return float(np.mean(d ** 4) / np.mean(d ** 2) ** 2)


def amplitude_spectrum(x, rate_hz):
    """(f, amplitude): |FFT| * 2 / N with the DC bin halved."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    amplitude = np.abs(np.fft.rfft(x)) * 2.0 / n
    amplitude[0] /= 2.0
    freqs = np.fft.rfftfreq(n, 1.0 / rate_hz)
    return freqs, amplitude


def rms_frequency(x, rate_hz):
    """RMS frequency [Hz], amplitude-weighted, DC excluded."""
    freqs, amplitude = amplitude_spectrum(x, rate_hz)
    weights = amplitude[1:] / (amplitude[1:].sum() + np.finfo(float).eps)
    return float(np.sqrt(np.sum(freqs[1:] ** 2 * weights)))


# ---------------------------------------------------------------------------
# Features of Farhat et al. (2021), Table 2: never fitted, used as a check
# ---------------------------------------------------------------------------

def skewness(x):
    """3rd standardised moment (biased; MATLAB skewness() default).

    Farhat Table 2 prints SK with an extra (N-1) in the denominator, which
    would make it scale with record length; the standard definition is used.
    """
    d = np.asarray(x, dtype=float)
    d = d - d.mean()
    return float(np.mean(d ** 3) / np.mean(d ** 2) ** 1.5)


def farhat_features(x, rate_hz):
    """Farhat 2021 Table 2 time- and frequency-domain features.

    The signal's mean is removed first (a DC offset is a sensor artefact, not
    vibration), so the RMS here excludes it.
    s(k) is the single-sided amplitude spectrum without DC.
    """
    x = np.asarray(x, dtype=float)
    d = x - x.mean()
    r = rms(d)
    peak = float(np.max(np.abs(d)))
    freqs, amplitude = amplitude_spectrum(d, rate_hz)
    f, s = freqs[1:], amplitude[1:]
    total = s.sum() + np.finfo(float).eps
    fc = float(np.sum(f * s) / total)
    return {
        "RMS": r,
        "Ku": kurtosis(d),
        "Peak": peak,
        "CF": peak / r,
        "SK": skewness(d),
        "MF": float(np.mean(s)),
        "FC": fc,
        "Rmsf": float(np.sqrt(np.sum(f ** 2 * s) / total)),
        "Stdf": float(np.sqrt(np.sum((f - fc) ** 2 * s) / total)),
        "PE": float(np.mean(s ** 2)),
    }
