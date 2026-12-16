"""
Standard vibration-analysis tools, applied in the same way to real and generated signals.

    envelope              band-pass around a resonance, then the Hilbert envelope: the resonance is the
                          carrier, the fault rhythm is its slow modulation (Randall & Antoni 2011)
    envelope spectrum     shows the fault rate and its harmonics as lines
    excess peak           the resonance the fault excites: peak of (fault PSD - healthy PSD)
    strikes               one envelope peak per fault period
    strike scatter        how much the strike heights vary, after the regular once-per-turn part is removed
"""

import numpy as np
from scipy.signal import butter, filtfilt, hilbert, welch

from common.cwru import RATE_HZ

N_PAD = 16384                          # zero padding of envelope spectra (interpolates, adds no resolution)
EDGE = 24                              # samples skipped at each window end (filter edge effects, 2 ms)
GATE = (0.7, 1.3)                      # the next strike is searched within this range of one fault period


def bandpass(x, band_hz, order=4):
    """Zero-phase Butterworth band-pass."""
    nyquist = 0.5 * RATE_HZ
    lo, hi = band_hz
    hi = min(hi, 0.98 * nyquist)
    b, a = butter(order, [lo / nyquist, hi / nyquist], btype="band")
    return filtfilt(b, a, x)


def resonance_band(f_hz):
    """Band around a resonance: [2/3, 4/3] x f, capped below the Nyquist frequency."""
    return (f_hz * 2.0 / 3.0, min(f_hz * 4.0 / 3.0, 0.95 * 0.5 * RATE_HZ))


def envelope(x, band_hz):
    """Amplitude envelope of the band-passed, mean-removed signal."""
    x = np.asarray(x, dtype=float)
    return np.abs(hilbert(bandpass(x - x.mean(), band_hz)))


def envelope_spectrum(x, band_hz, n_pad=None):
    """(f, amplitude) of the mean-removed envelope, Hann window. A sinusoidal modulation of amplitude m
    shows as a line of height m whatever the length of x."""
    env = envelope(x, band_hz)
    env = env - env.mean()
    win = np.hanning(len(env))
    n = n_pad or len(env)
    return np.fft.rfftfreq(n, 1.0 / RATE_HZ), 2.0 * np.abs(np.fft.rfft(env * win, n=n)) / win.sum()


def mean_envelope_spectrum(windows, band_hz):
    """Zero-padded envelope spectrum averaged over windows."""
    specs = [envelope_spectrum(w, band_hz, N_PAD) for w in windows]
    return specs[0][0], np.mean([s for _, s in specs], axis=0)


def mean_psd(windows, nperseg):
    """Welch PSD per window (Hann, 50 % overlap, mean removed), averaged over the windows."""
    f, p = welch(windows - windows.mean(axis=1, keepdims=True), fs=RATE_HZ, nperseg=nperseg, axis=1)
    return f, p.mean(axis=0)


def excess_peak(known, healthy, search_band=(500.0, 5500.0), nperseg=128):
    """Frequency [Hz] where the known fault windows have the most power above the healthy windows."""
    f, p = mean_psd(known, nperseg)
    _, q = mean_psd(healthy, nperseg)
    inside = np.where((f >= search_band[0]) & (f <= search_band[1]))[0]
    return float(f[inside[np.argmax((p - q)[inside])]])


def third_octave_centres(f_lo, f_top=0.45 * RATE_HZ):
    """Centres [Hz] of the one-third-octave bands from f_lo up to the last band that ends below f_top."""
    centres = 1000.0 * 2.0 ** (np.arange(-12, 30) / 3.0)
    return centres[(centres >= f_lo) & (centres * 2 ** (1 / 6) <= f_top)]


# ---------------------------------------------------------------------------
# Strikes
# ---------------------------------------------------------------------------

def pick_strikes(env, period):
    """One envelope peak per fault period (in samples). Returns (sample indices, heights)."""
    n = len(env)
    lo, hi = EDGE, min(EDGE + int(round(period)), n - EDGE)
    idx = [lo + int(np.argmax(env[lo:hi]))]
    while True:
        a = idx[-1] + int(round(GATE[0] * period))
        b = idx[-1] + int(round(GATE[1] * period))
        if b > n - EDGE:
            break
        idx.append(a + int(np.argmax(env[a:b])))
    idx = np.array(idx)
    return idx, env[idx]


def strike_design(idx, f_mod, ball):
    """Regressors of the regular part of ln(strike height): a constant, two harmonics of the modulation rate
    (shaft, or cage for a ball fault) and, for a ball, the alternation between the two races."""
    t = idx / RATE_HZ
    cols = [np.ones_like(t)]
    for h in (1, 2):
        cols += [np.cos(2 * np.pi * h * f_mod * t), np.sin(2 * np.pi * h * f_mod * t)]
    if ball:
        cols.append((-1.0) ** np.arange(len(t)))
    return np.stack(cols, axis=1)


def strike_scatter(windows, band_hz, f_fault, f_mod, ball):
    """Scatter of ln(strike height) left after the regular part, pooled over windows:
    s = sqrt(sum of squared residuals / degrees of freedom)   [-]"""
    ssr, dof = 0.0, 0
    for x in windows:
        env = envelope(x, band_hz)
        try:
            idx, h = pick_strikes(env, RATE_HZ / f_fault)
        except ValueError:                              # no sample left in a gate: skip this window
            continue
        D = strike_design(idx.astype(float), f_mod, ball)
        n, p = D.shape
        if n - p < 2:
            continue
        y = np.log(h)
        beta, *_ = np.linalg.lstsq(D, y, rcond=None)
        ssr += float(np.sum((y - D @ beta) ** 2))
        dof += n - p
    return float(np.sqrt(ssr / dof)) if dof else float("nan")
