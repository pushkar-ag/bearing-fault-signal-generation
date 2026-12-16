"""
The equations that turn physical settings and random draws into a vibration window. No trainable weights.

    x = R * [ H * (impacts + random force) + eta ] + b

    impacts       sum_i a_i h(t - t_i):  one strike per fault period, each ringing the housing
    random force  (h * q)(t):            steady random excitation at the defect, ringing the same housing
    h             housing response:      sum of damped modes
    H, eta        path correction and residual noise (their levels are tuned, see model.py)
    R             roll-off of the recorder (measured)
    b             real healthy vibration (measured, attenuated)

Written in PyTorch, so the effect of every setting on the window can be differentiated. Signals are in the units
of the CWRU files, which CWRU does not state. Window: samples 0 ... 1023 at 12 kHz. Everything is computed on a
longer stretch that starts N_PRE samples earlier, so strikes before the window still ring into it.
"""

import math

import numpy as np
import torch

from common.cwru import RATE_HZ, WIN
from common.signals import third_octave_centres

N_PRE = 1024                           # samples computed before the window
N_STRIKES = 400                        # random numbers drawn per window; more than any window needs
MIN_INTERVAL = 0.2                     # shortest interval between strikes, in fault periods
RING_FLOOR = 1e-6                      # a ring is followed until it falls below this fraction of its start
PRE_STEP_S = 0.05                      # the first strike time is moved in whole steps of this length
H_BANDS = third_octave_centres(500.0)  # 10 bands, 500 Hz - 4 kHz
ETA_BANDS = third_octave_centres(100.0)        # 16 bands, 125 Hz - 4 kHz


# ---------------------------------------------------------------------------
# Strikes: when and how hard
# ---------------------------------------------------------------------------

def ring_length_s(f, zeta):
    """Time until exp(-zeta omega t) falls below RING_FLOOR, at most 2 s."""
    return np.minimum(-math.log(RING_FLOOR) / (np.asarray(zeta) * 2 * np.pi * np.asarray(f)), 2.0)


def strike_times(period, slip, modes, draws):
    """t_(i+1) = t_i + T max(1 + sigma_s e_i, 0.2), the first strike at a random point of one period.

    period, slip: [n]. Returns times [n, K] in seconds, 0 = first sample of the window. The sequence starts early
    enough for the longest ring. The random numbers are held fixed, so the times are smooth in T and sigma_s.
    """
    ring = np.max([ring_length_s(f.detach().numpy(), z.detach().numpy()) for f, z, _ in modes], axis=0)
    lead = PRE_STEP_S * np.ceil(ring / PRE_STEP_S)
    start = torch.as_tensor(-(N_PRE + 2) / RATE_HZ - lead, dtype=period.dtype)
    span = (N_PRE + WIN + 2) / RATE_HZ + lead
    shortest = period.detach().numpy() * np.maximum(1 - 4 * slip.detach().numpy(), MIN_INTERVAL)
    k = int(np.max(np.ceil(span / shortest))) + 3
    if k > N_STRIKES:
        raise ValueError(f"{k} strikes needed, {N_STRIKES} drawn")
    intervals = period[:, None] * torch.clamp(1.0 + slip[:, None] * draws["e"][:, :k], min=MIN_INTERVAL)
    steps = torch.cat([torch.zeros_like(intervals[:, :1]), torch.cumsum(intervals[:, :-1], dim=1)], dim=1)
    times = (start + draws["u"] * period)[:, None] + steps
    if bool((times[:, -1].detach() < WIN / RATE_HZ).any()):
        raise RuntimeError("the strikes end before the window does")
    return times


def load_at(psi, theta, fault_type):
    """Load on the defect at angle psi, relative to the load-zone centre [-].

    inner race, ball   L = [1 - (1 - cos psi) / (2 eps)]_+^1.5     Harris's load distribution; eps > 1 means that
                                                                   every ball carries load
    outer race         L = [1 + m cos psi]_+^1.5                   the defect stands still, a rotating load turns
                                                                   past it (our assumption, meant for small m)
    """
    if fault_type == "outer":
        return torch.clamp(1.0 + theta["m"][:, None] * torch.cos(psi), min=0.0) ** 1.5
    return torch.clamp(1.0 - (1.0 - torch.cos(psi)) / (2.0 * theta["eps"][:, None]), min=0.0) ** 1.5


def strike_sizes(times, theta, cls, draws):
    """a_i = A L(psi_i) exp(sigma_a nu_i - sigma_a^2 / 2); for a ball every second strike is scaled by r_io.

    The term -sigma_a^2 / 2 keeps the mean strike size at A L, so A keeps its meaning. A spalled ball hits the two
    races in turn, and the inner-race strike reaches the sensor weaker (assumption).
    """
    psi = 2.0 * math.pi * cls["f_turn"] * times + draws["psi0"][:, None]
    scatter = theta["sigma_a"][:, None]
    k = times.shape[1]
    a = theta["A"][:, None] * load_at(psi, theta, cls["fault_type"]) * torch.exp(
        scatter * draws["nu"][:, :k] - 0.5 * scatter ** 2)
    if cls["fault_type"] == "ball":
        on_inner = ((torch.arange(k)[None, :] + draws["first_race"][:, None]) % 2 == 1).to(a.dtype)
        a = a * (1.0 + on_inner * (theta["r_io"][:, None] - 1.0))
    return a


# ---------------------------------------------------------------------------
# Housing
# ---------------------------------------------------------------------------

def mode_response(t, f, zeta):
    """Acceleration of one mode after a unit impulse, divided by omega_n / m [-], for t >= 0.

    From m x'' + c x' + k x = delta(t). For light damping it is close to -exp(-zeta omega t) sin(omega t).
    """
    w = 2.0 * math.pi * f
    r = torch.sqrt(1.0 - zeta ** 2)
    wd = w * r
    return torch.exp(-zeta * w * t) * ((2.0 * zeta ** 2 - 1.0) * torch.sin(wd * t)
                                       - 2.0 * zeta * r * torch.cos(wd * t)) / r


def ring_mode(times, sizes, f, zeta):
    """sum_i a_i k(t - t_i) for one mode, on samples -N_PRE ... 1023. Strikes are never moved to a sample.

    The response is the real part of a complex exponential, k(t) = Re{C exp(p t)} with
        p = -zeta omega + j omega_d,   C = (-2 zeta r - j (2 zeta^2 - 1)) / r,   r = sqrt(1 - zeta^2),
    so the sum is a recursive filter driven by one complex number per strike, applied here as a convolution.
    Strikes before the first sample are carried into it with their exact phase.
    """
    n = times.shape[0]
    length = N_PRE + WIN
    dt = 1.0 / RATE_HZ
    w = 2.0 * math.pi * f
    r = torch.sqrt(1.0 - zeta ** 2)
    p = torch.complex(-zeta * w, w * r)
    C = torch.complex(-2.0 * zeta * r, -(2.0 * zeta ** 2 - 1.0)) / r
    with torch.no_grad():
        first = torch.clamp(torch.ceil(times * RATE_HZ) + N_PRE, min=0)      # first sample after each strike
        keep = first < length
    since = (first - N_PRE) * dt - times
    weight = C[:, None] * sizes * torch.exp(p[:, None] * since)
    weight = torch.where(keep, weight, torch.zeros_like(weight))
    at = torch.clamp(first, max=length - 1).long()
    drive = torch.complex(torch.zeros(n, length, dtype=times.dtype).scatter_add(1, at, weight.real),
                          torch.zeros(n, length, dtype=times.dtype).scatter_add(1, at, weight.imag))
    decay = torch.exp(p[:, None] * (torch.arange(length, dtype=times.dtype)[None, :] * dt))
    y = torch.fft.ifft(torch.fft.fft(drive, n=2 * length) * torch.fft.fft(decay, n=2 * length))
    return y[:, :length].real


def housing_modes(theta, fixed_modes):
    """[(f, zeta, strength), ...] per window: the tuned mode 1 (strength 1), then the measured modes."""
    one = torch.ones_like(theta["A"])
    return [(theta["f1"], theta["zeta1"], None)] + [(f * one, z * one, r * one) for f, z, r in fixed_modes]


def impacts(theta, cls, draws):
    """The strikes ringing the housing, on samples -N_PRE ... 1023."""
    modes = housing_modes(theta, cls["fixed_modes"])
    period = torch.ones_like(theta["A"]) / cls["f_fault"]
    times = strike_times(period, theta["sigma_s"], modes, draws)
    sizes = strike_sizes(times, theta, cls, draws)
    out = 0.0
    for f, zeta, strength in modes:
        part = ring_mode(times, sizes, f, zeta)
        out = out + (part if strength is None else strength[:, None] * part)
    return out


def mean_square_load(theta, fault_type):
    """Mean of L(psi)^2 over one turn [-]; for a ball also over the two races."""
    psi = (torch.arange(64, dtype=theta["A"].dtype) * (2 * math.pi / 64))[None, :]
    mean = (load_at(psi, theta, fault_type) ** 2).mean(dim=1)
    if fault_type == "ball":
        mean = mean * 0.5 * (1.0 + theta["r_io"] ** 2)
    return mean


def random_force(theta, cls, share, draws):
    """White random force at the defect through the housing response, on samples -N_PRE ... 1023.

        s_q^2 = rho / (1 - rho) * mean(a^2) * f_F / f_sampling,   mean(a^2) = A^2 mean(L^2) exp(sigma_a^2)

    share = rho [-]: the part of the defect's excitation power that is random and not impulsive.
    """
    length = N_PRE + WIN
    mean_a2 = theta["A"] ** 2 * mean_square_load(theta, cls["fault_type"]) * torch.exp(theta["sigma_a"] ** 2)
    level = torch.sqrt(share / (1.0 - share) * mean_a2 * cls["f_fault"] / RATE_HZ)
    t = torch.arange(length, dtype=torch.float64)[None, :] / RATE_HZ
    h = mode_response(t, theta["f1"][:, None], theta["zeta1"][:, None])
    for f, z, r in cls["fixed_modes"]:
        h = h + r * mode_response(t, torch.tensor(f, dtype=torch.float64), torch.tensor(z, dtype=torch.float64))
    q = draws["q"] * level[:, None]
    return torch.fft.irfft(torch.fft.rfft(q, n=2 * length) * torch.fft.rfft(h, n=2 * length), n=2 * length)[:, :length]


# ---------------------------------------------------------------------------
# Path correction, noise, recorder
# ---------------------------------------------------------------------------

def between_bands(values, centres, f):
    """Band values [n, B] read at frequencies f, linear in log frequency and flat outside the bands."""
    lc = torch.as_tensor(np.log(centres), dtype=values.dtype)
    lf = torch.log(torch.clamp(torch.as_tensor(f, dtype=values.dtype), min=1e-3))
    if lf.dim() == 1:
        lf = lf[None, :].expand(values.shape[0], -1)
    lf = torch.clamp(lf, lc[0], lc[-1])
    j = torch.clamp(torch.searchsorted(lc, lf.contiguous()) - 1, 0, len(centres) - 2)
    w = (lf - lc[j]) / (lc[j + 1] - lc[j])
    below, above = torch.gather(values, 1, j), torch.gather(values, 1, j + 1)
    return below + w * (above - below)


def path_filter(segment, gains_db, f1, rolloff):
    """R * H * segment, cropped to the window.

    H has the given band gains, shifted to 0 dB at f1 so it cannot change the meaning of A. R H is made minimum
    phase through the real cepstrum, which keeps it causal. rolloff: (f [Hz], gain of R [dB]).
    """
    n = segment.shape[1]
    f = np.fft.rfftfreq(n, 1.0 / RATE_HZ)
    gain_db = (between_bands(gains_db, H_BANDS, f) - between_bands(gains_db, H_BANDS, f1[:, None])
               + torch.as_tensor(np.interp(f, *rolloff), dtype=segment.dtype)[None, :])
    cepstrum = torch.fft.irfft(gain_db * (math.log(10.0) / 20.0), n=n)
    fold = torch.zeros(n, dtype=segment.dtype)
    fold[0] = fold[n // 2] = 1.0
    fold[1:n // 2] = 2.0
    response = torch.exp(torch.fft.rfft(cepstrum * fold, n=n))
    return torch.fft.irfft(torch.fft.rfft(segment) * response, n=n)[:, -WIN:]


def noise(levels_db, white, healthy_rms, rolloff):
    """Steady noise with the given band levels, in dB relative to white noise of the healthy RMS, times R."""
    n = white.shape[1]
    f = np.fft.rfftfreq(n, 1.0 / RATE_HZ)
    level = between_bands(levels_db, ETA_BANDS, f) + torch.as_tensor(np.interp(f, *rolloff))
    return torch.fft.irfft(healthy_rms * 10.0 ** (level / 20.0) * torch.fft.rfft(white), n=n)
