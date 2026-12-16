"""
The critic: a small network that scores how real a window looks for its fault class. It is used only while the
settings are tuned, and it never makes a signal.

It sees each window in six ways:
    1 raw signal          four convolutions (252 samples wide, 21 ms), averaged over time: impact shape and decay
    2 spectrum            log power in 64 bands: resonance frequency and damping
    3 envelope spectrum   band 1.5-5.5 kHz, lines up to 600 Hz: strike rhythm
    4 indicators          ln RMS, ln kurtosis, ln crest factor: impulsiveness
    5 spread              standard deviation of (4) over the windows of the class in the batch: variety
    6 strike scatter      scatter of the strike heights after the once-per-turn part is removed, per window and
                          for the class: strikes too alike or too different
Score = w . phi + e_class . phi (projection on the class, Miyato & Koyama 2018). View 5 is the minibatch standard
deviation of Karras et al. (2018). No batch normalisation, because the gradient penalty needs a window's score to
depend on that window; views 5 and 6 depart from this on purpose, so the penalty is approximate there.

Whatever the critic sees becomes a target: kurtosis, level spread and strike scatter are not independent evidence
for the calibrated model.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, freqz

from common.cwru import RATE_HZ
from common.signals import pick_strikes, resonance_band, strike_design

N_CROP = 896                           # samples the critic sees
N_BANDS = 64
N_ENV = int(600.0 * N_CROP / RATE_HZ)  # envelope lines up to 600 Hz


def indicators(x):
    """[ln RMS, ln kurtosis, ln crest factor] per window."""
    xc = x - x.mean(dim=1, keepdim=True)
    m2, m4 = (xc ** 2).mean(dim=1), (xc ** 4).mean(dim=1)
    rms = torch.sqrt(m2 + 1e-12)
    return torch.stack([torch.log(rms), torch.log(m4 / (m2 ** 2 + 1e-12) + 1e-6),
                        torch.log(xc.abs().amax(dim=1) / rms + 1e-6)], dim=1)


def spread_in_class(values, c):
    """Standard deviation of each column over the windows of the same class in the batch."""
    out = torch.zeros_like(values)
    for k in torch.unique(c):
        m = c == k
        if int(m.sum()) > 1:
            out[m] = values[m].std(dim=0, unbiased=True, keepdim=True).expand(int(m.sum()), -1)
    return out


def envelope_lines(x):
    """Log power of the envelope spectrum up to 600 Hz."""
    n = x.shape[1]
    f = torch.fft.fftfreq(n, 1.0 / RATE_HZ, dtype=x.dtype)
    keep = ((f >= 1500.0) & (f <= 5500.0)).to(x.dtype) * 2.0        # positive band doubled: analytic signal
    z = torch.fft.ifft(torch.fft.fft(x - x.mean(dim=1, keepdim=True)) * keep)
    env = torch.sqrt(z.real ** 2 + z.imag ** 2 + 1e-12)
    env = env - env.mean(dim=1, keepdim=True)
    p = torch.fft.rfft(env * torch.hann_window(n, dtype=x.dtype)).abs() ** 2
    return torch.log(p[:, 1:N_ENV + 1] + 1e-6)


class StrikeView:
    """View 6. Same strike picker and fit as common.signals.strike_scatter, but differentiable: the strikes are
    picked on the plain envelope, then their heights are read from the one that carries gradients."""

    def __init__(self, classes):
        self.classes = classes
        self.weights = []
        for cls in classes:                              # zero-phase band-pass and analytic signal, as weights
            lo, hi = resonance_band(cls["resonance_hz"])
            nyquist = 0.5 * RATE_HZ
            b, a = butter(4, [lo / nyquist, min(hi, 0.98 * nyquist) / nyquist], btype="band")
            f = np.fft.fftfreq(N_CROP, 1.0 / RATE_HZ)
            _, h = freqz(b, a, worN=np.abs(f), fs=RATE_HZ)
            self.weights.append(torch.tensor(np.where(f > 0, 2.0 * np.abs(h) ** 2, 0.0)))

    def residuals(self, x, c):
        """Per window: (sum of squared residuals of ln height, degrees of freedom)."""
        cls = self.classes[c]
        xc = (x - x.mean(dim=1, keepdim=True)).double()
        z = torch.fft.ifft(torch.fft.fft(xc, dim=1) * self.weights[c], dim=1)
        env = torch.sqrt(z.real ** 2 + z.imag ** 2 + 1e-24)
        picks, projectors, dof = [], [], []
        for e in env.detach().numpy():
            idx, _ = pick_strikes(e, RATE_HZ / cls["f_fault"])
            D = strike_design(idx.astype(float), cls["f_turn"], cls["fault_type"] == "ball")
            n, p = D.shape
            if n - p < 1:                                # too few strikes to say anything
                idx, D, n, p = np.zeros(0, dtype=int), np.zeros((0, 1)), 0, 0
            picks.append(idx)
            projectors.append(np.eye(n) - D @ np.linalg.pinv(D) if n else np.zeros((0, 0)))
            dof.append(n - p)
        longest = max(1, max(len(i) for i in picks))
        at = np.zeros((len(x), longest), dtype=np.int64)
        P = np.zeros((len(x), longest, longest))
        for w, (idx, M) in enumerate(zip(picks, projectors)):
            at[w, :len(idx)] = idx
            P[w, :len(idx), :len(idx)] = M
        y = torch.log(torch.gather(env, 1, torch.tensor(at)))
        r = torch.bmm(torch.tensor(P), y[:, :, None])[:, :, 0]
        return (r * r).sum(dim=1), torch.tensor(dof, dtype=torch.float64)

    def __call__(self, x, c):
        """[ln s of the window, ln s of its class in the batch] per window."""
        values, order = [], []
        for k in torch.unique(c):
            m = torch.nonzero(c == k)[:, 0]
            ssr, dof = self.residuals(x[m], int(k))
            own = 0.5 * torch.log(ssr / dof.clamp(min=1.0) + 1e-6)
            own = torch.where(dof > 0, own, torch.zeros_like(own))
            pooled = 0.5 * torch.log(ssr.sum() / dof.sum().clamp(min=1.0) + 1e-6)
            values.append(torch.stack([own, pooled.expand_as(own)], dim=1))
            order.append(m)
        return torch.cat(values)[torch.argsort(torch.cat(order))].float()


class Critic(nn.Module):
    def __init__(self, classes):
        super().__init__()
        n = len(classes)
        self.strike_view = StrikeView(classes)
        self.raw = nn.ModuleList([nn.Conv1d(1, 16, 16, stride=4), nn.Conv1d(16, 32, 8, stride=4),
                                  nn.Conv1d(32, 64, 8, stride=2), nn.Conv1d(64, 64, 4, stride=2)])
        # The output layer is made again each time views are added. Only the last one is used; the order fixes
        # the random start weights, and so the reported results.
        self.spectrum = nn.Linear(N_BANDS, 64)
        self.add_output(128, n)
        self.rhythm = nn.Linear(N_ENV, 64)
        self.add_output(192, n)
        self.shape = nn.Linear(3, 32)
        self.add_output(224, n)
        self.variety = nn.Linear(3, 16)
        self.scatter = nn.Linear(2, 16)
        self.add_output(256, n)

    def add_output(self, width, n_classes):
        self.out = nn.Linear(width, 1)
        self.per_class = nn.Embedding(n_classes, width)
        nn.init.normal_(self.per_class.weight, std=0.02)

    def forward(self, x, c):
        """x: [n, 896] windows divided by the healthy RMS; c: [n] class index. Returns one score per window."""
        def layer(linear, values):
            return F.leaky_relu(linear(values), 0.2)
        h = x[:, None, :]
        for conv in self.raw:
            h = F.leaky_relu(conv(h), 0.2)
        power = torch.fft.rfft(x * torch.hann_window(x.shape[1], dtype=x.dtype)).abs() ** 2
        bands = torch.log(F.adaptive_avg_pool1d(power[:, None, 1:], N_BANDS)[:, 0] + 1e-6)
        phi = torch.cat([h.mean(dim=2), layer(self.spectrum, bands), layer(self.rhythm, envelope_lines(x)),
                         layer(self.shape, indicators(x)), layer(self.variety, spread_in_class(indicators(x), c)),
                         layer(self.scatter, self.strike_view(x, c))], dim=1)
        return self.out(phi)[:, 0] + (self.per_class(c) * phi).sum(dim=1)


def gradient_penalty(critic, real, fake, c, gen):
    """(|gradient of the score| - 1)^2 at random points between real and generated windows
    (WGAN-GP, Gulrajani et al. 2017). Keeps the score smooth, so the direction it gives is useful."""
    a = torch.rand(real.shape[0], 1, generator=gen, dtype=real.dtype)
    x = (a * real + (1 - a) * fake).requires_grad_(True)
    grad, = torch.autograd.grad(critic(x, c).sum(), x, create_graph=True)
    return ((grad.norm(dim=1) - 1.0) ** 2).mean()
