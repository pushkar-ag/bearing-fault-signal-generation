"""
PIAE-DT, the physics-informed auto-encoder of Shang et al. (2026), Eng. Appl. Artif. Intell. 163, 113017, Sec. 3.3.

    encoder    one window + its class -> two numbers, a dimensionless stiffness k and damping c   (Eqs. 16, 19)
    decoder    (k, c) + class -> a window                                                         (Eq. 17)
    PI block   the real window -> a displacement s; its differences give velocity and acceleration (Eq. 18)
    losses     L_Rec  the decoded window looks like the real one                                  (Eq. 20)
               L_DDL  s differentiates back to the measured acceleration                          (Eq. 21)
               L_DT   M a + c v + k s + k delta^1.5 = W holds                                      (Eq. 22)
    generate   the (k, c) pairs of a class's known windows are turned into a 2-D histogram; sampling it and
               decoding gives new windows                                                         (Eqs. 14, 15, 26)

Our reading where the paper is silent or allows two readings:
  - The acceleration in Eqs. (21)-(22) is the measured window (Eq. 18), not the decoded one.
  - A penalty keeps k and c inside the ranges of Sec. 3.3.1 (k 1e8-1e10 N/m, c 10-1e4 N s/m). This is our addition:
    without it k and c leave these ranges.
  - Eq. (22) is divided by W, so it has no unit. M and W are not given: W = 450 N is assumed, M follows from the
    measured resonance (bearing_model.py).
  - k and c are sampled per class, as pairs.
Even so, k and c are not the stiffness and damping of the bearing: they are two numbers that rebuild the windows.
"""

import math

import numpy as np
import torch
import torch.nn as nn

from common.cwru import CLASSES, RATE_HZ, WIN
from common.bearing import MIL
from piae_dt import bearing_model as bm

N_CLASSES = len(CLASSES)
K_SCALE, C_SCALE = 1e8, 1e2            # k = K_SCALE k~ [N/m], c = C_SCALE c~ [N s/m]   (Eq. 19)
K_RANGE, C_RANGE = (1.0, 100.0), (0.1, 100.0)

TRAINING = {"epochs": 200, "step_size": 5e-4, "halve_every": 50, "gradient_limit": 1.0}    # Table 4; the limit is ours
BINS = 10                              # histogram bins per axis


def mlp(sizes):
    """Fully connected layers, ReLU between them and none after the last (Table 3)."""
    layers = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(n_in, n_out), nn.ReLU()]
    return nn.Sequential(*layers[:-1])


def one_hot(labels):
    return torch.nn.functional.one_hot(torch.as_tensor(labels, dtype=torch.long), N_CLASSES).float()


class PIAEDT(nn.Module):
    def __init__(self, use_physics=True):
        """use_physics=False: the same auto-encoder without PI block, L_DDL and L_DT."""
        super().__init__()
        self.encoder = mlp([WIN + N_CLASSES, 512, 256, 128, 2])
        self.decoder = mlp([2 + N_CLASSES, 128, 256, 512, WIN])
        self.pi = mlp([WIN, 512, 256, 512, WIN]) if use_physics else None
        names = ["L_Rec", "L_DDL", "L_DT"] if use_physics else ["L_Rec"]
        self.log_weight = nn.ParameterDict([(n, nn.Parameter(torch.tensor(0.0))) for n in names])

    def encode(self, x, labels):
        return self.encoder(torch.cat([x, one_hot(labels)], dim=1))

    def decode(self, z, labels):
        return self.decoder(torch.cat([z, one_hot(labels)], dim=1))


# ---------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------

def square_distances(x, y):
    return ((x * x).sum(1)[:, None] + (y * y).sum(1)[None, :] - 2.0 * x @ y.T).clamp_min(0.0)


def kernel_width(x):
    """Median distance between the windows of a batch, not differentiated."""
    with torch.no_grad():
        i, j = torch.triu_indices(len(x), len(x), offset=1)
        return torch.clamp(square_distances(x, x)[i, j].sqrt().median(), min=1e-6)


def mmd2(x, y, sigma):
    """Squared maximum mean discrepancy, Gaussian kernel: 0 if the two sets are identical."""
    g = 1.0 / (2.0 * sigma * sigma)
    return (torch.exp(-g * square_distances(x, x)).mean() + torch.exp(-g * square_distances(y, y)).mean()
            - 2.0 * torch.exp(-g * square_distances(x, y)).mean())


def physics_constants():
    """M [kg], W [N] and, per class label, the displacement at which contact starts [um]: clearance + drop depth."""
    start = np.zeros(N_CLASSES)
    for c in CLASSES:
        start[c["label"]] = (bm.CLEARANCE + (bm.drop_depth(c["size_mil"] * MIL) if c["size_mil"] else 0.0)) * 1e6
    return {"M": float(bm.effective_mass(2.0 * np.pi * 1797.0 / 60.0)), "W": bm.LOAD, "contact_um": start.tolist()}


def equation_of_motion_loss(a, s, v, k, c, labels, phys):
    """Eq. (22) / W, squared and averaged. a [m/s^2]; s, v count time in samples, so dt turns them into m, m/s."""
    dt, W = 1.0 / RATE_HZ, phys["W"]
    k, c = k[:, None], c[:, None]
    inertia = (phys["M"] / W) * a
    damping = (C_SCALE * dt / W) * c * v
    stiffness = (K_SCALE * dt * dt / W) * k * s
    s_um = (dt * dt * 1e6) * s                           # micrometres keep 32-bit numbers away from 1e-12
    contact = torch.tensor(phys["contact_um"], dtype=s.dtype)[labels][:, None]
    hertz = 0.1 * k * torch.relu(s_um - contact) ** 1.5 / W              # (1e8 k)(1e-6 d)^1.5 = 0.1 k d^1.5
    residual = inertia + damping + stiffness + hertz - 1.0
    return torch.mean(residual ** 2)


def range_penalty(k, c):
    """Zero inside K_RANGE and C_RANGE, growing quadratically outside."""
    return torch.mean(torch.relu(K_RANGE[0] - k) ** 2 + torch.relu(k - K_RANGE[1]) ** 2
                      + torch.relu(C_RANGE[0] - c) ** 2 + torch.relu(c - C_RANGE[1]) ** 2)


def losses(model, x, labels, phys):
    z = model.encode(x, labels)
    k, c = z[:, 0], z[:, 1]
    a = model.decode(z, labels)
    out = {"L_Rec": torch.mean((x - a) ** 2) + mmd2(x, a, kernel_width(x)), "range": range_penalty(k, c)}
    if model.pi is not None:
        s = model.pi(x)
        v = s[:, 1:] - s[:, :-1]
        from_s = s[:, 2:] - 2.0 * s[:, 1:-1] + s[:, :-2]                 # second difference of s
        from_v = v[:, 1:] - v[:, :-1]                                    # first difference of v: the same thing
        measured = x[:, 1:-1]
        sigma = kernel_width(measured)
        out["L_DDL"] = (torch.mean((from_s - measured) ** 2) + torch.mean((from_v - measured) ** 2)
                        + mmd2(from_s, measured, sigma) + mmd2(from_v, measured, sigma))
        velocity = 0.5 * (s[:, 2:] - s[:, :-2])
        out["L_DT"] = equation_of_motion_loss(measured, s[:, 1:-1], velocity, k, c, labels, phys)
    total = out["range"]                                 # Eq. (23): learned weights, each with -1/2 ln(weight)
    for name, log_w in model.log_weight.items():
        total = total + torch.exp(log_w) * out[name] - 0.5 * log_w
    return out, total


# ---------------------------------------------------------------------------
# Training (Sec. 3.3.3, Eqs. 24-25)
# ---------------------------------------------------------------------------

def step(groups, limit):
    """groups: [(parameters, loss, optimiser)]. All gradients are taken before any parameter moves."""
    for params, loss, _ in groups:
        grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        for p, g in zip(params, grads):
            p.grad = torch.zeros_like(p) if g is None else g
        torch.nn.utils.clip_grad_norm_(params, limit)
    for _, _, optimiser in groups:
        optimiser.step()


def train(x, labels, seed, use_physics=True, cfg=TRAINING, report=None):
    """x: the known windows; labels: their class labels. Each epoch is one pass of stage 1, then one of stage 2.

    stage 1   each part follows its own loss: decoder L_Rec, encoder L_DT + range penalty, PI block L_DDL
    stage 2   everything follows the weighted total
    A batch holds the five known windows of one class (Sec. 4.5.5).
    """
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    model = PIAEDT(use_physics)
    phys = physics_constants()
    x = torch.as_tensor(np.asarray(x), dtype=torch.float32)
    labels = torch.as_tensor(labels, dtype=torch.long)
    gen = torch.Generator().manual_seed(seed)

    parts = {"decoder": list(model.decoder.parameters()), "encoder": list(model.encoder.parameters())}
    if use_physics:
        parts["pi"] = list(model.pi.parameters())
    network = parts["encoder"] + parts["decoder"] + parts.get("pi", [])
    everything = network + list(model.log_weight.values())
    opts = {name: torch.optim.Adam(params, lr=cfg["step_size"]) for name, params in parts.items()}
    opts["all"] = torch.optim.Adam(everything, lr=cfg["step_size"])
    schedules = [torch.optim.lr_scheduler.StepLR(o, cfg["halve_every"], 0.5) for o in opts.values()]

    def batches():
        classes = torch.unique(labels)
        return [torch.nonzero(labels == c).flatten() for c in classes[torch.randperm(len(classes), generator=gen)]]

    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        for idx in batches():
            each, _ = losses(model, x[idx], labels[idx], phys)
            groups = [(parts["decoder"], each["L_Rec"], opts["decoder"]),
                      (parts["encoder"], each["range"] + each.get("L_DT", 0.0), opts["encoder"])]
            if use_physics:
                groups.append((parts["pi"], each["L_DDL"], opts["pi"]))
            step(groups, cfg["gradient_limit"])
        for idx in batches():
            _, total = losses(model, x[idx], labels[idx], phys)
            step([(everything, total, opts["all"])], cfg["gradient_limit"])
        for schedule in schedules:
            schedule.step()
        if epoch % 20 == 0 or epoch == 1:
            with torch.no_grad():
                per_class = [losses(model, x[labels == c], labels[labels == c], phys)[0] for c in torch.unique(labels)]
            row = {name: float(np.mean([float(p[name]) for p in per_class])) for name in per_class[0]}
            if not all(math.isfinite(v) for v in row.values()):
                raise RuntimeError(f"training diverged at epoch {epoch}: {row}")
            history.append({"epoch": epoch, **row})
            if report:
                report(epoch, row)
    return model, history


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

def bin_edges(values):
    lo, hi = float(np.min(values)), float(np.max(values))
    if hi - lo <= 1e-6 * max(1.0, abs(lo)):
        pad = 1e-6 * max(1.0, abs(lo))
        lo, hi = lo - pad, hi + pad
    return np.linspace(lo, hi, BINS + 1)


@torch.no_grad()
def latents(model, x, labels):
    """(k~, c~) of each window."""
    z = model.encode(torch.as_tensor(np.asarray(x), dtype=torch.float32), labels)
    return z[:, 0].numpy().astype(float), z[:, 1].numpy().astype(float)


@torch.no_grad()
def generate(model, k, c, label, n, rng):
    """n windows of one class; k, c: the latents of its known windows.
    A histogram cell is chosen in proportion to its count, then a point in it at random."""
    ke, ce = bin_edges(k), bin_edges(c)
    counts = np.histogram2d(k, c, bins=[ke, ce])[0]
    i, j = np.unravel_index(rng.choice(counts.size, size=n, p=(counts / counts.sum()).ravel()), counts.shape)
    pairs = np.stack([rng.uniform(ke[i], ke[i + 1]), rng.uniform(ce[j], ce[j + 1])], axis=1)
    return model.decode(torch.as_tensor(pairs, dtype=torch.float32), np.full(n, label)).numpy()
