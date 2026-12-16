"""
Tuning the settings against the critic.

One round = five critic steps, then one step of the settings, each on 16 fresh windows per class.
    critic     lowers   mean score(generated) - mean score(real) + 10 x gradient penalty
    settings   lower   -mean score(generated) + 0.1 x mean(H gains^2) + 10 x (noise power / known windows' power)
The last two terms pull the two non-physical parts (H and the noise) towards zero, so they grow only where the
critic insists. The result is the average of the settings over the last third of the rounds. No state is chosen by
its score.
"""

import time

import numpy as np
import torch

from signal_generation.critic import N_CROP, Critic, gradient_penalty

TRAINING = {"rounds": 3000, "critic_steps": 5, "windows_per_class": 16, "gradient_penalty": 10.0,
            "weight_filter": 0.1, "weight_noise": 10.0, "step_critic": 1e-4, "step_physical": 5e-3,
            "step_filter_noise": 5e-2, "final_step_fraction": 0.1, "averaged_fraction": 1 / 3,
            "gain_jitter_db": 0.0}


def crop(x, gen, jitter_db):
    """A random 896-sample piece, mean removed: real records carry a small recorder offset that no vibration has."""
    start = torch.randint(0, x.shape[1] - N_CROP + 1, (len(x),), generator=gen)
    gain = 10.0 ** ((torch.rand(len(x), 1, generator=gen, dtype=x.dtype) * 2 - 1) * jitter_db / 20.0)
    y = torch.gather(x, 1, start[:, None] + torch.arange(N_CROP)[None, :]) * gain
    return y - y.mean(dim=1, keepdim=True)


def train(model, seed, cfg=TRAINING, report=None):
    """Tunes the model in place. Returns {"round", "score_gap"} sampled every 50 rounds."""
    n_classes, batch, steps = len(model.classes), cfg["windows_per_class"], cfg["critic_steps"]
    gen = torch.Generator().manual_seed(int(np.random.default_rng([81, seed]).integers(2 ** 31)))
    torch.manual_seed(int(np.random.default_rng([82, seed]).integers(2 ** 31)))
    critic = Critic(model.classes)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=cfg["step_critic"], betas=(0.0, 0.9))
    physical = [model.centre, model.spread, model.share_raw]
    groups = [{"params": physical, "lr": cfg["step_physical"]},
              {"params": [model.gain_raw, model.noise_raw], "lr": cfg["step_filter_noise"]}]
    model_opt = torch.optim.Adam(groups, betas=(0.0, 0.9))
    first_steps = [g["lr"] for g in model_opt.param_groups]

    known = [torch.tensor(cls["known"]) for cls in model.classes]
    known_power = [cls["known_mean_square"] for cls in model.classes]
    c = torch.arange(n_classes).repeat_interleave(batch)

    def seen(x):                                         # what the critic gets
        return (crop(x, gen, cfg["gain_jitter_db"]) * (1.0 / model.healthy_rms)).float()

    rounds = cfg["rounds"]
    average_from = rounds - int(round(cfg["averaged_fraction"] * rounds))
    total, n_total = None, 0
    log = {"round": [], "score_gap": []}
    t0 = time.time()
    for r in range(rounds):
        done = r / max(rounds - 1, 1)
        for g, first in zip(model_opt.param_groups, first_steps):
            g["lr"] = first * (1.0 - done * (1.0 - cfg["final_step_fraction"]))

        with torch.no_grad():                            # the windows of all critic steps, made in one go
            pool = [model.render(k, model.draws(steps * batch, gen))[0].reshape(steps, batch, -1)
                    for k in range(n_classes)]
        for i in range(steps):
            real = torch.cat([w[torch.randint(0, len(w), (batch,), generator=gen)] for w in known])
            real, fake = seen(real), seen(torch.cat([p[i] for p in pool]))
            score_real, score_fake = critic(real, c), critic(fake, c)
            penalty = gradient_penalty(critic, real, fake, c, gen)
            loss = score_fake.mean() - score_real.mean() + cfg["gradient_penalty"] * penalty
            critic_opt.zero_grad()
            loss.backward()
            critic_opt.step()

        windows, filter_size, noise_share = [], [], []
        for k in range(n_classes):
            x, parts = model.render(k, model.draws(batch, gen))
            windows.append(x)
            filter_size.append((model.gains_db(k) ** 2).mean())
            noise_share.append((parts["noise"] ** 2).mean() / known_power[k])
        loss = (-critic(seen(torch.cat(windows)), c).mean() + cfg["weight_filter"] * torch.stack(filter_size).mean()
                + cfg["weight_noise"] * torch.stack(noise_share).mean())
        model_opt.zero_grad()
        loss.backward()
        model_opt.step()

        if r >= average_from:
            with torch.no_grad():
                now = [p.detach().clone() for p in model.parameters()]
                total = now if total is None else [a + b for a, b in zip(total, now)]
                n_total += 1
        if r % 50 == 0 or r == rounds - 1:
            log["round"].append(r)
            log["score_gap"].append(float((score_real.mean() - score_fake.mean()).detach()))
            if report:
                report(r, time.time() - t0)
    if n_total:
        with torch.no_grad():
            for p, a in zip(model.parameters(), total):
                p.copy_(a / n_total)
    log["hours"] = (time.time() - t0) / 3600
    return log
