# CLUB and MINE mutual-information estimators.

import torch
import torch.nn as nn


LOG2PI = 1.8378770664093453


class CLUB(nn.Module):
    """
    Diagonal-Gaussian variational approximator q(s | z) of the base
    anchor given the specific direction, behind the CLUB upper bound
    on I(z; s).
    """

    def __init__(self, latent_dim, hidden_dim, logvar_min, logvar_max):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(hidden_dim, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim, latent_dim)
        self.logvar_center = 0.5 * (logvar_max + logvar_min)
        self.logvar_span = 0.5 * (logvar_max - logvar_min)

    def forward(self, z):
        h = self.body(z)
        mu = self.mu_head(h)
        # tanh bounds the variance without the dead gradient of a clamp
        raw = self.logvar_head(h) / self.logvar_span
        logvar = self.logvar_center + self.logvar_span * torch.tanh(raw)
        return mu, logvar

    def loglik(self, z, s):
        mu, logvar = self(z)
        density = ((s - mu) ** 2) / logvar.exp() + logvar + LOG2PI
        return -0.5 * density.sum(-1)

    def bound(self, z, s):
        """
        CLUB estimate: matched log-density minus the mean over all
        mismatched pairs.
        """
        mu, logvar = self(z)
        var = logvar.exp()
        matched = -0.5 * (
            ((s - mu) ** 2) / var + logvar + LOG2PI
        ).sum(-1)
        gap = s.unsqueeze(0) - mu.unsqueeze(1)
        mismatched = -0.5 * (
            (gap ** 2) / var.unsqueeze(1)
            + (logvar + LOG2PI).unsqueeze(1)
        ).sum(-1)
        return matched.mean() - mismatched.mean(), matched, var


class MINE(nn.Module):
    """
    Donsker-Varadhan critic behind the MINE lower bound on I(z; s),
    a drop-in replacement for CLUB:

        I(z; s) >= E_p(z,s)[T] - log E_p(z)p(s)[e^T]

    holds for any T, so a poor critic gives a loose but valid lower
    bound. Pushing a lower bound down bounds nothing above it, which is
    why CLUB is the default and this branch measures how much of the
    result is the estimator.
    """

    def __init__(self, latent_dim, hidden_dim, clamp, ema_decay):
        super().__init__()
        self.clamp = clamp
        self.ema_decay = ema_decay
        self.body = nn.Sequential(
            nn.Linear(2 * latent_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.score_head = nn.Linear(hidden_dim, 1)
        # E_q[e^T] carried across batches; a fresh critic scores near
        # zero, so e^T is near 1 and that is where the average starts
        self.register_buffer("ema", torch.ones(()))

    def forward(self, z, s):
        """
        T(z, s) squashed into [-clamp, clamp] by tanh, since the
        marginal term exponentiates it. Also returns the raw score.
        """
        h = self.body(torch.cat([z, s], dim=-1))
        raw = self.score_head(h).squeeze(-1)
        return self.clamp * torch.tanh(raw / self.clamp), raw

    def marginal_pairs(self, s):
        """
        A draw from p(z)p(s): pair every z with another protein's
        anchor, shifting collisions rather than resampling.
        """
        n = s.shape[0]
        picks = torch.randperm(n, device=s.device)
        clash = picks == torch.arange(n, device=s.device)
        picks[clash] = (picks[clash] + 1) % n
        return s[picks]

    def estimate(self, z, s, update_ema):
        """
        One tensor whose value is the Donsker-Varadhan bound and whose
        gradient is the bias-corrected one: the marginal ratio divides
        by the running average of E_q[e^T] instead of the batch's own,
        and the detached terms restore the value. Returns the estimate
        and the critic's mean pre-squash magnitude in units of clamp,
        which moves long before the squash saturates.
        """
        joint, raw_joint = self(z, s)
        marginal, raw_marginal = self(z, self.marginal_pairs(s))
        mean_exp = marginal.exp().mean()
        if update_ema:
            with torch.no_grad():
                self.ema.mul_(self.ema_decay).add_(
                    (1.0 - self.ema_decay) * mean_exp.detach()
                )
        ratio = mean_exp / self.ema.detach().clamp_min(1e-12)
        value = (
            joint.mean()
            - ratio
            + ratio.detach()
            - mean_exp.detach().clamp_min(1e-12).log()
        )
        magnitude = raw_joint.abs().mean() + raw_marginal.abs().mean()
        saturation = 0.5 * magnitude / self.clamp
        return value, saturation
