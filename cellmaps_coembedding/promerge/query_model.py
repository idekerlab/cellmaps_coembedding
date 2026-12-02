# Query pathways anchored to the base context.

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .estimators import (
    CLUB,
    MINE,
)
from .layers import (
    Recalibrate,
    make_mlp,
)


class QueryCoEmbed(nn.Module):
    """
    Query context: a trunk per modality feeding a shared head, and a
    contrast block that reads the trunk with the base anchor and emits
    a unit specific direction plus a scalar gate. The shared part of a
    protein the base measured is the anchor itself, so the context
    change cannot hide there, and the decoders continue from the base
    ones and are replayed on base pairs. What is left is the gate, the
    angle by which the query state is rotated off the anchor.
    """

    def __init__(
        self,
        input_dims,
        latent_dim,
        hidden_1,
        hidden_2,
        dropout,
        l2_norm,
        base_decoders,
        gate_angle_max=1.2,
        recalibrate_full=True,
        disentangle_method="CLUB",
    ):
        super().__init__()
        self.l2_norm = l2_norm
        self.latent_dim = latent_dim
        self.gate_angle_max = gate_angle_max
        self.disentangle_method = disentangle_method
        self.trunks = nn.ModuleDict()
        self.shared_heads = nn.ModuleDict()
        self.contrasts = nn.ModuleDict()
        self.specific_heads = nn.ModuleDict()
        self.gate_heads = nn.ModuleDict()
        self.fusions = nn.ModuleDict()
        self.decoders = nn.ModuleDict()
        self.adapters = nn.ModuleDict()
        self.clubs = nn.ModuleDict()
        self.mines = nn.ModuleDict()
        for name, dim in input_dims.items():
            self.trunks[name] = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(dim, hidden_1),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_1, hidden_2),
                nn.ReLU(),
            )
            self.shared_heads[name] = nn.Linear(hidden_2, latent_dim)
            self.contrasts[name] = nn.Sequential(
                nn.Linear(hidden_2 + latent_dim + 1, hidden_2),
                nn.ReLU(),
            )
            self.specific_heads[name] = nn.Linear(hidden_2, latent_dim)
            self.gate_heads[name] = nn.Linear(hidden_2, 1)
            # the ablation fuses [anchor, residual] with a small MLP,
            # built only for that branch
            if disentangle_method == "subtract":
                self.fusions[name] = nn.Sequential(
                    nn.Linear(2 * latent_dim, hidden_2),
                    nn.ReLU(),
                    nn.Linear(hidden_2, latent_dim),
                )
            if name in base_decoders:
                self.decoders[name] = copy.deepcopy(base_decoders[name])
                self.adapters[name] = Recalibrate(
                    dim,
                    full=recalibrate_full,
                )
            else:
                self.decoders[name] = make_mlp(
                    latent_dim,
                    hidden_2,
                    hidden_1,
                    dim,
                    dropout,
                )
                self.adapters[name] = nn.Identity()

    def add_club(self, modality, hidden_dim, logvar_min, logvar_max):
        self.clubs[modality] = CLUB(
            latent_dim=self.latent_dim,
            hidden_dim=hidden_dim,
            logvar_min=logvar_min,
            logvar_max=logvar_max,
        )

    def add_mine(self, modality, hidden_dim, clamp, ema_decay):
        self.mines[modality] = MINE(
            latent_dim=self.latent_dim,
            hidden_dim=hidden_dim,
            clamp=clamp,
            ema_decay=ema_decay,
        )

    def estimators(self):
        """
        Whichever estimator this run built, under one name.
        """
        if self.disentangle_method == "MINE":
            return self.mines
        return self.clubs

    def fuse(self, modality, shared, residual):
        """
        Fuse the base state and the departure from it into one latent.
        The residual sits beside the anchor rather than being added to
        it, because shared + (E - shared) is E and the split cancels.
        """
        total = self.fusions[modality](
            torch.cat([shared, residual], dim=-1)
        )
        if self.l2_norm:
            return F.normalize(total, p=2, dim=-1)
        return total

    def replay_latent(self, modality, shared):
        """
        A base protein on the query pathway: its anchor with a zero
        departure, so replay still constrains a fused decoder.
        """
        if self.disentangle_method != "subtract":
            return shared
        return self.fuse(modality, shared, torch.zeros_like(shared))

    def encode_subtract(self, modality, x, anchor, has_anchor):
        """
        The ablation: encode the query alone, subtract the anchor to get
        the specific residual D, and fuse [anchor, D] with an MLP. No
        contrast block, no gate, no estimator. ||D|| is in [0, 2] and
        serves as the effect score; the logit is a placeholder.
        """
        h = self.trunks[modality](x)
        encoded = F.normalize(
            self.shared_heads[modality](h),
            p=2,
            dim=-1,
        )
        flag = has_anchor.unsqueeze(-1)
        # a protein the base never measured has nothing to subtract
        # from, so its departure is zero
        shared = torch.where(flag, anchor, encoded)
        specific = encoded - shared
        latent = self.fuse(modality, shared, specific)
        gate = specific.norm(p=2, dim=-1, keepdim=True)
        direction = F.normalize(specific, p=2, dim=-1)
        logit = torch.zeros_like(gate)
        return encoded, direction, gate, specific, latent, logit

    def encode(self, modality, x, anchor, has_anchor):
        """
        Returns (predicted, direction, gate, specific, latent, logit).
        """
        if self.disentangle_method == "subtract":
            return self.encode_subtract(modality, x, anchor, has_anchor)
        h = self.trunks[modality](x)
        predicted = F.normalize(
            self.shared_heads[modality](h),
            p=2,
            dim=-1,
        )
        flag = has_anchor.unsqueeze(-1)
        shared = torch.where(flag, anchor, predicted)
        # the contrast block sees the anchor as well as the query input,
        # detached so the shared head's job stays separate
        contrast = self.contrasts[modality](
            torch.cat([h, shared.detach(), flag.float()], dim=-1)
        )
        direction = F.normalize(
            self.specific_heads[modality](contrast),
            p=2,
            dim=-1,
        )
        logit = self.gate_heads[modality](contrast)
        # capped strictly below pi/2 so cos(angle) stays away from zero
        # and a fully open gate is not an absorbing state
        angle = self.gate_angle_max * torch.sigmoid(logit)
        gate = torch.sin(angle)
        specific = gate * direction
        total = torch.cos(angle) * shared + specific
        latent = total
        if self.l2_norm:
            latent = F.normalize(total, p=2, dim=-1)
        return predicted, direction, gate, specific, latent, logit

    def decode(self, modality, z):
        return self.adapters[modality](self.decoders[modality](z))

    def replay(self, modality, z):
        return self.decoders[modality](z)

    def main_parameters(self):
        return [
            param
            for name, param in self.named_parameters()
            if param.requires_grad
            and not name.startswith(("clubs.", "mines."))
        ]
