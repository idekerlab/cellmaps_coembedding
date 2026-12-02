# Latent geometry, collapse guards, and training reports.

import math
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F


def nan_mean(values):
    return float(np.mean(values)) if values else float("nan")


def scalar(value):
    return float(value.detach())


class LatentGeometry:
    """
    Running first and second moments of one modality's latents over an
    epoch, for the collapse no loss term can see: a cloud with almost
    no spread and a large common direction.
    """

    def __init__(self, dim, device):
        self.total = torch.zeros(dim, device=device)
        self.gram = torch.zeros(dim, dim, device=device)
        self.count = 0

    def update(self, z):
        z = z.detach()
        self.total += z.sum(dim=0)
        self.gram += z.t() @ z
        self.count += z.shape[0]

    def summary(self):
        if self.count < 2:
            return {}
        mean = self.total / self.count
        cov = self.gram / self.count - torch.outer(mean, mean)
        eig = torch.linalg.eigvalsh(cov).clamp_min(0.0).flip(0)
        share = eig / eig.sum().clamp_min(1e-12)
        keep = share[share > 1e-12]
        return {
            "mean_norm": float(mean.norm(p=2)),
            "top3": float(share[:3].sum()),
            "eff_rank": float((-(keep * keep.log()).sum()).exp()),
        }


@torch.no_grad()
def fusion_diagnostics(
    model,
    mod,
    anchor,
    predicted,
    specific,
    latent,
    has,
    both,
    acc,
):
    """
    How the subtract fusion can degenerate, measured by re-running it
    on a counterfactual residual slot and taking the cosine against the
    true latent: no_residual fuses [shared, 0], sum_only fuses
    [shared + D, 0] and shuffled fuses [shared, D[perm]]. Near 1 means
    the residual, the split, or the residual's content is ignored.
    shuffled holds every norm fixed, so it separates "D is ignored"
    from "D is small".
    """
    flag = has.unsqueeze(-1)
    shared = torch.where(flag, anchor, predicted)[both]
    residual = specific[both]
    reference = latent[both]
    zero = torch.zeros_like(residual)
    perm = torch.randperm(len(residual), device=residual.device)
    fused = (
        ("no_residual", model.fuse(mod, shared, zero)),
        ("sum_only", model.fuse(mod, shared + residual, zero)),
        ("shuffled", model.fuse(mod, shared, residual[perm])),
    )
    for name, value in fused:
        cosine = F.cosine_similarity(reference, value, dim=-1).mean()
        acc[f"{mod}_fuse_{name}"].append(scalar(cosine))
    return acc


def geometry_record(geometry):
    record = {}
    for mod, tracker in geometry.items():
        for key, value in tracker.summary().items():
            record[f"{mod}_latent_{key}"] = value
    return record


def worst_top3(record, modalities):
    values = [
        record[f"{mod}_latent_top3"]
        for mod in modalities
        if f"{mod}_latent_top3" in record
    ]
    return max(values) if values else float("nan")


class CollapseGuard:
    # Always report persistent gate or latent collapse without stopping
    # training. Thresholds are internal and match the original defaults.

    def __init__(self, params, modalities, watch_gate):
        self.params = params
        self.modalities = modalities
        self.watch_gate = watch_gate
        self.strikes = defaultdict(int)
        self.gate_history = []
        self.warned = set()
        self._grace = 40
        self._patience = 20
        self._gate_min = 0.005
        self._gate_max = 0.95
        self._top3_max = 0.5
        self._drift_start = 150
        self._drift_window = 100
        self._drift_tol = 0.10

    def check_drift(self, epoch, context):
        """
        Warn once when gate_open drifts without settling onto its
        target. The effect score then depends on the training duration.
        """
        window = self._drift_window
        if "drift" in self.warned:
            return
        if epoch < self._drift_start:
            return
        if len(self.gate_history) <= window:
            return
        recent = self.gate_history[-window:]
        rise = recent[-1] - recent[0]
        tol = self._drift_tol
        if not math.isfinite(rise) or abs(rise) <= tol:
            return
        target = self.params.get("gate_target")
        if target is not None and abs(recent[-1] - target) <= tol:
            return
        self.warned.add("drift")
        print(
            f"WARNING {context} epoch {epoch}: gate_open moved "
            f"{rise:+.3f} over the last {window} epochs "
            f"({recent[0]:.3f} -> {recent[-1]:.3f}) and has not "
            "settled. The query-specific effect score depends on where "
            "training stops -- raise lambda_gate if it is still "
            "climbing, and check that n_epochs is long enough"
        )

    def check(self, record, epoch, context):
        """
        Print once per sustained collapse episode, allowing training
        to continue. Recovery resets the counter for a later episode.
        """
        if self.watch_gate:
            opened = record.get("gate_open", float("nan"))
            self.gate_history.append(opened)
            self.check_drift(epoch, context)
        if epoch < self._grace:
            self.strikes.clear()
            return
        patience = self._patience

        # gate_open is the fraction of its range the gate is opened to,
        # comparable across gate_angle_max settings
        if self.watch_gate:
            open_frac = record.get("gate_open", float("nan"))
            low = self._gate_min
            high = self._gate_max
            if math.isfinite(open_frac) and low <= open_frac <= high:
                self.strikes["gate"] = 0
            else:
                self.strikes["gate"] += 1
                if self.strikes["gate"] == patience:
                    print(
                        f"WARNING {context} epoch {epoch}: "
                        "the gate has sat at "
                        f"{open_frac:.4f} of its range for {patience} "
                        f"epochs, outside [{low:.3g}, {high:.3g}]. The "
                        "shared/specific split is not being made -- "
                        "raise lambda_gate if it is pinned open, "
                        "lower it or lengthen ramp_epochs if it is "
                        "pinned shut. Training continues"
                    )

        top3 = worst_top3(record, self.modalities)
        top3_max = self._top3_max
        if math.isfinite(top3) and top3 <= top3_max:
            self.strikes["rank"] = 0
        else:
            self.strikes["rank"] += 1
            if self.strikes["rank"] == patience:
                print(
                    f"WARNING {context} epoch {epoch}: three principal "
                    f"components carry {100.0 * top3:.1f}% of the "
                    f"latent variance and have done for {patience} "
                    "epochs. The embedding has collapsed -- raise "
                    "lambda_var and lambda_mean. Training continues"
                )


def summarise(epoch, acc):
    record = {"epoch": epoch}
    for key, values in acc.items():
        record[key] = nan_mean(values)
    return record


def report_epoch(context, epoch, record, params):
    every = params["log_every"]
    last = params["n_epochs"] - 1
    if epoch % every != 0 and epoch != last:
        return
    keys = (
        "total",
        "recon",
        "replay",
        "triplet",
        "shared_anchor",
        "mi",
        "gate",
        "gate_open",
    )
    fields = [key for key in keys if key in record]
    body = "  ".join(f"{key} {record[key]:.4f}" for key in fields)
    top3 = [
        value
        for key, value in record.items()
        if key.endswith("_latent_top3")
    ]
    if top3:
        body += f"  top3 {max(top3):.3f}"
    print(f"  {context} epoch {epoch}  {body}")


def warn_mine(record, mi_weight, params, warned):
    """
    Warn once per modality when the MINE critic reports a number that
    no longer tracks the representation: a term that never entered the
    loss, a non-finite estimate, a negative one (the critic is being
    beaten), or a critic saturating its squash. Checked only after the
    critic's warmup, before which it is untrained on purpose.
    """
    if record["epoch"] < params["mine_warmup_epochs"]:
        return
    for mod in mi_weight:
        if mod in warned:
            continue
        value = record.get(f"{mod}_mine_raw")
        saturation = record.get(f"{mod}_mine_sat", float("nan"))
        if value is None:
            warned.add(mod)
            min_batch = params["mine_min_batch"]
            print(
                f"WARNING {mod}: no batch had mine_min_batch "
                f"({min_batch}) proteins with both a measurement and a "
                "base anchor, so the mutual-information term never "
                "entered the loss. Lower mine_min_batch or raise "
                "batch_size"
            )
            continue
        if not math.isfinite(value):
            warned.add(mod)
            print(
                f"WARNING {mod}: the MINE estimate is not finite, it "
                "is no longer a bound on anything"
            )
            continue
        if value < 0:
            warned.add(mod)
            print(
                f"WARNING {mod}: the MINE estimate averaged "
                f"{value:.4g} over a whole epoch. A lower bound below "
                "zero means the critic is being beaten rather than "
                "that the dependence is gone, and the floored term "
                "contributes no gradient "
                "while it stays there -- give the critic more budget "
                "with mine_steps_per_batch or mine_learn_rate"
            )
            continue
        sat_warn = params["mine_sat_warn_frac"]
        if math.isfinite(saturation) and saturation >= sat_warn:
            warned.add(mod)
            print(
                f"WARNING {mod}: the MINE critic is scoring at "
                f"{saturation:.2f} of its squash bound. It still has "
                "gradient, tanh always does, but it can no longer "
                "sharpen the separation it reports -- raise mine_clamp "
                "or lower mine_learn_rate"
            )


def warn_degenerate(record, mi_weight, params, warned):
    """
    Warn once per modality when q(s|z) has collapsed or diverged, seen
    as a non-finite log-likelihood or a variance pinned at either
    clamp, after which the CLUB number means nothing. Delegates to
    warn_mine on the MINE branch.
    """
    if params["disentangle_method"] == "MINE":
        warn_mine(record, mi_weight, params, warned)
        return
    for mod in mi_weight:
        if mod in warned:
            continue
        loglik = record.get(f"{mod}_club_ll", float("nan"))
        variance = record.get(f"{mod}_club_var", float("nan"))
        finite = math.isfinite(loglik) and math.isfinite(variance)
        if not finite or variance <= 0:
            warned.add(mod)
            print(
                f"WARNING {mod}: q(s|z) is not finite, its CLUB "
                "estimate is meaningless"
            )
            continue
        logvar = math.log(variance)
        low = logvar <= params["club_logvar_min"] + 0.05
        high = logvar >= params["club_logvar_max"] - 0.05
        if low or high:
            warned.add(mod)
            edge = "lower" if low else "upper"
            print(
                f"WARNING {mod}: q(s|z) predicts variance at its "
                f"{edge} clamp ({variance:.4g}), the CLUB estimate "
                "is no longer trustworthy"
            )
