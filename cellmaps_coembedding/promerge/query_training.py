# Stage 2: train a query against frozen base anchors.

import math
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import anchor_batch
from .diagnostics import (
    CollapseGuard,
    LatentGeometry,
    fusion_diagnostics,
    geometry_record,
    nan_mean,
    report_epoch,
    scalar,
    summarise,
    warn_degenerate,
)
from .losses import (
    cosine_distance,
    gate_penalty,
    mean_offset_penalty,
    mean_terms,
    triplet_loss,
    variance_penalty,
    variance_target,
)
from .query_model import QueryCoEmbed
from .training_utils import (
    epoch_batches,
    ramp_weight,
    snapshot_due,
)


def train_query(
    data,
    anchors,
    base_decoders,
    replay,
    params,
    device,
    snapshot=None,
):
    """
    Stage 2: encode a query context against the frozen base anchors.
    params["disentangle_method"] picks the branch: CLUB and MINE differ
    only in the mutual-information estimator, and subtract drops the
    estimator, the gate and its controller and fuses [anchor, residual]
    with an MLP instead.
    """
    subtract = params["disentangle_method"] == "subtract"
    mine = params["disentangle_method"] == "MINE"
    # the two estimators keep separate knobs, so a CLUB run consumes
    # exactly the random numbers it did before the MINE branch existed
    prefix = "mine" if mine else "club"
    tune = {
        key: params[f"{prefix}_{key}"]
        for key in (
            "hidden",
            "learn_rate",
            "warmup_epochs",
            "grad_clip",
            "min_batch",
        )
    }
    model = QueryCoEmbed(
        input_dims=data.input_dims,
        latent_dim=params["latent_dim"],
        hidden_1=params["hidden_size_1"],
        hidden_2=params["hidden_size_2"],
        dropout=params["dropout"],
        l2_norm=params["l2_norm"],
        base_decoders=base_decoders,
        gate_angle_max=params["gate_angle_max"],
        recalibrate_full=params["recalibrate_full"],
        disentangle_method=params["disentangle_method"],
    ).to(device)

    # a modality gets a mutual-information term only with a base anchor
    # and a non-zero weight; subtract leaves the dict empty, which
    # switches off the whole estimator path
    mi_weight = {}
    candidates = [] if subtract else data.modalities
    for mod in candidates:
        if mod not in anchors.modalities:
            continue
        weight = 1.0
        if mod in data.imputed:
            weight = params["impute_mi_weight"]
        if weight <= 0:
            continue
        mi_weight[mod] = weight
        if mine:
            model.add_mine(
                modality=mod,
                hidden_dim=tune["hidden"],
                clamp=params["mine_clamp"],
                ema_decay=params["mine_ema_decay"],
            )
        else:
            model.add_club(
                modality=mod,
                hidden_dim=tune["hidden"],
                logvar_min=params["club_logvar_min"],
                logvar_max=params["club_logvar_max"],
            )
    model = model.to(device)

    main_params = model.main_parameters()
    optimizer = torch.optim.Adam(main_params, lr=params["learn_rate"])
    estimators = model.estimators()
    mi_optimizer = None
    if len(mi_weight) > 0:
        mi_optimizer = torch.optim.Adam(
            estimators.parameters(),
            lr=tune["learn_rate"],
        )

    latent_dim = params["latent_dim"]
    var_target = variance_target(latent_dim, params["l2_norm"])
    guard = CollapseGuard(
        params,
        data.modalities,
        watch_gate=not subtract,
    )
    # Start controlled gate weights at the floor to avoid saturating
    # shut logits. lambda_gate is the fixed weight otherwise.
    controlled = params["gate_target"] is not None
    if controlled:
        gate_lambda = params["gate_lambda_min"]
    else:
        gate_lambda = params["lambda_gate"]
    stuck = 0
    gate_best = float("-inf")
    records = []
    warned = set()

    for epoch in range(params["n_epochs"]):
        model.train()
        acc = defaultdict(list)
        geometry = {
            mod: LatentGeometry(latent_dim, device)
            for mod in data.modalities
        }
        # reconstruction and the anchor terms set the geometry first;
        # the triplet and mutual-information pressures fade in
        ramp = ramp_weight(epoch, params["ramp_epochs"])
        if controlled:
            gate_weight = gate_lambda
        else:
            floor = params["gate_ramp_floor"]
            gate_weight = params["lambda_gate"] * max(floor, ramp)
        batches = epoch_batches(
            len(data.proteins),
            params["batch_size"],
            device,
        )
        for batch in batches:
            anchor = {}
            anchor_mask = {}
            for mod in data.modalities:
                anchor[mod], anchor_mask[mod] = anchor_batch(
                    anchors,
                    mod,
                    batch,
                    latent_dim,
                    device,
                )

            x = {}
            mask = {}
            predicted = {}
            specific = {}
            direction = {}
            gate = {}
            latent = {}
            gate_logit = {}
            for mod in data.modalities:
                x[mod], mask[mod] = data.batch_inputs(mod, batch)
                encoded = model.encode(
                    mod,
                    x[mod],
                    anchor[mod],
                    anchor_mask[mod],
                )
                predicted[mod], direction[mod], gate[mod] = encoded[:3]
                specific[mod] = encoded[3]
                latent[mod], gate_logit[mod] = encoded[4], encoded[5]

            # fit the estimator's own network on detached directions in
            # its own optimizer before the estimate is read off for the
            # encoder; the MINE critic gets mine_steps_per_batch updates
            if mi_optimizer is not None:
                steps = params["mine_steps_per_batch"] if mine else 1
                for _ in range(steps):
                    aux = []
                    for mod in mi_weight:
                        both = mask[mod] & anchor_mask[mod]
                        if int(both.sum()) < tune["min_batch"]:
                            continue
                        z = direction[mod][both].detach()
                        s = anchor[mod][both]
                        if mine:
                            value, _ = model.mines[mod].estimate(
                                z,
                                s,
                                update_ema=True,
                            )
                            aux.append(-value)
                        else:
                            club = model.clubs[mod]
                            loglik = club.loglik(z, s).mean()
                            aux.append(-loglik / latent_dim)
                    if not aux:
                        break
                    mi_optimizer.zero_grad(set_to_none=True)
                    torch.stack(aux).mean().backward()
                    nn.utils.clip_grad_norm_(
                        estimators.parameters(),
                        tune["grad_clip"],
                    )
                    mi_optimizer.step()

            # the estimate of I(specific direction; base anchor)
            mi = []
            for mod in mi_weight:
                both = mask[mod] & anchor_mask[mod]
                if int(both.sum()) < tune["min_batch"]:
                    continue
                z = direction[mod][both]
                s = anchor[mod][both]
                if mine:
                    # the EMA is advanced by the critic's own steps only
                    value, saturation = model.mines[mod].estimate(
                        z,
                        s,
                        update_ema=False,
                    )
                    acc[f"{mod}_mine_raw"].append(scalar(value))
                    acc[f"{mod}_mine_sat"].append(scalar(saturation))
                    acc[f"{mod}_mine_ema"].append(
                        float(model.mines[mod].ema)
                    )
                    # floored at zero: a lower bound below zero means
                    # the critic is beaten, not that the dependence is
                    # gone. Not divided by latent_dim, T is a scalar
                    term = F.relu(value)
                    acc[f"{mod}_mine"].append(scalar(term))
                else:
                    bound, matched, var = model.clubs[mod].bound(z, s)
                    acc[f"{mod}_club"].append(scalar(bound))
                    loglik = scalar(matched.mean()) / latent_dim
                    acc[f"{mod}_club_ll"].append(loglik)
                    acc[f"{mod}_club_var"].append(scalar(var.mean()))
                    term = bound / latent_dim
                if epoch >= tune["warmup_epochs"]:
                    mi.append(mi_weight[mod] * term)

            # the shared head predicts the anchor, which stands in for
            # a protein the base never measured
            shared_anchor = []
            for mod in data.modalities:
                both = mask[mod] & anchor_mask[mod]
                if not bool(both.any()):
                    continue
                gap = cosine_distance(
                    predicted[mod][both],
                    anchor[mod][both],
                )
                shared_anchor.append(gap.mean())

            recon = []
            for source in data.modalities:
                for target in data.modalities:
                    both = mask[source] & mask[target]
                    if not bool(both.any()):
                        continue
                    out = model.decode(target, latent[source])
                    term = cosine_distance(out[both], x[target][both])
                    term = term.mean()
                    recon.append(term)
                    acc[f"{target}_recon"].append(scalar(term))

            # the decoder must still turn a base anchor back into the
            # base input, which stops it relearning the query state of
            # a protein and leaving the gate shut
            replay_terms = []
            for mod, (base_x, base_s) in replay.items():
                n_rows = min(params["batch_size"], len(base_x))
                rows = torch.randint(
                    len(base_x),
                    (n_rows,),
                    device=device,
                )
                replayed = model.replay_latent(mod, base_s[rows])
                out = model.replay(mod, replayed)
                term = cosine_distance(out, base_x[rows]).mean()
                replay_terms.append(term)
                acc[f"{mod}_replay"].append(scalar(term))

            # query modalities are aligned on the specific direction,
            # weighted by both gates since aligning effect directions
            # only means anything where both modalities report one
            triplet = []
            for first in data.modalities:
                for second in data.modalities:
                    if first == second:
                        continue
                    both = mask[first] & mask[second]
                    if not bool(both.any()):
                        continue
                    negatives, neg_positions = data.sample_negatives(
                        second,
                        batch[both],
                    )
                    neg_anchor, neg_has = anchor_batch(
                        anchors,
                        second,
                        neg_positions,
                        latent_dim,
                        device,
                    )
                    neg_direction = model.encode(
                        second,
                        negatives,
                        neg_anchor,
                        neg_has,
                    )[1]
                    pair_weight = gate[first][both] * gate[second][both]
                    pair_weight = pair_weight.detach()
                    triplet.append(
                        triplet_loss(
                            direction[first][both],
                            direction[second][both],
                            neg_direction,
                            params["triplet_margin"],
                            pair_weight.squeeze(-1),
                        )
                    )

            # shrinking the gate is the prior that a protein sits at its
            # base state until the query data pays for moving it
            variance = []
            offset = []
            gate_size = []
            gate_open = []
            gate_value = []
            for mod in data.modalities:
                if not bool(mask[mod].any()):
                    continue
                chosen = mask[mod]
                if not subtract:
                    logits = gate_logit[mod][chosen]
                    gate_size.append(gate_penalty(logits))
                    # the share of its range the gate is opened to,
                    # which does not move with gate_angle_max
                    opened = torch.sigmoid(logits).mean()
                    gate_open.append(float(opened.detach()))
                gate_value.append(scalar(gate[mod][chosen].mean()))
                if subtract:
                    both = chosen & anchor_mask[mod]
                    if bool(both.any()):
                        fusion_diagnostics(
                            model,
                            mod,
                            anchor[mod],
                            predicted[mod],
                            specific[mod],
                            latent[mod],
                            anchor_mask[mod],
                            both,
                            acc,
                        )
                if int(chosen.sum()) >= 2:
                    picked = latent[mod][chosen]
                    term = variance_penalty(picked, var_target)
                    variance.append(term)
                    offset.append(mean_offset_penalty(picked))
                    geometry[mod].update(picked)

            recon_term = mean_terms(recon, device)
            replay_term = mean_terms(replay_terms, device)
            triplet_term = mean_terms(triplet, device)
            shared_term = mean_terms(shared_anchor, device)
            mi_term = mean_terms(mi, device)
            variance_term = mean_terms(variance, device)
            offset_term = mean_terms(offset, device)
            gate_term = mean_terms(gate_size, device)
            total = (
                params["lambda_reconstruction"] * recon_term
                + params["lambda_replay"] * replay_term
                + params["lambda_shared_anchor"] * shared_term
                + params["lambda_var"] * variance_term
                + params["lambda_mean"] * offset_term
                + (0.0 if subtract else gate_weight) * gate_term
                + ramp * params["lambda_triplet"] * triplet_term
                + ramp * params["lambda_mi"] * mi_term
            )

            optimizer.zero_grad(set_to_none=True)
            total.backward()
            nn.utils.clip_grad_norm_(main_params, params["grad_clip"])
            optimizer.step()
            if mi_optimizer is not None:
                mi_optimizer.zero_grad(set_to_none=True)

            acc["total"].append(scalar(total))
            acc["recon"].append(scalar(recon_term))
            acc["replay"].append(scalar(replay_term))
            acc["triplet"].append(scalar(triplet_term))
            acc["shared_anchor"].append(scalar(shared_term))
            acc["mi"].append(scalar(mi_term))
            acc["var"].append(scalar(variance_term))
            acc["mean_offset"].append(scalar(offset_term))
            acc["gate"].append(nan_mean(gate_value))
            if not subtract:
                acc["gate_prior"].append(scalar(gate_term))
                acc["gate_weight"].append(gate_weight)
                acc["gate_controlled"].append(float(controlled))
                acc["gate_open"].append(nan_mean(gate_open))
            acc["ramp"].append(ramp)
            for mod in data.modalities:
                if bool(mask[mod].any()):
                    chosen = mask[mod]
                    norm = latent[mod][chosen].norm(p=2, dim=-1).mean()
                    acc[f"{mod}_latent_norm"].append(scalar(norm))
                    gate_mean = gate[mod][chosen].mean()
                    acc[f"{mod}_gate"].append(scalar(gate_mean))

        record = summarise(epoch, acc)
        record.update(geometry_record(geometry))
        if not subtract:
            record["gate_lambda"] = gate_lambda
        records.append(record)
        report_epoch(data.context, epoch, record, params)
        warn_degenerate(record, mi_weight, params, warned)
        # Write scheduled snapshots before reporting collapse warnings.
        if snapshot is not None and snapshot_due(params, epoch):
            snapshot(model, epoch)
        guard.check(record, epoch, data.context)

        # dual ascent: the weight rises while the gate sits above its
        # target and falls below it, multiplicatively because the
        # useful range spans decades
        if controlled and not subtract:
            error = record.get("gate_open", float("nan"))
            error = error - params["gate_target"]
            if math.isfinite(error):
                scaled = gate_lambda * math.exp(
                    params["gate_control_rate"] * error
                )
                gate_lambda = float(
                    np.clip(
                        scaled,
                        params["gate_lambda_min"],
                        params["gate_lambda_max"],
                    )
                )
            # the controller can only remove pressure, so a target above
            # the level reconstruction sustains is unreachable; warn
            # once a gate with the weight at its floor stops improving
            at_floor = gate_lambda <= params["gate_lambda_min"]
            if at_floor and error < -0.02:
                observed = record.get("gate_open", float("nan"))
                improved = observed > gate_best + 0.005
                if math.isfinite(observed) and improved:
                    gate_best = observed
                    stuck = 0
                else:
                    stuck += 1
                patience = params["gate_target_patience"]
                if stuck >= patience and "target" not in warned:
                    warned.add("target")
                    target = params["gate_target"]
                    print(
                        f"WARNING {data.context} epoch {epoch}: "
                        f"gate_target {target:.3f} is above the level "
                        "reconstruction sustains on its own (gate_open "
                        f"{observed:.3f} with the gate weight already "
                        f"at its floor for {stuck} epochs). Lower "
                        "gate_target, or accept the unpenalised level"
                    )
            else:
                stuck = 0

    return model, pd.DataFrame(records)
