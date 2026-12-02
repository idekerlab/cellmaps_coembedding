import math

import pandas as pd
import torch

from .base_training import load_base as load_base_model
from .base_training import train_base
from .data import AnchorSet, ContextData, procrustes_align
from .imputation import impute_cross_decoder, impute_mean_noise
from .inference import (
    encode_base,
    encode_query,
    reconstruct_base,
    reconstruct_query,
)
from .outputs import write_context, write_snapshot
from .query_training import train_query
from .training_utils import set_seed


def fit_predict(
    resultsdir,
    modality_data,
    modality_names,
    latent_dim=128,
    contexts=None,
    modalities=None,
    cond_str_list=None,
    mod_str_list=None,
    lambda_disentangle=None,
    lambda_triplet_disentangle=None,
    **params
):
    """
    Train ProMERGE and yield [protein, v1, ..., vd] per query.

    Supply one name per input as MODALITY-CONTEXT. The first context
    is the anchor and the default pair is ("base", "query"). The
    optional modalities list specifies the training order.
    """
    if contexts is not None and cond_str_list is not None:
        raise ValueError("Specify either contexts or cond_str_list")
    if modalities is not None and mod_str_list is not None:
        raise ValueError("Specify either modalities or mod_str_list")
    if contexts is None:
        contexts = cond_str_list
    if contexts is None:
        contexts = ("base", "query")
    if modalities is None:
        modalities = mod_str_list

    if lambda_disentangle is not None:
        params.setdefault("lambda_mi", lambda_disentangle)
    if lambda_triplet_disentangle is not None:
        params.setdefault("lambda_triplet", lambda_triplet_disentangle)

    contexts = tuple(contexts)
    frames = _context_frames(
        modality_data, modality_names, contexts, modalities
    )
    yield from _ProMERGERun(
        frames=frames,
        contexts=contexts,
        outdir=resultsdir,
        latent_dim=latent_dim,
        **params
    ).run()


def _context_frames(data, names, contexts, modalities):
    if len(data) != len(names):
        raise ValueError("Provide one name per ProMERGE input")
    if not contexts or len(set(contexts)) != len(contexts):
        raise ValueError("Provide distinct ProMERGE contexts")

    frames = {context: {} for context in contexts}
    modality_order = dict.fromkeys(modalities or ())
    for rows, name in zip(data, names):
        matches = []
        for context in contexts:
            for separator in ("-", "_"):
                suffix = f"{separator}{context}"
                if name.endswith(suffix):
                    modality = name[:-len(suffix)]
                    if not modalities or modality in modality_order:
                        matches.append((modality, context))
        if len(matches) != 1:
            raise ValueError(
                f"Use MODALITY-CONTEXT for input {name!r} and specify "
                "its context and any ambiguous modality"
            )

        modality, context = matches[0]
        for label in (modality, context):
            if not label or label in (".", "..") or any(
                char in label for char in ("/", "\\", "\0")
            ):
                raise ValueError(f"Invalid ProMERGE label {label!r}")
        if modality in frames[context]:
            raise ValueError(
                f"Duplicate ProMERGE input for {modality}-{context}"
            )
        frame = pd.DataFrame(
            [row[1:] for row in rows],
            index=[row[0] for row in rows],
            dtype="float64",
        )
        if frame.empty or not frame.index.is_unique:
            raise ValueError(
                f"Input {name!r} needs embeddings and unique IDs"
            )
        frame.index.name = "id"
        frames[context][modality] = frame
        modality_order.setdefault(modality, None)

    for context, group in frames.items():
        if not group:
            raise ValueError(
                f"No ProMERGE input for context {context!r}"
            )
    return {
        context: {
            mod: group[mod] for mod in modality_order if mod in group
        }
        for context, group in frames.items()
    }


class _ProMERGERun:
    def __init__(
        self,
        frames,
        contexts,
        outdir,
        latent_dim=128,

        n_epochs=900,
        batch_size=64,
        learn_rate=1e-3,
        hidden_size_1=512,
        hidden_size_2=256,
        dropout=0.0,
        l2_norm=True,
        triplet_margin=0.5,
        grad_clip=5.0,

        lambda_reconstruction=1.0,
        lambda_replay=5.0,
        lambda_triplet=0.2,
        lambda_shared_anchor=1.0,
        lambda_mi=0.1,
        lambda_var=1.0,
        lambda_mean=1.0,
        lambda_gate=0.03,
        gate_ramp_floor=0.1,

        gate_target=0.9,
        gate_control_rate=1.0,
        gate_lambda_min=1e-4,
        gate_lambda_max=1.0,
        gate_target_patience=50,

        gate_angle_max=1.2,
        recalibrate_full=True,
        align_inputs="procrustes",
        align_min_shared=None,

        club_hidden=256,
        club_learn_rate=None,
        club_warmup_epochs=20,
        club_grad_clip=5.0,
        club_logvar_min=-7.0,
        club_logvar_max=2.0,
        club_min_batch=4,

        mine_hidden=256,
        mine_learn_rate=None,
        mine_warmup_epochs=20,
        mine_grad_clip=5.0,
        mine_min_batch=8,
        mine_clamp=5.0,
        mine_ema_decay=0.99,
        mine_steps_per_batch=3,
        mine_sat_warn_frac=0.8,

        ramp_epochs=60,

        disentangle_method="CLUB",

        base_only=False,
        load_base=None,

        impute_method="cross_decoder",
        impute_mi_weight=0.0,
        impute_noise_frac=0.05,

        save_update_epochs=False,
        save_epoch=300,

        seed=None,
        log_every=25,
    ):
        if outdir is None:
            raise ValueError("resultsdir is required")
        if base_only and load_base is not None:
            raise ValueError(
                "base_only trains the base, load_base skips training it"
            )
        if base_only:
            if not contexts or len(contexts) != 1:
                raise ValueError(
                    "base_only takes the base context and nothing else"
                )
        elif not contexts or len(contexts) < 2:
            raise ValueError(
                "contexts needs the base first and at least one query"
            )
        impute_methods = ("cross_decoder", "mean_noise", "none")
        if impute_method not in impute_methods:
            raise ValueError(
                f"impute_method must be one of {impute_methods}"
            )
        disentangle_methods = ("CLUB", "MINE", "subtract")
        if disentangle_method not in disentangle_methods:
            raise ValueError(
                "disentangle_method must be one of "
                f"{disentangle_methods}"
            )
        align_methods = ("procrustes", "none")
        if align_inputs not in align_methods:
            raise ValueError(
                f"align_inputs must be one of {align_methods}"
            )
        if mine_clamp <= 0:
            raise ValueError(
                "mine_clamp bounds the critic, so it must be positive"
            )
        if not 0.0 < mine_ema_decay < 1.0:
            raise ValueError(
                "mine_ema_decay is a decay rate, so it must be "
                "in (0, 1)"
            )
        if mine_steps_per_batch < 1:
            raise ValueError("mine_steps_per_batch must be at least 1")
        # the marginal term is a log-mean-exp over the batch whose bias
        # falls as 1/n, so a handful of proteins does not estimate it
        if mine_min_batch < 4:
            raise ValueError(
                "mine_min_batch below 4 leaves log E[e^T] estimated "
                "from too few samples for the bound to mean anything"
            )
        if save_epoch < 1:
            raise ValueError(
                "save_epoch is an epoch interval, so it must be "
                "at least 1"
            )
        if not 0.0 < gate_angle_max <= 0.5 * math.pi:
            raise ValueError("gate_angle_max must be in (0, pi/2]")
        if gate_target is not None and not 0.0 < gate_target < 1.0:
            raise ValueError(
                "gate_target is a mean sigmoid, so it must be in (0, 1)"
            )

        if align_min_shared is None:
            align_min_shared = latent_dim
        # both estimators learn at half the main rate; the MINE critic
        # also gets more steps per batch because separating joint from
        # shuffled pairs is a harder fit than a diagonal Gaussian
        if club_learn_rate is None:
            club_learn_rate = 0.5 * learn_rate
        if mine_learn_rate is None:
            mine_learn_rate = 0.5 * learn_rate

        self._frames = frames
        self._contexts = contexts
        self._outdir = outdir
        self._base_only = base_only
        self._load_base = load_base
        self._impute_method = impute_method
        self._impute_noise_frac = impute_noise_frac
        self._align_inputs = align_inputs
        self._align_min_shared = align_min_shared
        self._seed = seed
        self._params = {
            "latent_dim": latent_dim,
            "n_epochs": n_epochs,
            "batch_size": batch_size,
            "learn_rate": learn_rate,
            "hidden_size_1": hidden_size_1,
            "hidden_size_2": hidden_size_2,
            "dropout": dropout,
            "l2_norm": l2_norm,
            "triplet_margin": triplet_margin,
            "grad_clip": grad_clip,
            "lambda_reconstruction": lambda_reconstruction,
            "lambda_replay": lambda_replay,
            "lambda_triplet": lambda_triplet,
            "lambda_shared_anchor": lambda_shared_anchor,
            "lambda_mi": lambda_mi,
            "lambda_var": lambda_var,
            "lambda_mean": lambda_mean,
            "lambda_gate": lambda_gate,
            "gate_ramp_floor": gate_ramp_floor,
            "gate_target": gate_target,
            "gate_control_rate": gate_control_rate,
            "gate_lambda_min": gate_lambda_min,
            "gate_lambda_max": gate_lambda_max,
            "gate_target_patience": gate_target_patience,
            "gate_angle_max": gate_angle_max,
            "recalibrate_full": recalibrate_full,
            "club_hidden": club_hidden,
            "club_learn_rate": club_learn_rate,
            "club_warmup_epochs": club_warmup_epochs,
            "club_grad_clip": club_grad_clip,
            "club_logvar_min": club_logvar_min,
            "club_logvar_max": club_logvar_max,
            "club_min_batch": club_min_batch,
            "mine_hidden": mine_hidden,
            "mine_learn_rate": mine_learn_rate,
            "mine_warmup_epochs": mine_warmup_epochs,
            "mine_grad_clip": mine_grad_clip,
            "mine_min_batch": mine_min_batch,
            "mine_clamp": mine_clamp,
            "mine_ema_decay": mine_ema_decay,
            "mine_steps_per_batch": mine_steps_per_batch,
            "mine_sat_warn_frac": mine_sat_warn_frac,
            "ramp_epochs": ramp_epochs,
            "disentangle_method": disentangle_method,
            "impute_mi_weight": impute_mi_weight,
            "save_update_epochs": save_update_epochs,
            "save_epoch": save_epoch,
            "log_every": log_every,
        }

    def run(self):
        """
        Train the base context, then each query context against it,
        and yield [protein, v1, ..., vd] rows of every query's combined
        latent in order. A base_only run writes the base and yields
        nothing.
        """
        set_seed(self._seed)
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        base = self._contexts[0]
        queries = self._contexts[1:]
        method = self._params["disentangle_method"]

        print(
            f"ProMERGE on {device}, base {base}, queries {queries}, "
            f"disentangle by {method}"
        )
        if method == "MINE":
            weight = self._params["lambda_mi"]
            print(
                f"MINE: lambda_mi={weight:.3g}. The default weight "
                "was tuned for CLUB. Check gate_open and "
                "per-modality mine_raw values in the training log."
            )
        base_frames = self._frames[base]

        # stage 1, the anchor
        base_data = ContextData(
            base,
            base_frames,
            imputed=[],
            device=device,
        )
        n_base = len(base_data.proteins)

        if self._load_base is None:
            print(f"stage 1: base context {base}, {n_base} proteins")

            def snapshot_base(model, epoch):
                write_snapshot(
                    outdir=self._outdir,
                    data=base_data,
                    model=model,
                    epoch=epoch,
                    latents=encode_base(model, base_data),
                    specifics=None,
                    l2_norm=self._params["l2_norm"],
                )

            base_model, base_log = train_base(
                base_data,
                self._params,
                device,
                snapshot=snapshot_base,
            )
            base_latents = encode_base(base_model, base_data)
            reconstructions = reconstruct_base(base_model, base_data)
            write_context(
                outdir=self._outdir,
                data=base_data,
                model=base_model,
                log=base_log,
                latents=base_latents,
                reconstructions=reconstructions,
                specifics=None,
                base_proteins=None,
                l2_norm=self._params["l2_norm"],
            )
        else:
            # nothing under {load_base}/{base}/ is rewritten
            base_model = load_base_model(
                self._load_base,
                base,
                base_data,
                self._params,
                device,
            )
            base_latents = encode_base(base_model, base_data)
            print(
                f"stage 1: base context {base}, {n_base} proteins, "
                f"loaded from {self._load_base}, not trained"
            )

        if self._base_only:
            return

        base_proteins = set(base_data.proteins)
        base_tensors = {
            mod: torch.tensor(
                frame.to_numpy(dtype="float32"),
                device=device,
            )
            for mod, frame in base_latents.items()
        }

        for context in queries:
            query_frames = self._frames[context]

            # the two contexts' embeddings share no axes and every
            # later step assumes one frame, so rotate before reading
            # the anchor
            query_frames = self._align_to_base(
                context,
                base_frames,
                query_frames,
            )
            query_frames, imputed = self._fill_missing(
                context,
                base_model,
                base_frames,
                query_frames,
                device,
            )
            query_data = ContextData(
                context,
                query_frames,
                imputed,
                device=device,
            )
            anchors = AnchorSet(
                frames={
                    mod: base_latents[mod]
                    for mod in query_data.modalities
                    if mod in base_latents
                },
                proteins=query_data.proteins,
                latent_dim=self._params["latent_dim"],
                device=device,
            )
            print(
                f"stage 2: query context {context}, "
                f"{len(query_data.proteins)} proteins, "
                f"anchored modalities {anchors.modalities}"
            )
            # a base decoder is reusable only where the query modality
            # has the base's input width; mean_noise imputation copies
            # another modality's columns, so those get a fresh decoder
            reusable = []
            for mod in query_data.modalities:
                width = query_data.input_dims[mod]
                if base_data.input_dims.get(mod) == width:
                    reusable.append(mod)

            def snapshot_query(
                model,
                epoch,
                query_data=query_data,
                anchors=anchors,
            ):
                latents, specifics = encode_query(
                    model=model,
                    data=query_data,
                    anchors=anchors,
                    latent_dim=self._params["latent_dim"],
                    device=device,
                )
                write_snapshot(
                    outdir=self._outdir,
                    data=query_data,
                    model=model,
                    epoch=epoch,
                    latents=latents,
                    specifics=specifics,
                    l2_norm=self._params["l2_norm"],
                )

            query_model, query_log = train_query(
                data=query_data,
                anchors=anchors,
                base_decoders={
                    mod: base_model.decoders[mod]
                    for mod in reusable
                },
                replay={
                    mod: (base_data.x[mod], base_tensors[mod])
                    for mod in reusable
                },
                params=self._params,
                device=device,
                snapshot=snapshot_query,
            )
            query_latents, query_specifics = encode_query(
                model=query_model,
                data=query_data,
                anchors=anchors,
                latent_dim=self._params["latent_dim"],
                device=device,
            )
            reconstructions = reconstruct_query(
                model=query_model,
                data=query_data,
                anchors=anchors,
                latent_dim=self._params["latent_dim"],
                device=device,
            )
            combined = write_context(
                outdir=self._outdir,
                data=query_data,
                model=query_model,
                log=query_log,
                latents=query_latents,
                reconstructions=reconstructions,
                specifics=query_specifics,
                base_proteins=base_proteins,
                l2_norm=self._params["l2_norm"],
            )

            values = combined.to_numpy()
            for position, protein in enumerate(combined.index):
                row = [protein]
                row.extend(values[position])
                yield row

    def _align_to_base(self, context, base_frames, query_frames):
        """
        Rotate each query modality onto its base counterpart. The map
        is orthogonal, so no cosine inside the query context changes.
        """
        if self._align_inputs == "none":
            return query_frames
        aligned = dict(query_frames)
        for mod, frame in query_frames.items():
            if mod not in base_frames:
                continue
            base_width = base_frames[mod].shape[1]
            if base_width != frame.shape[1]:
                print(
                    f"{context}: modality {mod} has {frame.shape[1]} "
                    f"columns against the base's {base_width}, "
                    "not aligned"
                )
                continue
            rotated, shared, before, after = procrustes_align(
                query_frame=frame,
                base_frame=base_frames[mod],
                min_shared=self._align_min_shared,
            )
            if rotated is None:
                print(
                    f"{context}: modality {mod} shares only {shared} "
                    "proteins with the base, fewer than the "
                    f"{self._align_min_shared} needed to fit a "
                    "rotation, not aligned"
                )
                continue
            aligned[mod] = rotated
            print(
                f"{context}: modality {mod} rotated onto the base over "
                f"{shared} shared proteins, mean paired cosine "
                f"{before:.4f} -> {after:.4f}"
            )
        return aligned

    def _fill_missing(
        self,
        context,
        base_model,
        base_frames,
        query_frames,
        device,
    ):
        """
        Impute each modality the base has but the query does not, from
        the base cross-decoders or by jittering a surviving modality,
        or drop it when impute_method is "none".
        """
        missing = [
            mod for mod in base_frames if mod not in query_frames
        ]
        if not missing:
            return query_frames, []
        if self._impute_method == "none":
            print(
                f"{context}: modalities {missing} have no query "
                "measurement, training without them"
            )
            return query_frames, []

        imputed = []
        available = dict(query_frames)
        weight = self._params["impute_mi_weight"]
        if weight <= 0:
            fate = "excluded from the mutual-information term"
        else:
            fate = (
                f"weighted {weight:.3g} in the mutual-information term"
            )
        for mod in missing:
            if self._impute_method == "cross_decoder":
                frame, sources = impute_cross_decoder(
                    base_model=base_model,
                    base_frames=base_frames,
                    query_frames=available,
                    missing=mod,
                    device=device,
                )
            else:
                frame, sources = impute_mean_noise(
                    query_frames=available,
                    frac=self._impute_noise_frac,
                    seed=self._seed,
                )
            query_frames[mod] = frame
            imputed.append(mod)
            print(
                f"{context}: modality {mod} has no query measurement, "
                f"imputed by {self._impute_method} from {sources} over "
                f"{len(frame.index)} proteins, {fate}"
            )
        return query_frames, imputed
