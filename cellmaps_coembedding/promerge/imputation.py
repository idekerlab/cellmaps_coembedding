# Fill missing query modalities from the base or noisy inputs.

import numpy as np
import pandas as pd
import torch


@torch.no_grad()
def impute_cross_decoder(
    base_model,
    base_frames,
    query_frames,
    missing,
    device,
):
    """
    Push every available query modality through its base encoder and
    out through the base cross-decoder of the missing one, then
    average the estimates. Rows are restricted to the proteins the
    missing modality measured in the base context.
    """
    base_model.eval()
    sources = [mod for mod in query_frames if mod in base_frames]
    if not sources:
        raise ValueError(
            "cross_decoder imputation needs a query modality that the "
            "base context also has, found none"
        )
    target_index = list(base_frames[missing].index)
    target_set = set(target_index)
    width = int(base_frames[missing].shape[1])
    position = {protein: i for i, protein in enumerate(target_index)}
    total = np.zeros((len(target_index), width), dtype="float64")
    count = np.zeros((len(target_index), 1), dtype="float64")

    for mod in sources:
        frame = query_frames[mod]
        keep = [
            protein
            for protein in frame.index
            if protein in target_set
        ]
        if not keep:
            continue
        x = torch.tensor(
            frame.loc[keep].to_numpy(dtype="float32"),
            device=device,
        )
        _, latent = base_model.encode(mod, x)
        decoded = base_model.decode(missing, latent).cpu().numpy()
        decoded = decoded.astype("float64")
        rows = np.array(
            [position[protein] for protein in keep],
            dtype="int64",
        )
        np.add.at(total, rows, decoded)
        np.add.at(count, rows, 1.0)

    keep = count[:, 0] > 0
    index = [target_index[i] for i in np.flatnonzero(keep)]
    values = total[keep] / count[keep]
    frame = pd.DataFrame(
        values,
        index=index,
        columns=base_frames[missing].columns,
    )
    return frame, sources


def impute_mean_noise(query_frames, frac, seed):
    """
    The published fallback: copy the query modality with the most
    proteins and add Gaussian noise at frac of each column's standard
    deviation.
    """
    source = max(query_frames, key=lambda mod: len(query_frames[mod]))
    frame = query_frames[source]
    rng = np.random.default_rng(seed)
    values = frame.to_numpy(dtype="float64")
    scale = frac * values.std(axis=0, keepdims=True)
    noisy = values + rng.normal(
        loc=0.0,
        scale=np.maximum(scale, 1e-12),
        size=values.shape,
    )
    frame = pd.DataFrame(
        noisy,
        index=frame.index,
        columns=frame.columns,
    )
    return frame, [source]
