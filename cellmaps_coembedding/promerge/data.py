# Context inputs, frozen anchors, and alignment bookkeeping.

import numpy as np
import pandas as pd
import torch


def dense_batch(matrix, row_of, batch, width, device):
    """
    Lay a modality matrix out over the batch's protein slots, zero
    where the modality never measured the protein, and return the mask
    of measured rows.
    """
    rows = row_of[batch]
    mask = rows >= 0
    out = torch.zeros(len(batch), width, device=device)
    out[mask] = matrix[rows[mask]]
    return out, mask


def procrustes_align(query_frame, base_frame, min_shared):
    """
    Rotate a query modality onto its base counterpart by orthogonal
    Procrustes over the shared proteins. Independently trained
    embeddings share no axes, and every later step assumes one frame.
    Returns (frame, n_shared, cosine before, cosine after); the frame
    is None when fewer than min_shared proteins are shared.
    """
    shared = base_frame.index.intersection(query_frame.index)
    if len(shared) < min_shared:
        return None, len(shared), float("nan"), float("nan")
    a = query_frame.loc[shared].to_numpy(dtype="float64")
    b = base_frame.loc[shared].to_numpy(dtype="float64")
    left, _, right = np.linalg.svd(a.T @ b, full_matrices=False)
    rotation = left @ right
    aligned = query_frame.to_numpy(dtype="float64") @ rotation
    before = mean_paired_cosine(a, b)
    after = mean_paired_cosine(a @ rotation, b)
    frame = pd.DataFrame(
        aligned,
        index=query_frame.index,
        columns=query_frame.columns,
    )
    return frame, len(shared), before, after


def mean_paired_cosine(a, b):
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    b = b / np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return float((a * b).sum(axis=1).mean())


class ContextData:
    """
    Proteins, per-modality input matrices and the universe-position
    bookkeeping for one context.
    """

    def __init__(self, context, frames, imputed, device):
        self.context = context
        self.device = device
        self.frames = frames
        self.modalities = list(frames.keys())
        self.imputed = set(imputed)
        self.proteins = sorted(
            set().union(*(set(f.index) for f in frames.values()))
        )
        position = {
            protein: i for i, protein in enumerate(self.proteins)
        }
        self.x = {}
        self.row_of = {}
        self.pool_position = {}
        self.input_dims = {}
        for mod, frame in frames.items():
            self.input_dims[mod] = int(frame.shape[1])
            self.x[mod] = torch.tensor(
                frame.to_numpy(dtype="float32"),
                device=device,
            )
            pool = torch.tensor(
                [position[protein] for protein in frame.index],
                dtype=torch.long,
                device=device,
            )
            row = torch.full(
                (len(self.proteins),),
                -1,
                dtype=torch.long,
                device=device,
            )
            row[pool] = torch.arange(
                len(pool),
                dtype=torch.long,
                device=device,
            )
            self.pool_position[mod] = pool
            self.row_of[mod] = row

    def batch_inputs(self, modality, batch):
        return dense_batch(
            self.x[modality],
            self.row_of[modality],
            batch,
            self.input_dims[modality],
            self.device,
        )

    def sample_negatives(self, modality, positions):
        """
        Triplet negatives drawn from the whole modality rather than the
        batch, as rows plus the universe positions they sit at.
        """
        pool = self.pool_position[modality]
        picks = torch.randint(
            len(pool),
            (len(positions),),
            device=self.device,
        )
        clash = pool[picks] == positions
        picks[clash] = (picks[clash] + 1) % len(pool)
        return self.x[modality][picks], pool[picks]


class AnchorSet:
    """
    The frozen base per-modality latents the query context is
    disentangled against, laid out over the query's protein universe.
    """

    def __init__(self, frames, proteins, latent_dim, device):
        self.device = device
        self.latent_dim = latent_dim
        self.modalities = list(frames.keys())
        position = {protein: i for i, protein in enumerate(proteins)}
        self.s = {}
        self.row_of = {}
        for mod, frame in frames.items():
            kept = [
                protein
                for protein in frame.index
                if protein in position
            ]
            frame = frame.loc[kept]
            self.s[mod] = torch.tensor(
                frame.to_numpy(dtype="float32"),
                device=device,
            )
            row = torch.full(
                (len(proteins),),
                -1,
                dtype=torch.long,
                device=device,
            )
            if len(kept) > 0:
                slot = torch.tensor(
                    [position[protein] for protein in kept],
                    dtype=torch.long,
                    device=device,
                )
                row[slot] = torch.arange(
                    len(kept),
                    dtype=torch.long,
                    device=device,
                )
            self.row_of[mod] = row

    def batch(self, modality, batch):
        return dense_batch(
            self.s[modality],
            self.row_of[modality],
            batch,
            self.latent_dim,
            self.device,
        )


def anchor_batch(anchors, modality, positions, latent_dim, device):
    if modality in anchors.modalities:
        return anchors.batch(modality, positions)
    zeros = torch.zeros(len(positions), latent_dim, device=device)
    absent = torch.zeros(
        len(positions),
        dtype=torch.bool,
        device=device,
    )
    return zeros, absent
