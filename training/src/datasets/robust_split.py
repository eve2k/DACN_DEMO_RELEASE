"""Assign whole connected components, targeting class counts and length strata."""
from hashlib import sha256

import numpy as np

from .leakage import SPLITS


def assign(frame, groups, seed=42):
    ids, inverse = np.unique(groups, return_inverse=True)
    labels = frame.label.to_numpy(dtype=int)
    edges = np.arange(24, 121, 8)
    bins = np.searchsorted(edges, frame.clean_text.str.split().str.len())
    width = len(edges) + 1
    counts = np.zeros((len(ids), 2), dtype=int)
    lengths = np.zeros((len(ids), 2*width), dtype=int)
    np.add.at(counts, (inverse, labels), 1)
    np.add.at(lengths, (inverse, labels*width + bins), 1)
    ratios = np.array([0.8, 0.1, 0.1])[:, None]
    target = ratios * counts.sum(0)
    desired = ratios * lengths.sum(0)
    remaining, left = target.copy(), desired.copy()
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(ids)), -counts.sum(1)))
    assignment = np.empty(len(ids), dtype=int)
    for i in order:
        # Minimize the change in squared deviations scaled by expected counts.
        delta = counts[i] * (counts[i] - 2*remaining) / target.clip(min=1)
        length_delta = lengths[i] * (lengths[i] - 2*left) / desired.clip(min=1)
        cost = delta.sum(1) + length_delta.sum(1)
        fits = (remaining >= counts[i] - 0.5).all(axis=1)
        if fits.any():
            cost[~fits] = np.inf
        chosen = cost.argmin()
        remaining[chosen] -= counts[i]
        left[chosen] -= lengths[i]
        assignment[i] = chosen
    if abs(remaining).max() > max(1, len(frame)*0.002):
        raise ValueError(f"Cannot balance components within tolerance: {remaining}")
    return np.asarray(SPLITS)[assignment[inverse]]


def materialize(frame, groups, membership, seed):
    # Use a stable representative, independent of union order and row positions.
    representatives = frame.clean_text.groupby(groups).min()
    hashes = representatives.map(lambda s: sha256(s.encode()).hexdigest())
    result = frame.copy()
    result["group_id"] = hashes.loc[groups].to_numpy()
    return {s: result.loc[membership == s].sample(frac=1, random_state=seed)
            for s in SPLITS}
