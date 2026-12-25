from hashlib import sha256
from itertools import combinations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold


def group_id(text):
    prefix = " ".join(text.casefold().split()[:20])
    return sha256(prefix.encode("utf8")).hexdigest()


def split_frame(frame, seed=42):
    """Hold out two whole stratified folds, leaving eight for training."""
    frame = frame.copy()
    frame["group_id"] = frame.clean_text.map(group_id)
    splitter = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    labels = frame.label.to_numpy()
    folds = [idx for _, idx in splitter.split(frame, labels, frame.group_id)]
    target = np.bincount(labels, minlength=2) / 10
    if (target == 0).any():
        raise ValueError("Both labels are required")
    # Select the pair closest to 10% per class using counts alone.
    errors = np.array([np.bincount(labels[f], minlength=2) / target - 1 for f in folds])
    val, test = min(combinations(range(10), 2),
                    key=lambda pair: np.abs(errors[list(pair)]).max())
    train = np.concatenate([f for i, f in enumerate(folds) if i not in (val, test)])
    return {name: frame.iloc[idx].sample(frac=1, random_state=seed)
            for name, idx in zip(("train", "val", "test"), (train, folds[val], folds[test]))}


def check_overlap(splits):
    result = {}
    for a, b in combinations(splits, 2):
        counts = {}
        for col in ("group_id", "clean_text"):
            counts[col] = len(set(splits[a][col]) & set(splits[b][col]))
        if any(counts.values()):
            raise ValueError(f"Leakage between {a} and {b}: {counts}")
        result[f"{a}_{b}"] = counts
    return result
