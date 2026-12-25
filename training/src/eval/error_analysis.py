import numpy as np
import pandas as pd

from .metrics import classification_metrics


def analyze(frame, probabilities, lengths):
    probs = np.asarray(probabilities)
    if (probs.shape != (len(frame), 2) or not np.isfinite(probs).all()
            or (probs < 0).any() or not np.allclose(probs.sum(1), 1, atol=1e-5)):
        raise ValueError("Invalid class probabilities")
    rows = frame[["group_id", "text", "label"]].copy()
    rows.insert(0, "row_index", frame.index)
    rows["tokens"] = lengths
    rows["p_fake"], rows["p_real"] = probs.T
    rows["predicted"] = probs.argmax(1)
    rows["confidence"] = probs.max(1)
    rows["outcome"] = np.array([["fake_correct", "fake_as_real"],
                                ["real_as_fake", "real_correct"]])[rows.label, rows.predicted]
    errors = rows.loc[rows.label != rows.predicted].sort_values("confidence", ascending=False)
    bins = pd.cut(rows.tokens, [0, 32, 64, 96, 128, np.inf],
                  labels=["1-32", "33-64", "65-96", "97-128", "129+"])
    stats = []
    for name, group in rows.groupby(bins, observed=True):
        scores = classification_metrics(group.label, group.predicted)
        stats.append({"tokens": name, "samples": len(group), "macro_f1": scores["macro_f1"],
                      "accuracy": scores["accuracy"],
                      "fake_as_real": scores["confusion_matrix"][0][1],
                      "real_as_fake": scores["confusion_matrix"][1][0]})
    return rows, errors, pd.DataFrame(stats)


def overlap_audit(train, frame):
    """Counts are evaluation rows with a match, not counts of unique phrases."""
    def suffix(text):
        words = text.casefold().split()
        return " ".join(words[-20:]) if len(words) >= 20 else None

    endings = set(train.clean_text.map(suffix).dropna())
    repeated = frame.clean_text.map(suffix).isin(endings)
    result = {"samples": len(frame), "same_last_20": int(repeated.sum())}
    for col in ("clean_text", "segmented_text", "group_id"):
        result[col] = int(frame[col].isin(set(train[col])).sum())
    return result, repeated
