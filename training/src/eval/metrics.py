import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

LABELS = ["Fake", "Real"]


def classification_metrics(truth, predicted):
    if not len(truth) or not np.isin(truth, [0, 1]).all() or not np.isin(predicted, [0, 1]).all():
        raise ValueError("Expected binary labels and nonempty data")
    report = classification_report(truth, predicted, labels=[0, 1], target_names=LABELS,
                                   output_dict=True, zero_division=0)
    matrix = confusion_matrix(truth, predicted, labels=[0, 1])
    macro = report["macro avg"]
    return {"samples": len(truth), "accuracy": float(accuracy_score(truth, predicted)),
            "macro_f1": macro["f1-score"], "weighted_f1": report["weighted avg"]["f1-score"],
            "macro_precision": macro["precision"], "macro_recall": macro["recall"],
            "per_class": {label: report[label] for label in LABELS},
            "confusion_matrix": matrix.tolist()}


def plot_matrix(matrix, variant, split, path):
    from matplotlib.figure import Figure

    counts = np.asarray(matrix)
    fractions = counts / counts.sum(axis=1, keepdims=True).clip(min=1)
    fig = Figure(figsize=(4.6, 4), layout="constrained")
    ax = fig.subplots()
    ax.imshow(fractions, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks([0, 1], LABELS)
    ax.set_yticks([0, 1], LABELS)
    ax.set(xlabel="Predicted label", ylabel="True label",
           title=f"{variant}  |  {split}  ·  n = {counts.sum():,}")
    for (i, j), count in np.ndenumerate(counts):
        share = fractions[i, j]
        ax.text(j, i, f"{count:,}\n{share:.1%}", ha="center", va="center",
                fontsize=13, color="white" if share > 0.55 else "#102d48")
    fig.savefig(path, dpi=300)
