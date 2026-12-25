"""Learning curves and validation summaries for the five neural variants."""
import json
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

from src.trainers.checkpoint import checkpoint_path, checkpoint_root, save_atomic

MODELS = ("M2", "M3", "M4", "M5", "M6")
NAMES = ("Linear", "CNN", "Attention", "CNN + Attention", "CNN + Attention + SupCon")
COLORS = ("#364d70", "#b45129", "#6156a3", "#037a73", "#1368b2")


def history_table(history):
    records = []
    for row in history:
        train, val = row["train"], row["validation"]
        matrix = val["confusion_matrix"]
        records.append(dict(epoch=row["epoch"], step=row["global_step"],
                            train_ce=train["ce_loss"], train_supcon=train["supcon_loss"],
                            train_total=train["total_loss"], val_ce=val.get("ce_loss"),
                            macro_f1=val["macro_f1"], weighted_f1=val["weighted_f1"],
                            accuracy=val["accuracy"], macro_precision=val["macro_precision"],
                            macro_recall=val["macro_recall"], samples=val["samples"],
                            fake_recall=matrix[0][0] / max(1, sum(matrix[0])),
                            skipped=train["skipped"], vram_mib=row.get("peak_reserved_mib")))
    if not records or [r["epoch"] for r in records] != list(range(1, len(records)+1)):
        raise ValueError("Expected consecutive epochs starting at 1")
    return pd.DataFrame(records)


def save_plot(fig, dest):
    temp = dest.with_suffix(".tmp")
    fig.savefig(temp, format="png", dpi=300)
    temp.replace(dest)


def plot_history(folder, history, variant):
    table = history_table(history)
    table.to_csv(folder / "learning_curves.csv", index=False)
    best = table.loc[table.macro_f1.idxmax()]
    fig = Figure(figsize=(11, 4.6), layout="constrained")
    left, right = fig.subplots(1, 2)
    title = "Debug" if "fast_dev" in folder.parts else "Training"
    fig.suptitle(f"{variant}   /   {title}     ·     Best validation Macro F1 "
                 f"{best.macro_f1:.2%} at epoch {int(best.epoch)}", color="#142f4d")
    for ax, name, fields in [
        (left, "Loss", [("train_ce", "Train CE"), ("val_ce", "Validation CE")]),
        (right, "Validation", [("macro_f1", "Macro F1"), ("accuracy", "Accuracy"),
                               ("fake_recall", "Fake recall")])]:
        if ax is left and variant == "M6":
            fields += [("train_total", "Train CE + weighted SupCon")]
        for (col, label), color in zip(fields, COLORS):
            if table[col].notna().any():
                ax.plot(table.epoch, table[col], color=color, marker="o", label=label)
        ax.set(title=name, xlabel="Epoch", xticks=table.epoch)
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False, fontsize=9)
    right.set_ylim(0, 1.04)
    save_plot(fig, folder / "learning_curves.png")
    return table


def summarize(root, cfg, variants=MODELS):
    settings = cfg["training"]
    fast = settings["fast_dev_run"]
    target = 1 if fast else settings["epochs"]
    dest = checkpoint_root(root, settings) / "study"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    fig = Figure(figsize=(9, 5), layout="constrained")
    ax = fig.subplots()
    for variant in variants:
        folder = checkpoint_path(root, settings, variant).parent
        if not (folder / "history.json").is_file():
            continue
        history = json.loads((folder / "history.json").read_text(encoding="utf8"))
        table = plot_history(folder, history, variant)
        idx = MODELS.index(variant)
        best = table.loc[table.macro_f1.idxmax()].to_dict()
        rows.append({"variant": variant, "head": NAMES[idx], "epochs_done": len(history),
                     "complete": len(history) == target, "best_epoch": int(best.pop("epoch")),
                     **best})
        ax.plot(table.epoch, table.macro_f1, label=variant, color=COLORS[idx], marker="o")
    if not rows:
        return pd.DataFrame()
    result = pd.DataFrame(rows)
    result.to_csv(dest / "best_validation.csv", index=False)
    save_atomic(dest / "best_validation.json", json.loads(result.to_json(orient="records")))
    ax.set(title=("Debug" if fast else "Robust V2") + "   /   Validation Macro F1",
           xlabel="Epoch", ylabel="Macro F1", xticks=range(1, target+1), ylim=(0, 1.04))
    ax.legend(frameon=False, ncol=len(rows))
    ax.grid(axis="y", alpha=.2)
    save_plot(fig, dest / "validation_curves.png")
    return result


def ablation_table(folder, summary):
    """Re-evaluate every best checkpoint on the same split, including Fake recall."""
    rows = []
    for variant, name in zip(MODELS, NAMES):
        scores = json.loads((folder / variant / "metrics.json").read_text(encoding="utf8"))
        row = summary.loc[summary.variant == variant].iloc[0]
        if not row.complete or scores["variant"] != variant or scores["epoch"] != row.best_epoch:
            raise ValueError(f"Missing or stale best checkpoint for {variant}")
        rows.append(dict(variant=variant, head=name, best_epoch=int(row.best_epoch),
                         fake_recall=scores["per_class"]["Fake"]["recall"],
                         **{k: scores[k] for k in ("samples", "macro_f1", "accuracy", "weighted_f1",
                                                   "macro_precision", "macro_recall", "ms_per_sample")}))
    df = pd.DataFrame(rows)
    if df.samples.nunique() != 1:
        raise ValueError("Different evaluation sizes")
    df["delta_vs_M2_pp"] = (df.macro_f1 - df.macro_f1.iloc[0]) * 100
    df.to_csv(folder / "ablation.csv", index=False)
    save_atomic(folder / "ablation.json", json.loads(df.to_json(orient="records")))
    fig = Figure(figsize=(10, 4.8), layout="constrained")
    ax = fig.subplots()
    bars = ax.barh([f"{v}   {n}" for v, n in zip(MODELS, NAMES)], df.macro_f1, color=COLORS)
    ax.bar_label(bars, labels=[f"{x:.2%}" for x in df.macro_f1], padding=5)
    ax.invert_yaxis()
    ax.set(xlim=(0, 1.13), xlabel="Macro F1", title=f"Robust V2   /   {folder.parent.name}   /   {folder.name}")
    save_plot(fig, folder / "ablation.png")
    return df
