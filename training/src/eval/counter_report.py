"""Paired label changes and sensitivity to nearest training similarity."""
import json

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from .counterfactual import CASES, transform
from .metrics import classification_metrics, plot_matrix


def paired(labels, baseline, scores, changed):
    labels = np.asarray(labels)
    baseline, scores = np.asarray(baseline), np.asarray(scores)
    affected = np.asarray(changed, dtype=bool)
    original, pred = baseline > .5, scores > .5
    if (not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1))
            or not np.array_equal(baseline[~affected], scores[~affected])):
        raise ValueError("Invalid or inconsistent scores")
    metrics = classification_metrics(labels, pred.astype(int))
    flips = pred != original
    new = (original == labels) & flips
    fixed = (pred == labels) & flips
    return {**metrics, "fake_recall": metrics["per_class"]["Fake"]["recall"],
            "real_recall": metrics["per_class"]["Real"]["recall"],
            "changed": int(affected.sum()), "flips": int(flips.sum()),
            "changed_fake": int((affected & (labels == 0)).sum()),
            "changed_real": int((affected & (labels == 1)).sum()),
            "new_errors": int(new.sum()), "fixed": int(fixed.sum()),
            "flip_pct_affected": float(flips[affected].mean()*100) if affected.any() else None,
            "mean_abs_delta_p": float(np.abs(scores - baseline).mean()),
            "fake_as_real": metrics["confusion_matrix"][0][1],
            "real_as_fake": metrics["confusion_matrix"][1][0]}


def semantic_search(root, frame, device, dest):
    import torch
    from .semantic import encode, nearest, REPO, REV

    data = root / "data/processed/robust_v2"
    train = pd.read_csv(data/"train.csv", keep_default_na=False)
    cuda = device == "cuda"
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    vectors, lens = encode(train.clean_text.tolist()+frame.clean_text.tolist(), root, torch.device(device))
    idx, sim = nearest(vectors[:len(train)], vectors[len(train):], torch.device(device))
    peak = torch.cuda.max_memory_reserved() if cuda else 0
    if peak >= 3.5e9:
        raise RuntimeError("VRAM limit exceeded")
    pairs = pd.DataFrame({"train_index": idx, "cosine": sim, "label": frame.label,
                          "train_label": train.label.to_numpy()[idx], "text": frame.clean_text,
                          "train_text": train.clean_text.to_numpy()[idx]})
    pairs.sort_values("cosine", ascending=False).to_csv(dest/"nearest.csv", index_label="row_index",
                                                       encoding="utf-8-sig")
    meta = {"repo": REPO, "revision": REV, "max_tokens": int(lens.max()), "peak_mib": peak/2**20,
            "pairs": len(frame)*len(train), "max_cosine": float(sim.max()),
            "median_cosine": float(np.median(sim))}
    for cutoff in (.85, .9, .95, .98):
        meta[str(cutoff)] = {"rows": int((sim >= cutoff).sum()),
                             "opposite_label": int(((sim >= cutoff) & (pairs.label != pairs.train_label)).sum())}
    (dest/"semantic.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    return sim


def report(root, frame, dest, device):
    sim = semantic_search(root, frame, device, dest)
    rows, bands, differences, sensitivity = [], [], [], []
    no_digits = ~frame.clean_text.str.contains(r"\d").to_numpy()
    for model in ("M2", "M6"):
        df = pd.read_csv(dest/f"{model}_probabilities.csv")
        if (not df[["label","group_id"]].equals(frame[["label","group_id"]])
                or not df.row_index.equals(pd.Series(frame.index))):
            raise ValueError("Row alignment error")
        folder = dest/model
        folder.mkdir(exist_ok=True)
        original = df.original.to_numpy()
        details = {}
        for case in CASES:
            scores = df[case].to_numpy()
            metrics = paired(df.label, original, scores, df[case+"_changed"])
            metrics["delta_pp"] = 100*(metrics["macro_f1"] - details.get("original", metrics)["macro_f1"])
            details[case] = metrics
            rows.append({"model": model, "case": case,
                         **{k:v for k,v in metrics.items() if k not in ("per_class","confusion_matrix")}})
            plot_matrix(metrics["confusion_matrix"], model, case, folder/f"{case}.png")
            flips = (original > .5) != (scores > .5)
            if no_digits.any():
                subset = paired(df.label[no_digits], original[no_digits], scores[no_digits],
                                df[case+"_changed"][no_digits])
                sensitivity.append({"model": model, "case": case,
                                    **{k: v for k, v in subset.items()
                                       if k not in ("per_class", "confusion_matrix")}})
            if flips.any():
                error = frame.loc[flips, ["label","group_id","clean_text"]].copy()
                error["edited"] = error.clean_text.map(lambda text: transform(text, case))
                error["model"], error["case"] = model, case
                error["before_p_real"], error["after_p_real"] = original[flips], scores[flips]
                error["new_error"] = (scores[flips] > .5) != error.label
                differences.append(error)
            for name, mask in [("below_0.90", sim < .90), ("0.90_to_0.95", (sim >= .90) & (sim < .95)),
                               ("at_least_0.95", sim >= .95)]:
                if not mask.any():
                    continue
                group = classification_metrics(df.label[mask], (scores[mask] > .5).astype(int))
                bands.append(dict(model=model, case=case, band=name, samples=group["samples"],
                                  fake_count=int((df.label[mask] == 0).sum()),
                                  macro_f1=group["macro_f1"], accuracy=group["accuracy"],
                                  flips=int(flips[mask].sum())))
        (folder/"metrics.json").write_text(json.dumps(details, indent=2, allow_nan=False), encoding="utf8")
    summary = pd.DataFrame(rows)
    summary.to_csv(dest/"summary.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(dest/"without_digits.csv", index=False)
    pd.DataFrame(bands).to_csv(dest/"semantic_bands.csv", index=False)
    if differences:
        pd.concat(differences).to_csv(dest/"flips.csv", index_label="row_index", encoding="utf-8-sig")
    print(summary[["model","case","macro_f1","delta_pp","fake_recall","changed","flips","new_errors","fixed"]])
    draw(summary, dest)


def draw(summary, dest):
    names = ["Gốc", "Bỏ dấu phẩy", "Bỏ dấu câu", "Viết thường", "Bỏ nguồn", "Kết hợp"]
    fig = Figure(figsize=(11, 5), layout="constrained")
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.25, 1]})
    for i, (model, color) in enumerate([("M2","#1a648d"), ("M6","#bd5128")]):
        part = summary[summary.model == model].set_index("case").loc[list(CASES)]
        for ax, values, fmt in [(left, 100*part.macro_f1, "%.2f"), (right, part.flips, "%d")]:
            bars = ax.barh(np.arange(len(names))+(i-.5)*.36, values, height=.33, color=color, label=model)
            ax.bar_label(bars, fmt=fmt, padding=4, fontsize=9)
    for ax, title in [(left,"Macro F1 (%)"), (right,"Số dự đoán đổi nhãn")]:
        ax.set_yticks(range(len(names)), names if ax is left else [""]*len(names))
        ax.invert_yaxis()
        ax.set_title(title)
        ax.margins(x=.19)
        ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Robust V2   /   Validation     •     M2 và M6", fontsize=15)
    left.legend(loc="lower left", ncol=2, bbox_to_anchor=(0,1.07), frameon=False)
    fig.savefig(dest/"comparison.png", dpi=300)
