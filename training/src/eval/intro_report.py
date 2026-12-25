"""Đối chiếu cùng hàng validation trước và sau lọc, không fit mô hình."""
import json

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.datasets.intro_filter import LEVELS
from src.eval.counter_report import paired

NAMES = {"original": "Gốc", "light": "Nhẹ", "medium": "Trung bình", "extended": "Mở rộng"}
MODELS = ("M2", "M6")


def comparison(y, original, scores, changed):
    """Tính cả hai vế trên đúng một tập con. Không diễn giải macro khi thiếu lớp."""
    if not len(y):
        return {"samples": 0, "flips": 0, "new_errors": 0, "fixed": 0,
                "flip_pct": None, "macro_f1": None, "delta_pp": None}
    before = paired(y, original, original, changed)
    after = paired(y, original, scores, changed)
    result = {"samples": len(y), "flip_pct": 100*after["flips"]/len(y)}
    for k in ("changed", "changed_fake", "changed_real", "flips", "new_errors", "fixed",
              "mean_abs_delta_p"):
        result[k] = after[k]
    for prefix, metrics in (("before_", before), ("", after)):
        for k in ("accuracy", "weighted_f1", "macro_f1", "macro_precision", "macro_recall"):
            result[prefix+k] = metrics[k] if not k.startswith("macro") or len(np.unique(y)) == 2 else None
        result[prefix+"macro_f1_fixed_01"] = metrics["macro_f1"]
        for name, cls in metrics["per_class"].items():
            for k in ("precision", "recall", "f1-score"):
                result[prefix+name.lower()+"_"+k] = cls[k] if cls["support"] else None
        for k, count in zip(("ff", "fr", "rf", "rr"), np.ravel(metrics["confusion_matrix"])):
            result[prefix+k] = int(count)
    result["delta_pp"] = (100*(after["macro_f1"] - before["macro_f1"])
                          if result["macro_f1"] is not None else None)
    result["delta_fixed_01_pp"] = 100*(after["macro_f1"] - before["macro_f1"])
    return result


def matrices(rows, scope, dest):
    levels = list(NAMES) if scope == "all" else LEVELS
    fig = Figure(figsize=(3*len(levels), 5.8), layout="constrained")
    axes = fig.subplots(2, len(levels))
    title = "Toàn bộ validation" if scope == "all" else "Chỉ các mẫu đã sửa ở từng mức"
    fig.suptitle(title + "  ·  Hàng là nhãn thật, cột là dự đoán", fontsize=14)
    for i, model in enumerate(MODELS):
        for j, level in enumerate(levels):
            ax = axes[i, j]
            row = next(r for r in rows if (r["model"], r["level"], r["scope"]) == (model, level, scope))
            ax.set_title(f"{model} · {NAMES[level]} (n = {row['samples']})", fontsize=11)
            if not row["samples"]:
                ax.set_axis_off()
                continue
            matrix = np.array([row[k] for k in ("ff", "fr", "rf", "rr")]).reshape(2, 2)
            shares = matrix / matrix.sum(1, keepdims=True).clip(min=1)
            ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
            for (a, b), count in np.ndenumerate(matrix):
                ax.text(b, a, str(count), ha="center", va="center", fontsize=13,
                        color="white" if shares[a, b] > .5 else "#163447")
            ax.set_xticks([0, 1], ["Fake", "Real"])
            ax.set_yticks([0, 1], ["Fake", "Real"])
    fig.savefig(dest/f"matrix_{scope}.png", dpi=300)


def plot_coverage(coverage, dest):
    fig = Figure(figsize=(10, 3.6), layout="constrained")
    for ax, split, name in zip(fig.subplots(1, 2), ("train", "val"), ("Train", "Validation")):
        subset = coverage[coverage.split == split]
        for label, color, caption in [(0, "#ae4e30", "Fake"), (1, "#126587", "Real")]:
            df = subset[subset.label == label].set_index("level").loc[list(LEVELS)]
            bars = ax.barh(np.arange(3)+(.18 if label else -.18), df.pct, height=.32,
                           label=caption, color=color)
            ax.bar_label(bars, labels=[f"{n} ({p:.2f}%)" for n, p in zip(df.changed, df.pct)],
                         padding=4, fontsize=9)
        ax.set_yticks(range(3), [NAMES[l] for l in LEVELS])
        ax.invert_yaxis()
        ax.set(xlim=(0, 10), title=name, xlabel="Tỷ lệ sửa trong từng lớp (%)")
        ax.legend(loc="upper right", frameon=False)
        ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(dest/"coverage.png", dpi=300)


def write_tables(rows, dest):
    lines = ["# Độ nhạy trên validation Robust V2", "",
             "Các chỉ số tính theo %, Δ Macro F1 theo điểm phần trăm so với bản gốc trên cùng dòng. "
             "Dấu — chỉ tập con thiếu một lớp. Ma trận có hàng là nhãn thật, cột là dự đoán, Fake trước Real.", ""]
    for scope, caption in (("all", "Toàn bộ"), ("changed", "Riêng các mẫu đã sửa")):
        lines.extend([f"## {caption}", "",
                      "| Mô hình | Mức | n | Macro F1 | Δ | Accuracy | Weighted F1 | P macro | R macro | "
                      "Đổi (%) | Lỗi mới | Sửa đúng | Ma trận |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
        for r in rows:
            if r["scope"] != scope or not r["samples"]:
                continue
            cells = [r["model"], NAMES[r["level"]], str(r["samples"])]
            for key in ("macro_f1", "delta_pp", "accuracy", "weighted_f1",
                        "macro_precision", "macro_recall", "flip_pct"):
                scale = 1 if key in ("delta_pp", "flip_pct") else 100
                cells.append("—" if r[key] is None else f"{scale*r[key]:.4f}".replace(".", ","))
            cells += [str(r["new_errors"]), str(r["fixed"]),
                      f"[[{r['ff']}, {r['fr']}], [{r['rf']}, {r['rr']}]]"]
            lines.append("| " + " | ".join(cells) + " |")
        lines.extend(["", f"![{caption}](matrix_{scope}.png)", ""])
    lines.append("Xem [bảng chi tiết](metrics.csv) để đối chiếu Precision, Recall và F1 từng lớp trước và sau lọc.")
    (dest/"tables.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def report(data, official, dest):
    val = pd.read_csv(data/"val.csv", keep_default_na=False)
    meta = json.loads((dest/"run.json").read_text(encoding="utf8"))
    coverage = pd.read_csv(dest/"coverage.csv")
    variants = {level: pd.read_csv(dest/level/"val.csv", keep_default_na=False) for level in LEVELS}
    rows, references, changes = [], [], []
    for model in MODELS:
        df = pd.read_csv(dest/f"{model}_probabilities.csv")
        if (not df[["label", "group_id"]].equals(val[["label", "group_id"]])
                or not df.row_index.equals(pd.Series(val.index))):
            raise ValueError("Sai thứ tự dự đoán")
        if meta[model]["peak_mib"] * 2**20 >= 3.5e9:
            raise RuntimeError("Vượt giới hạn VRAM")
        path = official/"evaluation/robust_v2/full/val"/model/"metrics.json"
        colab = json.loads(path.read_text(encoding="utf8"))
        for level in NAMES:
            frame = variants.get(level, val)
            changed = frame.clean_text.ne(val.clean_text)
            if not frame.segmented_text.ne(val.segmented_text).equals(df[level+"_changed"]):
                raise ValueError("Bản tách từ và dự đoán không khớp")
            for scope, mask in (("all", np.ones(len(val), dtype=bool)), ("changed", changed)):
                if scope == "changed" and level == "original":
                    continue
                metrics = comparison(df.label[mask], df.original[mask], df[level][mask], changed[mask])
                rows.append(dict(model=model, level=level, scope=scope, **metrics))
                if level == "original":
                    ref = dict(model=model, label_mismatch=meta[model]["label_mismatch"],
                               max_probability_diff=meta[model]["max_probability_diff"])
                    for k in ("macro_f1", "accuracy", "weighted_f1", "macro_precision", "macro_recall"):
                        ref["colab_"+k] = colab[k]
                        ref["local_"+k] = metrics[k]
                        ref["delta_"+k+"_pp"] = 100*(metrics[k]-colab[k])
                    references.append(ref)
            flips = df.original.gt(.5) != df[level].gt(.5)
            for i in df.index[flips]:
                changes.append([model, level, i, df.group_id[i], df.label[i], df.original[i], df[level][i],
                                int(df.original[i] > .5), int(df[level][i] > .5),
                                bool((df[level][i] > .5) != df.label[i]), val.clean_text[i], frame.clean_text[i]])
    flip_table = pd.DataFrame(changes, columns=["model", "level", "row_index", "group_id", "label",
                              "p_before", "p_after", "pred_before", "pred_after", "new_error", "before", "after"])
    flip_table.to_csv(dest/"flips.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(dest/"metrics.csv", index=False)
    pd.DataFrame(references).to_csv(dest/"colab.csv", index=False)
    results = dict(run=meta, metrics=rows, colab=references, coverage=coverage.to_dict("records"),
                   duplicates=pd.read_csv(dest/"duplicates.csv").to_dict("records"),
                   flips=flip_table.to_dict("records"))
    (dest/"summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False),
                                     encoding="utf8")
    for scope in ("all", "changed"):
        matrices(rows, scope, dest)
    plot_coverage(coverage, dest)
    write_tables(rows, dest)
