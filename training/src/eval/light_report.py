"""So sánh ghép cặp Robust V2 gốc, chỉ lọc khi suy luận và huấn luyện lại."""
import json

import pandas as pd
from matplotlib.figure import Figure

from src.datasets.intro_light import MODELS, aligned, csv, keys, predictions, read, verify_files
from src.eval.metrics import classification_metrics

NAMES = {"official": "Gốc", "light": "Lọc nhẹ 10.3", "inference": "Chỉ lọc khi suy luận", "retrained": "Huấn luyện lại"}
SCORES = ("macro_f1", "accuracy", "fake_recall", "weighted_f1", "macro_precision", "macro_recall")


def compare(rows, model, arms):
    """Dùng cùng mặt nạ trên mọi cột, kể cả dự đoán gốc chưa lọc."""
    results, changes = [], []
    for scope, frame in [("all", rows), ("unique", rows[~rows.text_key.duplicated()])]:
        y = frame.label
        scores, labels = {}, {}
        for arm in arms:
            p = frame[f"{model}_{arm}"]
            if not p.between(0, 1).all():
                raise ValueError("Xác suất ngoài khoảng [0, 1]")
            pred = labels[arm] = p.gt(.5).astype(int)
            metrics = classification_metrics(y, pred)
            metrics["fake_recall"] = metrics["per_class"]["Fake"]["recall"]
            (ff, fr), (rf, rr) = metrics["confusion_matrix"]
            scores[arm] = {k: metrics[k] for k in SCORES}
            meta = dict(model=model, scope=scope, samples=len(y))
            results.append(dict(**meta, arm=arm, **scores[arm], ff=ff, fr=fr, rf=rf, rr=rr,
                                errors=fr+rf))
            for base in list(scores)[:-1]:
                flips = labels[base].ne(pred)
                changes.append(dict(**meta, baseline=base, arm=arm, flips=int(flips.sum()),
                                    new_errors=int((flips & pred.ne(y)).sum()),
                                    fixed=int((flips & pred.eq(y)).sum()),
                                    **{f"{k}_pp": 100*(metrics[k]-scores[base][k]) for k in SCORES}))
    return results, changes


def plot(table, arms, scope, path):
    fig = Figure(figsize=(3.6*len(arms), 6), layout="constrained")
    axes = fig.subplots(2, len(arms), squeeze=False)
    title = "Toàn bộ validation" if scope == "all" else "Mỗi văn bản một lần"
    fig.suptitle(f"{title}  ·  n = {table.samples.iloc[0]}  ·  Hàng thật, cột dự đoán")
    for i, model in enumerate(MODELS):
        for j, arm in enumerate(arms):
            row = table[(table.model == model) & (table.arm == arm)].iloc[0]
            matrix = row[["ff", "fr", "rf", "rr"]].to_numpy(dtype=int).reshape(2, 2)
            shares = matrix / matrix.sum(axis=1, keepdims=True).clip(min=1)
            ax = axes[i, j]
            ax.imshow(shares, cmap="Blues", vmin=0, vmax=1)
            ax.set_title(f"{model} · {NAMES[arm]}\nMacro F1 {row.macro_f1:.4%}", fontsize=11)
            ax.set_xticks([0, 1], ["Fake", "Real"])
            ax.set_yticks([0, 1], ["Fake", "Real"])
            for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
                ax.text(b, a, str(matrix[a, b]), ha="center", va="center", fontsize=14,
                        color="white" if shares[a, b] > .5 else "#163447")
    fig.savefig(path, dpi=300)


def report(data, output, summary=None):
    """Không có lịch sử Colab thì chỉ công bố hai đối chứng đã quan sát."""
    manifest = verify_files(data)
    frame, rows = csv(data / "val.csv"), csv(data / "reference.csv")
    aligned(frame, rows)
    if len(rows) != 8759 or not keys(frame.clean_text).equals(rows.text_key):
        raise ValueError("Sai tập validation hoặc khóa sau lọc")
    if manifest.get("filter_version"):
        epochs = manifest["reference_epochs"]
        arms = ["official"]
        if all("light" in epochs[m] for m in MODELS):
            arms.append("light")
    else:
        arms = ["official", "inference"]
        epochs = {m: {"official": manifest["inference"][m]["epoch"]} for m in MODELS}
    if summary is not None:
        arms.append("retrained")
        for model in MODELS:
            folder = output / model
            metrics = read(folder / "metrics.json")
            best = summary[summary.variant == model]
            if (len(best) != 1 or not best.complete.item() or best.epochs_done.item() != 5
                    or best.best_epoch.item() != metrics["epoch"] or best.samples.item() != len(rows)):
                raise ValueError(f"Chưa có đủ kết quả thực hoặc sai epoch {model}")
            rows[f"{model}_retrained"] = predictions(frame, csv(folder / "predictions.csv"), metrics, model)
            epochs[model]["retrained"] = metrics["epoch"]
    output.mkdir(parents=True, exist_ok=True)
    metrics, deltas, errors, groups = [], [], [], []
    for model in MODELS:
        scores, changes = compare(rows, model, arms)
        metrics.extend(scores)
        deltas.extend(changes)
        for arm in arms:
            p = rows[f"{model}_{arm}"]
            wrong = p.gt(.5).astype(int).ne(rows.label)
            errors.append(rows[wrong].assign(model=model, arm=arm, p_real=p[wrong],
                                             text=frame.text[wrong], clean_light=frame.clean_text[wrong]))
            counts = rows.assign(error=wrong).groupby(["group_id", "label"]).error.agg(["size", "sum"])
            groups.append(counts.rename(columns={"size": "samples", "sum": "errors"})
                          .reset_index().assign(model=model, arm=arm))
    table = pd.DataFrame(metrics)
    for name, df in [("comparison", table), ("deltas", pd.DataFrame(deltas)),
                     ("paired", rows), ("paired_errors", pd.concat(errors)),
                     ("by_group", pd.concat(groups))]:
        df.to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
    for scope, part in table.groupby("scope"):
        plot(part, arms, scope, output / f"matrix_{scope}.png")
    result = dict(seed=42, split="val", retraining="pending" if summary is None else "complete",
                  epochs=epochs, key=manifest["key"], metrics=metrics, deltas=deltas)
    (output / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    print(table.to_string(index=False))
    return result
