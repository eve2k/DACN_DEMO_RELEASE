"""Tổng hợp kết quả test đã lưu và kiểm tra tính nhất quán."""
import json

import pandas as pd
from PIL import Image

from src.eval.metrics import classification_metrics


def write_report(output, variants):
    test = output / "full/test"
    lock = json.loads((output / "validation_lock.json").read_text(encoding="utf8"))
    comparison = pd.read_csv(test / "comparison.csv")
    if tuple(comparison.variant) != variants:
        raise ValueError("Bảng test phải chứa đủ M0–M6 theo thứ tự")
    lines = [
        "# Giai đoạn 8 · Đánh giá cuối trên test Robust V2",
        "",
        f"Mô hình chính chốt theo Macro F1 validation là **{lock['selected_neural_model']}**. "
        "M0 và M1 được huấn luyện trên train. M2–M6 dùng best checkpoint của Colab.",
        "",
        "| Mô hình | Epoch | Macro F1 val | Macro F1 test | Accuracy | Weighted F1 | Macro Precision | Macro Recall | Fake → Real | Real → Fake |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    reference = None
    matrices = {}
    groups = []
    for row in comparison.itertuples(index=False):
        name = row.variant
        folder = test / name
        scores = json.loads((folder / "metrics.json").read_text(encoding="utf8"))
        predictions = pd.read_csv(folder / "predictions.csv", keep_default_na=False)
        inputs = predictions[["row_index", "group_id", "label", "text"]]
        if reference is None:
            reference = inputs
        if not inputs.equals(reference):
            raise ValueError(f"Mẫu test lệch giữa các mô hình tại {name}")
        computed = classification_metrics(predictions.label, predictions.predicted)
        if any(scores[key] != value for key, value in computed.items()):
            raise ValueError(f"Chỉ số lệch với dự đoán tại {name}")
        with Image.open(folder / "confusion_matrix.png") as figure:
            figure.verify()
        errors = predictions[predictions.label != predictions.predicted]
        saved_errors = pd.read_csv(folder / "errors.csv")
        if set(errors.row_index) != set(saved_errors.row_index):
            raise ValueError(f"Danh sách lỗi lệch tại {name}")
        matrices[name] = computed["confusion_matrix"]
        selected = lock["checkpoints"].get(name)
        epoch = selected["epoch"] if selected else "—"
        val_f1 = f"{selected['validation_macro_f1']:.2%}" if selected else "—"
        if selected and scores["epoch"] != epoch:
            raise ValueError(f"Epoch test lệch với validation tại {name}")
        metrics = " | ".join(f"{scores[key]:.2%}" for key in
                             ("macro_f1", "accuracy", "weighted_f1", "macro_precision", "macro_recall"))
        lines.append(f"| {name} | {epoch} | {val_f1} | {metrics} | "
                     f"{matrices[name][0][1]} | {matrices[name][1][0]} |")
        counts = errors.groupby(["group_id", "outcome"]).size()
        support = predictions.groupby("group_id").size()
        for (group_id, outcome), count in counts.items():
            groups.append({"model": name, "group_id": group_id, "outcome": outcome,
                           "errors": count, "group_samples": support[group_id]})

    support = reference.label.value_counts()
    lines.extend([
        "",
        f"Tập test có {len(reference):,} mẫu, gồm {support[0]:,} Fake và {support[1]:,} Real. "
        "Hàng trong ma trận là nhãn thật, cột là nhãn dự đoán theo thứ tự Fake, Real.",
        "",
        "## Phân tích lỗi",
        "",
    ])
    for name in (lock["selected_neural_model"], "M6"):
        by_length = pd.read_csv(test / name / "by_length.csv")
        by_length["errors"] = by_length.fake_as_real + by_length.real_as_fake
        largest = by_length.loc[by_length.errors.idxmax()]
        total = int(by_length.errors.sum())
        lines.append(
            f"- **{name}** có {total} lỗi. Dải {largest.tokens} token có nhiều lỗi nhất "
            f"({largest.errors} lỗi trên {largest.samples} mẫu). "
            f"Có {matrices[name][1][0]} mẫu Real bị gán Fake và "
            f"{matrices[name][0][1]} mẫu Fake bị gán Real."
        )
    lines.extend([
        "",
        "Bảng theo nhóm chỉ liệt kê nhóm có lỗi và ghi tổng số mẫu của mỗi nhóm. "
        "Thư mục từng mô hình có dự đoán, lỗi xếp theo độ tin cậy, bảng theo độ dài "
        "và đối chiếu hậu tố với train.",
    ])
    pd.DataFrame(groups).sort_values(["model", "errors"], ascending=[True, False]).to_csv(
        test / "errors_by_group.csv", index=False, encoding="utf-8-sig"
    )
    (test / "confusion_matrices.json").write_text(
        json.dumps({"labels": ["Fake", "Real"], "matrices": matrices}, indent=2), encoding="utf8"
    )
    (test / "README.md").write_text("\n".join(lines) + "\n", encoding="utf8")
