"""Post-hoc group audit 6.7 on the official Robust V2 validation counterfactuals.

This analysis was performed after observing validation results and must not be
used to select a model or tuned on test. It reads the paired probabilities from
outputs/counterfactual and writes CSV/JSON/PNG/comments to outputs/group_audit.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GROUP_PREFIX = "c899373f"
MODELS = ("M2", "M6")
CASES = ("original", "no_commas", "no_punctuation", "lowercase", "mask_source", "combined")
SUBSETS = ("all", "group", "rest")
CASE_LABELS = {
    "original": "Gốc",
    "no_commas": "Bỏ dấu phẩy",
    "no_punctuation": "Bỏ dấu câu",
    "lowercase": "Viết thường",
    "mask_source": "Xóa dấu hiệu nguồn",
    "combined": "Kết hợp",
}

# Manual reading of the 10 cross-label pairs with cosine >= 0.95 (nearest.csv).
PAIR_NOTES = {
    7451: "Cùng chủ đề BMI và giấc ngủ nhưng nhãn Fake đảo ngược khẳng định (BMI đo chính xác tuyệt đối; ngủ 4 tiếng tốt hơn 7–8 tiếng).",
    1852: "Cùng khung tăng huyết áp/rối loạn mỡ máu/bệnh gan mạn; Fake đảo ngưỡng huyết áp (<90/60 là tăng huyết áp) và quan hệ bệnh thận–gan.",
    2238: "Cùng chủ đề kháng sinh và giấc ngủ; Fake khẳng định sai liều/bỏ dở giúp ngăn kháng thuốc và ngủ 4 tiếng tốt hơn.",
    1146: "Cùng cụm BMI–giấc ngủ–huyết áp; Fake đảo nghĩa từng nhận định y khoa so với câu Real có nội dung tương ứng.",
    1299: "Cùng khung huyết áp–HbA1c–muối; Fake đảo ngưỡng huyết áp, thời gian HbA1c và tác dụng của muối.",
    7185: "Cùng chủ đề huyết áp, giấc ngủ, dấu hiệu nguy hiểm; Fake đảo nghĩa và thêm khẳng định bệnh nhẹ không cần đi khám.",
    789: "Cùng mẫu huyết áp–mỡ máu; Fake đảo ngưỡng huyết áp và cơ chế LDL/triglycerid, lặp lại mệnh đề huyết áp.",
    2578: "Cùng chủ đề HbA1c–BMI–xơ gan; Fake đảo thời gian HbA1c, độ chính xác BMI và nhầm xơ gan với tế bào lành phát triển.",
    6296: "Cùng mẫu huyết áp–vắc-xin–bệnh thận; Fake khẳng định vắc-xin làm suy yếu miễn dịch, đảo nghĩa so với câu Real.",
    2007: "Cùng chủ đề mỡ máu–muối–bệnh gan mạn; Fake đảo chiều LDL/triglycerid, tác dụng muối và nhận định bệnh gan/thận.",
}


def identify_group(frame):
    mask = frame["group_id"].astype(str).str.startswith(GROUP_PREFIX)
    matches = frame.loc[mask, "group_id"].unique().tolist()
    if len(matches) != 1:
        raise ValueError(f"Expected one group_id starting with {GROUP_PREFIX}, found {matches}")
    group_id = matches[0]
    group = frame.loc[frame.group_id == group_id]
    labels = group.label.value_counts().to_dict()
    if len(group) != 3193 or labels != {1: 3193}:
        raise ValueError(f"Unexpected group composition: n={len(group)}, labels={labels}")
    return group_id, group


def load_predictions(val, counterfactual_dir):
    predictions = {}
    for model in MODELS:
        path = Path(counterfactual_dir) / f"{model}_probabilities.csv"
        frame = pd.read_csv(path)
        if len(frame) != len(val):
            raise ValueError(f"{model} row count mismatch")
        if not frame["label"].equals(val["label"]) or not frame["group_id"].equals(val["group_id"]):
            raise ValueError(f"{model} labels/groups do not align with validation")
        if not frame["row_index"].equals(pd.Series(val.index)):
            raise ValueError(f"{model} row_index does not align")
        for case in CASES:
            if case not in frame.columns:
                raise ValueError(f"{model} missing case {case}")
            scores = frame[case].to_numpy(dtype=float)
            if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
                raise ValueError(f"{model}/{case} contains invalid probabilities")
            changed_col = f"{case}_changed"
            if case != "original" and changed_col in frame.columns:
                affected = frame[changed_col].to_numpy(dtype=bool)
                original = frame["original"].to_numpy(dtype=float)
                if not np.allclose(scores[~affected], original[~affected], atol=0, rtol=0):
                    raise ValueError(f"{model}/{case} changed scores for unaffected rows")
        predictions[model] = frame
    return predictions


def summarize_subset(y, original, scores, changed, case):
    y = np.asarray(y, dtype=int)
    baseline = (np.asarray(original) > 0.5).astype(int)
    pred = (np.asarray(scores) > 0.5).astype(int)
    changed = np.asarray(changed, dtype=bool)
    n = len(y)
    errors = pred != y
    flips = pred != baseline
    new_errors = errors & flips & (baseline == y)
    fixed = flips & (pred == y)
    fake_mask = y == 0
    real_mask = y == 1
    real_as_fake = int(((pred == 0) & real_mask).sum())
    fake_as_real = int(((pred == 1) & fake_mask).sum())
    both_labels = len(np.unique(y)) == 2
    macro_f1 = float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0)) if both_labels else None
    affected = int(changed.sum())
    return {
        "samples": int(n),
        "fake_count": int(fake_mask.sum()),
        "real_count": int(real_mask.sum()),
        "accuracy": float((pred == y).mean()) if n else None,
        "macro_f1": macro_f1,
        "macro_f1_available": bool(both_labels),
        "errors": int(errors.sum()),
        "new_errors": int(new_errors.sum()),
        "fixed": int(fixed.sum()),
        "flips": int(flips.sum()),
        "affected": affected,
        "flip_rate_pct": float(flips.mean() * 100) if n else None,
        "flip_rate_affected_pct": float(flips[changed].mean() * 100) if affected else None,
        "new_error_rate_pct": float(new_errors.mean() * 100) if n else None,
        "real_as_fake": real_as_fake,
        "real_as_fake_rate_pct": float(real_as_fake / real_mask.sum() * 100) if real_mask.any() else None,
        "fake_as_real": fake_as_real,
    }


def build_summary(val, predictions, group_id):
    rows = []
    group_mask = (val["group_id"] == group_id).to_numpy()
    masks = {"all": np.ones(len(val), dtype=bool), "group": group_mask, "rest": ~group_mask}
    for model in MODELS:
        frame = predictions[model]
        y = frame["label"].to_numpy(dtype=int)
        original = frame["original"].to_numpy(dtype=float)
        for subset in SUBSETS:
            mask = masks[subset]
            for case in CASES:
                scores = frame[case].to_numpy(dtype=float)[mask]
                changed_col = f"{case}_changed"
                if case == "original":
                    changed = np.zeros(mask.sum(), dtype=bool)
                elif changed_col in frame.columns:
                    changed = frame[changed_col].to_numpy(dtype=bool)[mask]
                else:
                    changed = np.ones(mask.sum(), dtype=bool)
                metrics = summarize_subset(y[mask], original[mask], scores, changed, case)
                rows.append({"model": model, "subset": subset, "case": case,
                             "case_label": CASE_LABELS[case], **metrics})
    return pd.DataFrame(rows)


def cross_label_pairs(val, counterfactual_dir):
    path = Path(counterfactual_dir) / "nearest.csv"
    nearest = pd.read_csv(path, keep_default_na=False)
    if len(nearest) != len(val):
        raise ValueError("nearest.csv row count mismatch")
    pairs = nearest[(nearest["label"] != nearest["train_label"]) & (nearest["cosine"] >= 0.95)].copy()
    pairs = pairs.sort_values(["cosine", "row_index"], ascending=[False, True]).reset_index(drop=True)
    pairs.insert(0, "pair_no", range(1, len(pairs) + 1))
    pairs["val_group_id"] = val.loc[pairs["row_index"].to_numpy(), "group_id"].to_numpy()
    pairs["review_note"] = pairs["row_index"].map(PAIR_NOTES).fillna("Cần đọc thủ công.")
    pairs = pairs.rename(columns={"text": "val_text", "train_text": "train_text"})
    columns = ["pair_no", "row_index", "train_index", "cosine", "label", "train_label",
               "val_group_id", "val_text", "train_text", "review_note"]
    return pairs[columns]


def consistency_checks(summary, summary_csv_path):
    checks = {}
    by_key = summary.set_index(["model", "subset", "case"])
    decomposition_fields = ["samples", "fake_count", "real_count", "errors", "new_errors",
                            "fixed", "flips", "real_as_fake", "fake_as_real"]
    decomposition = {}
    for model in MODELS:
        for case in CASES:
            for field in decomposition_fields:
                total = by_key.loc[(model, "all", case), field]
                parts = by_key.loc[(model, "group", case), field] + by_key.loc[(model, "rest", case), field]
                if total != parts:
                    decomposition[f"{model}/{case}/{field}"] = {"all": int(total), "group+rest": int(parts)}
    checks["group_plus_rest_equals_all"] = len(decomposition) == 0
    checks["decomposition_mismatches"] = decomposition

    if summary_csv_path.is_file():
        official = pd.read_csv(summary_csv_path)
        mismatches = []
        for row in official.to_dict("records"):
            model, case = row["model"], row["case"]
            ours = by_key.loc[(model, "all", case)]
            for field in ("samples", "macro_f1", "accuracy", "flips", "new_errors", "fixed",
                          "real_as_fake", "fake_as_real"):
                if field not in row or pd.isna(row[field]):
                    continue
                if field in ("macro_f1", "accuracy"):
                    if not np.isclose(float(ours[field]), float(row[field]), rtol=1e-12, atol=1e-12):
                        mismatches.append({"model": model, "case": case, "field": field,
                                           "ours": float(ours[field]), "summary": float(row[field])})
                elif int(ours[field]) != int(row[field]):
                    mismatches.append({"model": model, "case": case, "field": field,
                                       "ours": int(ours[field]), "summary": int(row[field])})
            if int(ours["errors"]) != int(row["fake_as_real"]) + int(row["real_as_fake"]):
                mismatches.append({"model": model, "case": case, "field": "errors_sum",
                                   "ours": int(ours["errors"]),
                                   "summary": int(row["fake_as_real"]) + int(row["real_as_fake"])})
        checks["matches_6_6_summary"] = len(mismatches) == 0
        checks["summary_mismatches"] = mismatches
    else:
        checks["matches_6_6_summary"] = False
        checks["summary_mismatches"] = [{"error": f"missing {summary_csv_path}"}]

    # Reference values stated in outputs/counterfactual/README.md.
    expected_rest_errors = {
        ("M2", "original"): 29, ("M2", "no_punctuation"): 40, ("M2", "combined"): 59,
        ("M6", "original"): 65, ("M6", "no_punctuation"): 60, ("M6", "combined"): 108,
    }
    reference = all(int(by_key.loc[(m, "rest", c), "errors"]) == value
                    for (m, c), value in expected_rest_errors.items())
    expected_group_new = {
        ("M2", "combined"): 282, ("M6", "combined"): 358,
        ("M2", "no_punctuation"): 164, ("M6", "no_punctuation"): 303,
    }
    reference = reference and all(int(by_key.loc[(m, "group", c), "new_errors"]) == value
                                  for (m, c), value in expected_group_new.items())
    checks["matches_readme_reference_values"] = bool(reference)
    return checks


def make_figure(summary, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(15, 8.5), layout="constrained", facecolor="white")
    axes = fig.subplots(2, 3, sharex=True)
    colors = {"M2": "#1a648d", "M6": "#bd5128"}
    cases = list(CASES)
    x = np.arange(len(cases))
    for col, subset in enumerate(SUBSETS):
        ax_new, ax_rate = axes[0, col], axes[1, col]
        for i, model in enumerate(MODELS):
            part = summary[(summary.model == model) & (summary.subset == subset)].set_index("case").loc[cases]
            width = 0.36
            bars = ax_new.bar(x + (i - 0.5) * width, part["new_errors"], width=width,
                              color=colors[model], label=model)
            ax_new.bar_label(bars, fontsize=7, padding=2)
            bars2 = ax_rate.bar(x + (i - 0.5) * width, part["real_as_fake_rate_pct"], width=width,
                                color=colors[model], label=model)
            ax_rate.bar_label(bars2, fontsize=7, padding=2, fmt="%.1f")
        title = {"all": "Toàn bộ validation (n=8.759)",
                 "group": "Nhóm c899373f… (n=3.193, toàn Real)",
                 "rest": "Ngoài nhóm (n=5.566)"}[subset]
        ax_new.set_title(title, fontsize=11)
        ax_new.spines[["top", "right"]].set_visible(False)
        ax_rate.spines[["top", "right"]].set_visible(False)
        if col == 0:
            ax_new.set_ylabel("Lỗi mới so với gốc")
            ax_rate.set_ylabel("Real bị gán Fake (%)")
        ax_rate.set_xticks(x, [CASE_LABELS[c] for c in cases], rotation=25, ha="right", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, frameon=False, fontsize=10)
    fig.suptitle("Phân tích nhóm 6.7 · Robust V2 validation · M2 và M6", fontsize=14)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)


def format_pct(value):
    return "—" if value is None or pd.isna(value) else f"{value:.2f}%"


def build_readme(summary, pair_frame, checks, group_id):
    by_key = summary.set_index(["model", "subset", "case"])
    lines = []
    lines.append("# Phân tích chuyên sâu theo nhóm — 6.7\n")
    lines.append("> **Lưu ý phương pháp:** Đây là phân tích hậu kiểm (post-hoc) sau khi đã quan sát "
                 "kết quả validation 6.6. Không dùng phân tích này để chọn mô hình, tinh chỉnh "
                 "siêu tham số hay kết luận trên tập test; không có mẫu test nào được đọc.\n")
    lines.append("## Nhóm c899373f…\n")
    lines.append(f"- `group_id` đầy đủ: `{group_id}`.")
    lines.append("- Toàn bộ **3.193 mẫu** trong nhóm đều có nhãn **Real (1)**; 5.566 mẫu còn lại "
                 "gồm 3.741 Fake và 1.825 Real, tổng 8.759 mẫu validation Robust V2.")
    lines.append("- Vì nhóm chỉ có một lớp nhãn nên **Macro F1 hai lớp không xác định** cho nhóm; "
                 "chỉ báo cáo Macro F1 cho toàn bộ validation và phần còn lại (có đủ hai lớp).\n")
    lines.append("## Tổng hợp theo nhóm và phép biến đổi\n")
    lines.append("| Mô hình | Tập con | Trường hợp | Mẫu | Lỗi | Lỗi mới | Đổi nhãn | Tỷ lệ đổi | Real→Fake | Tỷ lệ Real→Fake | Macro F1 |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for model in MODELS:
        for subset in SUBSETS:
            subset_name = {"all": "Toàn bộ", "group": "Nhóm c899373f…", "rest": "Ngoài nhóm"}[subset]
            for case in CASES:
                row = by_key.loc[(model, subset, case)]
                mf1 = "—" if pd.isna(row["macro_f1"]) else f"{row['macro_f1'] * 100:.2f}%"
                lines.append(
                    f"| {model} | {subset_name} | {CASE_LABELS[case]} | {int(row['samples']):,} | "
                    f"{int(row['errors'])} | {int(row['new_errors'])} | {int(row['flips'])} | "
                    f"{format_pct(row['flip_rate_pct'])} | {int(row['real_as_fake'])} | "
                    f"{format_pct(row['real_as_fake_rate_pct'])} | {mf1} |")
    lines.append("")
    m2 = by_key.loc[("M2", "group", "combined")]
    m6 = by_key.loc[("M6", "group", "combined")]
    m2r = by_key.loc[("M2", "rest", "combined")]
    m6r = by_key.loc[("M6", "rest", "combined")]
    lines.append("## Nhận xét chính\n")
    lines.append(f"- Ở điều kiện kết hợp, nhóm c899373f… chiếm **{int(m2['new_errors'])}/"
                 f"{int(by_key.loc[('M2', 'all', 'combined'), 'new_errors'])}** lỗi mới của M2 và "
                 f"**{int(m6['new_errors'])}/{int(by_key.loc[('M6', 'all', 'combined'), 'new_errors'])}** "
                 f"lỗi mới của M6. Tỷ lệ Real bị gán Fake trong nhóm là "
                 f"**{format_pct(m2['real_as_fake_rate_pct'])}** (M2) và "
                 f"**{format_pct(m6['real_as_fake_rate_pct'])}** (M6), cao hơn rõ rệt so với phần "
                 f"còn lại ({format_pct(m2r['real_as_fake_rate_pct'])} và "
                 f"{format_pct(m6r['real_as_fake_rate_pct'])}).")
    lines.append(f"- Tỷ lệ đổi dự đoán ở điều kiện kết hợp: M2 là {format_pct(m2['flip_rate_pct'])} "
                 f"trong nhóm và {format_pct(m2r['flip_rate_pct'])} ngoài nhóm; M6 là "
                 f"{format_pct(m6['flip_rate_pct'])} trong nhóm và {format_pct(m6r['flip_rate_pct'])} "
                 "ngoài nhóm. M2 vẫn có ít lỗi mới và ít Real→Fake hơn M6 trên cả hai tập con.")
    lines.append("- Trên phần còn lại, tổng lỗi ở gốc / bỏ dấu câu / kết hợp lần lượt là "
                 f"{int(by_key.loc[('M2', 'rest', 'original'), 'errors'])} / "
                 f"{int(by_key.loc[('M2', 'rest', 'no_punctuation'), 'errors'])} / "
                 f"{int(by_key.loc[('M2', 'rest', 'combined'), 'errors'])} (M2) và "
                 f"{int(by_key.loc[('M6', 'rest', 'original'), 'errors'])} / "
                 f"{int(by_key.loc[('M6', 'rest', 'no_punctuation'), 'errors'])} / "
                 f"{int(by_key.loc[('M6', 'rest', 'combined'), 'errors'])} (M6), khớp với báo cáo 6.6.")
    lines.append("- Các mẫu trong cùng một `group_id` có thể phụ thuộc nhau (cùng nguồn/mẫu câu), "
                 "nên không xem chúng là các quan sát độc lập và không suy rộng tỷ lệ này ra toàn bộ "
                 "dữ liệu y tế thực tế.\n")
    lines.append("## 10 cặp khác nhãn có cosine ≥ 0,95 với mẫu train gần nhất\n")
    lines.append(f"Có **{len(pair_frame)} cặp** thỏa điều kiện; tất cả là validation nhãn Fake (0) "
                 "gần nhất với một mẫu train nhãn Real (1). Cosine cao phản ánh cùng chủ đề, cùng "
                 "khung câu và nhiều cụm từ dùng chung, nhưng nội dung y khoa thường bị đảo nghĩa "
                 "hoặc phủ định (ví dụ ngưỡng huyết áp, thời gian HbA1c, tác dụng vắc-xin, BMI). "
                 "Đây là dấu hiệu các cặp gần nghĩa/đối lập được tạo có chủ đích hoặc trùng mẫu câu, "
                 "**không phải bằng chứng rò rỉ nhãn**; cần đọc thủ công và kiểm tra nguồn trước khi "
                 "kết luận về chất lượng nhãn.\n")
    lines.append("| # | row_index | train_index | Cosine | Nhãn val → train | Ghi nhận |")
    lines.append("|---:|---:|---:|---:|---|---|")
    for row in pair_frame.itertuples(index=False):
        lines.append(f"| {row.pair_no} | {row.row_index} | {row.train_index} | {row.cosine:.4f} | "
                     f"{row.label} → {row.train_label} | {row.review_note} |")
    lines.append("")
    lines.append("## Kiểm tra nhất quán\n")
    lines.append(f"- Cộng nhóm + phần còn lại = toàn bộ: **{'Đạt' if checks['group_plus_rest_equals_all'] else 'Không đạt'}**.")
    lines.append(f"- Khớp `outputs/counterfactual/summary.csv` của 6.6: **{'Đạt' if checks['matches_6_6_summary'] else 'Không đạt'}**.")
    lines.append(f"- Khớp các số tham chiếu trong README 6.6: **{'Đạt' if checks['matches_readme_reference_values'] else 'Không đạt'}**.")
    lines.append(f"- 10 cặp khác nhãn cosine ≥ 0,95: **{'Đạt' if checks.get('ten_cross_label_pairs') else 'Không đạt'}**.")
    lines.append("")
    lines.append("Tệp: `group_summary.csv` · `group_summary.json` · `cross_label_pairs.csv` · `comparison.png`.\n")
    return "\n".join(lines)


def run_audit(root=None, source=None, counterfactual=None, output=None):
    root = Path(root) if root else ROOT
    source = Path(source) if source else root / "DACN_Official_Results"
    counterfactual = Path(counterfactual) if counterfactual else root / "outputs/counterfactual"
    output = Path(output) if output else root / "outputs/group_audit"
    val_path = root / "data/processed/robust_v2/val.csv"
    val = pd.read_csv(val_path, keep_default_na=False)
    group_id, _ = identify_group(val)
    predictions = load_predictions(val, counterfactual)
    summary = build_summary(val, predictions, group_id)
    pairs = cross_label_pairs(val, counterfactual)
    if len(pairs) != 10:
        raise ValueError(f"Expected 10 cross-label pairs at cosine >= 0.95, found {len(pairs)}")
    summary_csv = counterfactual / "summary.csv"
    checks = consistency_checks(summary, summary_csv)
    checks["ten_cross_label_pairs"] = len(pairs) == 10
    checks["group_composition"] = True
    if not (checks["group_plus_rest_equals_all"] and checks["matches_6_6_summary"]
            and checks["matches_readme_reference_values"] and checks["ten_cross_label_pairs"]):
        raise AssertionError(f"Consistency checks failed: {json.dumps(checks, ensure_ascii=False)}")

    output.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output / "group_summary.csv", index=False, encoding="utf-8-sig")
    pairs.to_csv(output / "cross_label_pairs.csv", index=False, encoding="utf-8-sig")
    make_figure(summary, output / "comparison.png")
    report = {
        "analysis": "6.7 group audit (post-hoc after observing validation results)",
        "warning": "Phân tích sau khi quan sát kết quả validation; không dùng để chọn mô hình hoặc kết luận trên test.",
        "dataset": "data/processed/robust_v2/val.csv",
        "split": "validation",
        "samples": int(len(val)),
        "group_prefix": GROUP_PREFIX,
        "group_id": group_id,
        "group_samples": 3193,
        "group_labels": {"0": 0, "1": 3193},
        "rest_samples": 5566,
        "rest_labels": {"0": int((val.loc[val.group_id != group_id, "label"] == 0).sum()),
                        "1": int((val.loc[val.group_id != group_id, "label"] == 1).sum())},
        "models": list(MODELS),
        "cases": list(CASES),
        "case_labels": CASE_LABELS,
        "source_counterfactual": str(counterfactual),
        "source_official": str(source),
        "checks": checks,
        "rows": summary.replace({np.nan: None}).to_dict(orient="records"),
        "cross_label_pairs": pairs.replace({np.nan: None}).to_dict(orient="records"),
        "cross_label_review": (
            "10 cặp đều là Fake validation gần nhất với Real train; cùng chủ đề/khung câu nhưng "
            "khẳng định y khoa bị đảo nghĩa hoặc phủ định, không phải trùng khớp nguyên văn. "
            "Cosine cao là dấu hiệu tương đồng cấu trúc/chủ đề, chưa đủ kết luận rò rỉ nhãn."
        ),
    }
    (output / "group_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    (output / "README.md").write_text(build_readme(summary, pairs, checks, group_id), encoding="utf8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Phân tích nhóm 6.7 trên validation Robust V2")
    parser.add_argument("--source", type=Path, default=ROOT / "DACN_Official_Results")
    parser.add_argument("--counterfactual", type=Path, default=ROOT / "outputs/counterfactual")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/group_audit")
    args = parser.parse_args()
    report = run_audit(source=args.source, counterfactual=args.counterfactual, output=args.output)
    print(json.dumps({
        "group_id": report["group_id"],
        "group_samples": report["group_samples"],
        "rows": len(report["rows"]),
        "cross_label_pairs": len(report["cross_label_pairs"]),
        "checks": {k: v for k, v in report["checks"].items()
                   if isinstance(v, bool)},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
