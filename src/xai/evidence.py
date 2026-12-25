"""Đối chiếu LIME với phép bỏ cụm trên cùng nhãn PhoBERT."""
from src.xai.summary import MIN_R2, finite


def evidence(result):
    label = ("tin giả", "tin thật")[result["label"]]
    rows = result.get("occlusion", {}).get("rows", [])
    r2 = result.get("r2")
    reliable = finite(r2) and r2 >= MIN_R2
    estimate = result.get("local_prediction")
    prob = result.get("probabilities", {}).get("real" if result["label"] else "fake")
    if finite(estimate) and finite(prob) and abs(estimate - prob) > .10:
        reliable = False
    out = {"label": label, "lime_reliable": reliable, "relation": "unavailable"}
    if result.get("truncated"):
        return dict(out, relation="truncated")
    if not rows:
        return out
    row = max(rows, key=lambda v: abs(v["delta_pp"]))
    delta = row["delta_pp"]
    if abs(delta) < 0.005:
        return dict(out, relation="negligible")
    out.update(phrase=row["phrase"], start=row["start"], end=row["end"],
               before=row["before"], after=row["after"], delta_pp=delta)
    if not reliable:
        return dict(out, relation="weak")
    # LIME gộp các lần xuất hiện của cùng từ. Không gán trọng số đó cho riêng một vị trí.
    hits = []
    for item in result.get("features", []):
        word, weight = item["word"], item["weight"]
        positions = item.get("positions", [])
        if not finite(weight) or not weight or len(positions) != 1:
            continue
        pos = positions[0]
        if (row["start"] <= pos and pos + len(word) <= row["end"]
                and result["text"][pos:pos + len(word)] == word):
            hits.append((word, weight))
    if not hits:
        return dict(out, relation="unmatched")
    if len({w > 0 for _, w in hits}) > 1:
        return dict(out, relation="mixed")
    word, weight = max(hits, key=lambda pair: abs(pair[1]))
    return dict(out, relation="agree" if weight * delta < 0 else "conflict",
                word=word, weight=weight)


def number(value):
    return f"{value:.2f}".replace(".", ",")


def local_explanation(ev):
    relation = ev["relation"]
    label = ev["label"]
    if relation == "truncated":
        return "PhoBERT chỉ đọc phần đầu văn bản nên chưa thể đánh giá việc bỏ từng cụm trong toàn bài."
    if relation == "unavailable":
        return "Câu quá ngắn để so sánh dự đoán sau khi bỏ một cụm từ."
    if relation == "negligible":
        return "Bỏ từng cụm đã thử làm xác suất thay đổi dưới 0,005 điểm phần trăm."
    direction = "giảm" if ev["delta_pp"] < 0 else "tăng"
    change = number(abs(ev["delta_pp"]))
    return (f'Khi bỏ “{ev["phrase"]}”, xác suất PhoBERT gán cho nhãn {label} '
            f'{direction} {change} điểm phần trăm.')


def lime_note(ev):
    if not ev["lime_reliable"]:
        return "LIME chưa mô phỏng tốt dự đoán này nên chưa thể kết luận từ nào ảnh hưởng nhất."
    relation = ev["relation"]
    if relation == "agree":
        effect = "tăng" if ev["weight"] > 0 else "giảm"
        return f'LIME cũng ước tính “{ev["word"]}” góp phần làm {effect} điểm của nhãn này.'
    return {
        "conflict": "LIME và phép bỏ cụm cho tín hiệu trái chiều. Chưa thể quy dự đoán cho một từ.",
        "mixed": "Các từ trong cụm có ảnh hưởng trái chiều theo LIME.",
        "unmatched": "LIME chưa cung cấp trọng số riêng cho vị trí này để đối chiếu.",
    }.get(relation, "")

