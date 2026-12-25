"""Khảo sát cụm dẫn nhập trên train Robust V2, mỗi cụm tính một lần mỗi dòng."""
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from unicodedata import normalize

import pandas as pd
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/processed/robust_v2/train.csv"
OUTPUT = ROOT / "outputs/intro_audit"
GROUPS = {
    "Truyền miệng": ["nghe đồn", "nghe nói", "đồn rằng", "người ta nói", "người ta bảo",
                     "có người bảo", "có người nói", "tin đồn", "theo thông tin được chia sẻ"],
    "Kêu gọi": ["mọi người ơi", "cả nhà ơi", "chia sẻ gấp", "lan truyền ngay",
                "bí mật", "sốc", "bất ngờ"],
    "Quan điểm": ["theo một số quan điểm phổ biến", "một số thông tin chia sẻ rằng",
                  "nhiều người cho rằng", "trên thực tế"],
    "Khung diễn đạt": ["trong thực hành y tế", "trong thực hành y khoa", "khi chăm sóc sức khỏe",
                       "trong y học thường thức", "xét trên cơ sở khoa học sức khỏe",
                       "về mặt sinh lý và sức khỏe", "ghi nhận y khoa cho thấy",
                       "một thực tế y khoa rõ ràng là", "theo ghi nhận y học hiện đại"],
    "Biên tập": ["tóm tắt", "tổng hợp", "tổng hợp nội dung", "tóm lược chi tiết",
                 "điểm chính", "điểm chính cần nắm", "nội dung rút gọn", "ghi nhận chuyên môn"],
}
PHRASES = {p: k for k, phrases in GROUPS.items() for p in phrases}
PATTERN = re.compile(r"(?<!\w)(?=(" + "|".join(map(re.escape, sorted(PHRASES, key=len, reverse=True))) + r")(?!\w))")


def matches(text):
    s = normalize("NFC", text).casefold().strip()
    for m in PATTERN.finditer(s):
        p = m[1]
        lead = not s[:m.start()].strip(' “"‘«([{–-•')
        tail = s[m.end(1):]
        candidate = bool(lead and PHRASES[p] == "Biên tập" and re.match(r"^\s*:\s*\w", tail))
        yield p, lead, candidate


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    counts = defaultdict(Counter)
    totals = Counter()
    examples = []
    groups = defaultdict(set)
    unique = defaultdict(Counter)
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            label = int(row["label"])
            totals[label] += 1
            seen = set()
            for phrase, lead, candidate in matches(row["clean_text"]):
                if phrase in seen:
                    continue
                seen.add(phrase)
                counts[phrase]["any", label] += 1
                if lead:
                    groups[phrase].add(row["group_id"])
                    counts[phrase]["start", label] += 1
                    unique[PHRASES[phrase]][label] += 1
                if candidate:
                    unique["Ứng viên có dấu hai chấm"][label] += 1
                    counts[phrase]["candidate", label] += 1
                if counts[phrase]["any", label] <= 3 or (lead and counts[phrase]["start", label] <= 3):
                    examples.append([i, phrase, label, lead, candidate, row["clean_text"]])
    rows = []
    for phrase, category in PHRASES.items():
        c = counts[phrase]
        f, r = c["start", 0], c["start", 1]
        rows.append(dict(category=category, phrase=phrase, anywhere_fake=c["any", 0],
                         anywhere_real=c["any", 1], start=f+r, start_fake=f, start_real=r,
                         fake_share_pct=100*f/(f+r) if f+r else None,
                         pct_of_fake=100*f/totals[0], pct_of_real=100*r/totals[1],
                         groups=len(groups[phrase]), candidate_fake=c["candidate", 0],
                         candidate_real=c["candidate", 1]))
    table = pd.DataFrame(rows).sort_values("start", ascending=False)
    table.to_csv(OUTPUT / "phrases.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(examples, columns=["row", "phrase", "label", "start", "candidate", "clean_text"]).to_csv(
        OUTPUT / "examples.csv", index=False, encoding="utf-8-sig")
    summary = {"source": str(SOURCE.relative_to(ROOT)), "labels": totals, "starts": unique}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf8")
    print(summary)
    top = table.head(14).iloc[::-1]
    fig = Figure(figsize=(10, 6), layout="constrained")
    ax = fig.subplots()
    ax.barh(top.phrase, top.start_fake, label="Fake", color="#ac4827")
    ax.barh(top.phrase, top.start_real, left=top.start_fake, label="Real", color="#146682")
    for y, n in enumerate(top.start):
        ax.text(n+9, y, str(n), va="center")
    ax.set(xlim=(0, top.start.max()*1.13), xlabel="Số văn bản bắt đầu bằng cụm từ",
           title="14 cụm dẫn nhập phổ biến nhất trong danh sách khảo sát trên train Robust V2")
    ax.legend(loc="lower right")
    fig.savefig(OUTPUT / "phrases.png", dpi=300)


if __name__ == "__main__":
    main()
