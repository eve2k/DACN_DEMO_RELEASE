"""Đo xác suất khi bỏ từng cụm ở đúng một vị trí trong câu đã làm sạch."""
import re

from src.datasets.intro_expanded import prepare_text
from src.xai.lime_explainer import word_tokens

NEGATION = {"không", "chưa", "chẳng", "chả", "đừng", "chớ"}


# Ưu tiên các cụm có nghĩa trọn vẹn, không nối qua dấu câu.
PATTERNS = re.compile(
    r"(?:không có (?:tác dụng|bằng chứng)|chưa có (?:bằng chứng|cơ sở)|"
    r"chưa bao giờ|không hề|chữa khỏi hoàn toàn|khỏi hẳn|"
    r"(?:tăng|giảm) (?:đáng kể )?nguy cơ|(?:chỉ )?sau \d+ (?:giờ|ngày|tuần|tháng)|"
    r"(?:mỗi|hàng) (?:ngày|tuần|tháng|năm)|không cần thuốc|"
    r"chỉ cần|mọi loại|hoàn toàn đủ|hoàn toàn|nghe nói|nghe đồn|rửa tay|chữa khỏi)\b",
    re.IGNORECASE,
)
BOUNDARY = {"và", "nhưng", "hoặc", "mà", "là", "thì", "với", "để", "của", "từ", "do"}


def spans(text):
    words = []
    pos = 0
    for word in word_tokens(text):
        start = text.index(word, pos)
        pos = start + len(word)
        words.append((start, pos, word.casefold()))
    ends = {end: j + 1 for j, (_, end, _) in enumerate(words)}
    i = 0
    while i < len(words):
        start, end, word = words[i]
        match = PATTERNS.match(text, start)
        if match and match.end() in ends:
            yield start, match.end()
            i = ends[match.end()]
            continue
        i += 1
        if word in BOUNDARY:
            continue
        # Ghép hai từ đơn hoặc giữ phủ định cùng động từ tình thái và vị ngữ.
        negated = word in NEGATION
        if i < len(words) and text[end:words[i][0]].isspace():
            following = words[i][2]
            if following not in BOUNDARY and (negated or (
                    len(words) > 2 and " " not in word and following not in NEGATION
                    and not PATTERNS.match(text, words[i][0]))):
                end = words[i][1]
                i += 1
                if (negated and following in {"thể", "nên", "được", "phải", "có", "cần"}
                        and i < len(words) and words[i][2] not in BOUNDARY
                        and text[end:words[i][0]].isspace()):
                    end = words[i][1]
                    i += 1
        yield start, end


def occlude(text, wrapper, label, before, limit, truncated=False):
    if truncated:
        return {"rows": [], "reason": "Văn bản bị cắt. Hãy nhập câu ngắn hơn để việc bỏ cụm không kéo thêm từ ngoài giới hạn vào dự đoán."}
    candidates = []
    for start, end in spans(text):
        edited = text[:start] + " " + text[end:]
        clean = prepare_text(edited, wrapper.filter_version).text
        if re.search(r"\w", clean):
            candidates.append((start, end, edited))
    if not candidates:
        return {"rows": [], "reason": "Không còn đủ từ sau khi bỏ cụm."}
    probs = wrapper.predict_proba([item[2] for item in candidates])
    rows = []
    for (start, end, _), distribution in zip(candidates, probs):
        after = float(distribution[label])
        rows.append(dict(phrase=text[start:end], start=start, end=end,
                         before=before, after=after, delta_pp=(after-before)*100))
    rows.sort(key=lambda row: abs(row["delta_pp"]), reverse=True)
    return {"rows": rows[:limit], "tested": len(rows)}
