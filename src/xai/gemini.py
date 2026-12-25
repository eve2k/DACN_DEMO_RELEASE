"""Diễn giải số đo đã ẩn văn bản. Chỉ máy cục bộ biết câu gốc và các cụm từ."""
import os
import re
from functools import lru_cache
from pathlib import Path

import httpx

from .reader import STYLE, caution, describe, marker
from .evidence import evidence, lime_note, local_explanation, number

MODEL = "gemini-3.1-flash-lite"
URL = f"https://generativelanguage.googleapis.com/v1beta/models/{MODEL}:generateContent"
ROOT = Path(__file__).resolve().parents[2]


def api_key(root=ROOT):
    for name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        if os.getenv(name, "").strip():
            return os.environ[name].strip()
    paths = [root / ".env"]
    for path in paths:
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
        except (OSError, UnicodeError):
            continue
        for line in lines:
            name, _, value = line.partition("=")
            value = value.split("#", 1)[0].strip().strip("\"'").strip()
            if name.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and value:
                return value
    return ""


def prompt(delta, relation):
    direction = "giảm" if delta < 0 else "tăng"
    return (
        "Diễn giải phép thử của PhoBERT bằng đúng một câu tiếng Việt tự nhiên, dễ hiểu. "
        f"Khi loại một cụm, xác suất nhãn ban đầu {direction} {abs(delta):.2f} điểm phần trăm. "
        f"Đối chiếu LIME: {relation}. Chỉ mô tả phép bỏ cụm, máy chủ sẽ bổ sung nhận xét LIME. "
        "Giữ nguyên các ký hiệu [CUM], [NHAN], [MUC] thay cho cụm, nhãn và mức thay đổi. "
        "Không ghi số, không nhận xét y khoa. Có thể đổi cách diễn đạt. Ví dụ đúng dạng: "
        f"Khi bỏ [CUM] khỏi câu, xác suất PhoBERT gán cho nhãn [NHAN] {direction} [MUC] điểm phần trăm."
    )


def validate(sentence, direction):
    # Chỉ nhận phát biểu về kết quả đo, đúng chiều, đúng ba vị trí cần điền.
    pattern = (
        r"(?:Khi|Sau khi|Nếu) (?:bỏ|loại bỏ|lược bỏ|bỏ đi) (?:cụm từ |cụm )?\[CUM\]"
        r"(?: khỏi (?:câu|văn bản|đoạn văn))?, (?:xác suất|khả năng) "
        r"(?:PhoBERT (?:gán cho|dự đoán|chọn) |của )?(?:nhãn )?\[NHAN\] "
        rf"(?:đã |sẽ )?{direction} (?:đi |thêm )?\[MUC\] điểm phần trăm\.?"
    )
    return bool(re.fullmatch(pattern, sentence))


@lru_cache(maxsize=128)
def generate(delta, relation, key):
    response = httpx.post(
        URL, headers={"x-goog-api-key": key},
        json={"contents": [{"parts": [{"text": prompt(delta, relation)}]}],
              "generationConfig": {"temperature": 0.2, "maxOutputTokens": 512}},
        timeout=8, follow_redirects=False,
    )
    response.raise_for_status()
    candidate = response.json()["candidates"][0]
    if candidate.get("finishReason") != "STOP":
        raise ValueError("incomplete")
    sentence = candidate["content"]["parts"][-1]["text"].strip()
    if not validate(sentence, "giảm" if delta < 0 else "tăng"):
        raise ValueError("invalid")
    return sentence.rstrip(".") + "."


def explain_result(result, requested=False, local=True):
    ev = evidence(result)
    output = dict(evidence=ev, text=local_explanation(ev), note=lime_note(ev),
                  source="local", status="disabled")
    if not requested:
        return output
    if not local:
        return dict(output, status="local_only")
    if "delta_pp" not in ev:
        return dict(output, status="insufficient")
    key = api_key()
    if not key:
        return dict(output, status="missing_key")
    try:
        delta = round(ev["delta_pp"], 2)
        sentence = generate(delta, ev["relation"], key)
    except httpx.HTTPStatusError as exc:
        code = exc.response.status_code
        status = {400: "configuration", 401: "configuration", 403: "configuration",
                  429: "quota"}.get(code, "unavailable")
        return dict(output, status=status)
    except (httpx.HTTPError, TypeError, ValueError, AttributeError, KeyError, IndexError):
        return dict(output, status="unavailable")
    sentence = (sentence.replace("[NHAN]", ev["label"])
                .replace("[MUC]", number(abs(delta))).replace("[CUM]", f'“{ev["phrase"]}”'))
    return dict(output, text=sentence, source="gemini", status="ok")



@lru_cache(maxsize=128)
def language_comment(kind, term, key):
    """Chỉ đưa một dấu hiệu ngôn ngữ trong danh sách chuẩn tới Gemini."""
    instruction = (
        f'Viết lại câu sau bằng lời giản dị, chỉ 8 đến 12 tiếng, giữ nguyên [CUM] và từ khóa "{kind}". '
        f'Câu cần viết lại: [CUM] {STYLE[kind]}. '
        f'Ký hiệu [CUM] đã đại diện cho “{term}”. Không lặp lại từ này trong câu. '
        'Bắt đầu bằng [CUM]. Không nhắc lại ngữ liệu tham khảo. Chỉ trả một câu ngắn, không nhận xét nội dung, không thêm lời khuyên.'
    )
    response = httpx.post(
        URL, headers={"x-goog-api-key": key}, timeout=10, follow_redirects=False,
        json={"contents": [{"parts": [{"text": instruction}]}],
              "generationConfig": {"temperature": 0.3, "maxOutputTokens": 512}},
    )
    response.raise_for_status()
    candidate = response.json()["candidates"][0]
    sentence = candidate["content"]["parts"][-1]["text"].strip()
    if candidate.get("finishReason") != "STOP" or not valid_comment(sentence, kind, term):
        raise ValueError("invalid comment")
    return sentence.replace("[CUM]", f"“{term}”")


def valid_comment(sentence, kind, term=None):
    cues = {
        "phủ định": "phủ định|bác bỏ|ngăn|khuyên|loại trừ",
        "khẳng định tuyệt đối": "tuyệt đối|chắc chắn|toàn bộ|bao quát|ngoại lệ",
        "thu hút chú ý": "chú ý|khẩn|chú tâm|bất ngờ|cảnh giác",
        "lời kể": "kể|truyền|nghe|nguồn|thuật lại",
        "khả năng": "khả năng|có thể|chưa chắc|nhiều",
        "điều kiện": "điều kiện|đơn giản|tối thiểu",
        "phạm vi": "phạm vi|nhiều|một phần",
        "thân mật": "thân|gần gũi|trò chuyện",
    }
    plain = sentence.replace("[CUM]", "").casefold()
    if term and re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", plain):
        return False
    return (sentence.startswith("[CUM] ") and sentence.count("[CUM]") == 1 and 5 <= len(sentence.split()) <= 26
            and re.fullmatch(r"(?:[^\W\d_]|[ ,\-])+[.]?", plain.strip())
            and re.search(cues[kind], plain)
            and not re.search(r"\b(tin giả|tin thật|sự thật|mô hình|dự đoán|phobert|lime|bệnh|thuốc|bác sĩ|chữa|điều trị|hãy|bạn nên|đúng|sai)\b", plain))


def reader_result(result, requested, local):
    ev = evidence(result)
    out = dict(evidence=ev, text=describe(ev), note=caution(ev),
               source="local", status="disabled", comment=None)
    cue = marker(result["text"]) if not result.get("truncated") else None
    if cue:
        kind, term = cue
        out["comment"] = f'“{term}” {STYLE[kind]}.'
    if not requested:
        return out
    if not local:
        return dict(out, status="local_only")
    if not cue:
        return dict(out, status="no_marker")
    key = api_key()
    if not key:
        return dict(out, status="missing_key")
    try:
        comment = language_comment(*cue, key)
    except httpx.HTTPStatusError as exc:
        status = {400: "configuration", 401: "configuration", 403: "configuration",
                  429: "quota"}.get(exc.response.status_code, "unavailable")
        return dict(out, status=status)
    except (httpx.HTTPError, TypeError, ValueError, AttributeError, KeyError, IndexError):
        return dict(out, status="unavailable")
    return dict(out, source="gemini", status="ok", comment=comment)
