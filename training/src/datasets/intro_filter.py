"""Quy tắc đầu bài từ khảo sát train Robust V2 (10.1), áp dụng trước tách từ."""
import re
from dataclasses import dataclass

LEVELS = ("light", "medium", "extended")
EDITORIAL = (
    "tóm tắt", "tổng hợp", "tổng hợp nội dung", "tóm lược chi tiết",
    "điểm chính", "điểm chính cần nắm", "nội dung rút gọn", "ghi nhận chuyên môn",
)
# Giữ chủ thể, số lượng và phạm vi của lời dẫn. Không biến lời kể thành sự thật.
PARAPHRASES = {
    "nhiều người cho rằng": "Theo ý kiến của nhiều người,",
    "một số thông tin chia sẻ rằng": "Theo một số thông tin được chia sẻ,",
    "theo một số quan điểm phổ biến,": "Theo một số cách nhìn phổ biến,",
    "trong y học thường thức,": "Về y học thường thức,",
    "về mặt sinh lý và sức khỏe,": "Xét về sinh lý và sức khỏe,",
    "khi chăm sóc sức khỏe,": "Trong lúc chăm sóc sức khỏe,",
    "theo ghi nhận y học hiện đại,": "Theo ghi nhận của y học hiện đại,",
    "ghi nhận y khoa cho thấy": "Ghi nhận trong y khoa cho thấy",
}


def _alternatives(phrases):
    return "|".join(map(re.escape, sorted(phrases, key=len, reverse=True)))


_TAG = re.compile(r"(" + _alternatives(EDITORIAL) + r")\s*:\s*(?=[^\W_])", re.I)
_FACT = re.compile(r"trên thực tế,\s+(?=[^\W_])", re.I)
_FRAME = re.compile(r"(" + _alternatives(PARAPHRASES) + r")\s+(?=[^\W_])", re.I)
# Chặn trên toàn bài, kể cả khi dấu hiệu bác bỏ xuất hiện ở câu sau.
_SENSITIVE = re.compile(
    r'[?!“”"«»]|\b(?:nhưng|tuy|song|ngược lại|trái lại|trái với|thay vì|dù|'
    r'không|chưa|chẳng|chả|đừng|chớ|chối bỏ|bác bỏ|phủ nhận|sai|nhầm|vô căn cứ|'
    r'đính chính|phản bác|phản đối|phản biện|hiểu lầm|tin giả|thất thiệt|'
    r'lầm tưởng|ngộ nhận|phủ định|trái ngược|bịa đặt|hoang đường|vô lý|giả mạo|'
    r'bác (?:tin|thông tin|quan điểm|ý kiến|luận điệu)|tưởng rằng|phản khoa học|'
    r'tin vịt|suy đoán|đúng hơn|thay vào đó|mâu thuẫn|trái hẳn|thực chất|'
    r'đồn|nghe nói|cho rằng|theo|nói|chia sẻ|khẳng định|tuyên bố|cảnh báo|'
    r'có thể|có lẽ|dường như|chắc chắn|nghi ngờ|thực ra|sự thật|thực tế)\b', re.I)


@dataclass(frozen=True)
class Edit:
    text: str
    rule: str = ""
    removed: str = ""
    inserted: str = ""


def filter_intro(text: str, level: str) -> Edit:
    """Xét một tiền tố trên clean_text NFC gốc, không xóa dây chuyền."""
    if level not in LEVELS:
        raise ValueError(level)
    lead = text.lstrip()
    indent = text[:len(text) - len(lead)]
    match = _TAG.match(lead)
    rule, replacement = "editorial", ""
    if not match and level != "light":
        match = _FACT.match(lead)
        rule = "discourse"
    if not match and level == "extended":
        match = _FRAME.match(lead)
        if match:
            replacement = PARAPHRASES[match[1].casefold()] + " "
            rule = "paraphrase"
    if not match:
        return Edit(text)
    body = lead[match.end():]
    if rule != "editorial" and (len(body.split()) < 4 or _SENSITIVE.search(body)):
        return Edit(text)
    return Edit(indent + replacement + body, rule, match[0], replacement)
