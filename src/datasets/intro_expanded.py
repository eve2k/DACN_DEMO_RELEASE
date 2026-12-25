"""Lọc dẫn nhập có phiên bản trước khi tách từ."""
import re

from src.datasets.intro_filter import Edit, _alternatives, _TAG
from src.datasets.preprocessing import normalize

EXPANDED = "expanded_104"
_PREFIX = re.compile(
    r"(?:" + _alternatives((
        "nghe đồn", "nghe nói", "tôi nghe nói", "người ta bảo rằng",
        "có người nói", "nhiều người cho rằng", "theo một số quan điểm phổ biến",
    )) + r")(?:\s*[,–—:]\s*|\s+)(?=[^\W_])", re.I,
)
_CALL = re.compile(
    r"(?:hãy cùng tìm hiểu|cùng tìm hiểu|đừng bỏ lỡ|mời bạn đọc tiếp)"
    r"\s*[:.!–—]\s*(?=[^\W_])", re.I,
)
_PROTECTED = re.compile(
    r'''[?!"“”‘’«»]|(?<!\w)'|'(?!\w)|\b(?:không|chưa|chẳng|chả|đừng|chớ|'''
    r"nhưng|tuy nhiên|trái lại|trái với|ngược lại|thực ra|thực chất|"
    r"bác bỏ|phủ nhận|phản bác|đính chính|sai sự thật|tin giả|lầm tưởng|"
    r"hiểu lầm|ngộ nhận|thất thiệt|vô căn cứ|sai lầm|không đúng|"
    r"theo|nguồn|trích dẫn|dẫn lời|cho biết|công bố|nói rằng|"
    r"khẳng định|cảnh báo|thay vì)\b", re.I,
)


def prepare_text(text: str, version: str = "original") -> Edit:
    """Chỉ bỏ chuỗi dẫn nhập ở đầu bài nếu thân bài vượt qua quy tắc bảo vệ."""
    text = normalize(text)
    if version == "original":
        return Edit(text)
    if version != EXPANDED:
        raise ValueError(f"Phiên bản lọc không hỗ trợ: {version}")
    offset = 0
    rules = []
    while match := (_TAG.match(text, offset) or _PREFIX.match(text, offset)
                    or _CALL.match(text, offset)):
        rules.append("editorial" if match.re is _TAG else
                     "rumor" if match.re is _PREFIX else "call")
        offset = match.end()
    body = text[offset:]
    if not rules or len(body.split()) < 4 or _PROTECTED.search(body):
        return Edit(text)
    return Edit(body, "+".join(rules), text[:offset])
