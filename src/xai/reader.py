"""Phân biệt cách viết của câu và thay đổi đo được khi phân loại."""
import re

# Danh sách đóng. Chỉ gửi các cụm chuẩn có sẵn, không sao chép chuỗi tùy ý.
CUES = (
    ("thu hút chú ý", ("sốc", "cảnh báo", "khẩn cấp")),
    ("phủ định", ("không có tác dụng", "không nên", "không thể", "chưa bao giờ",
                   "không cần", "chưa có", "không hề", "không muốn")),
    ("khẳng định tuyệt đối", ("mọi loại", "hoàn toàn", "chắc chắn", "tuyệt đối", "duy nhất")),
    ("lời kể", ("nghe đồn", "nghe nói", "nghe bác sĩ", "người ta nói")),
    ("khả năng", ("có thể", "nguy cơ")),
    ("điều kiện", ("chỉ cần", "chỉ một")),
    ("phạm vi", ("một trong những",)),
    ("thân mật", ("nha", "nhé", "ae")),
)


STYLE = {
    "thu hút chú ý": "giúp thu hút sự chú ý của người đọc",
    "phủ định": "mang ý phủ định, giúp bác bỏ hoặc giới hạn một nhận định",
    "khẳng định tuyệt đối": "tạo cảm giác khẳng định tuyệt đối, không chừa ngoại lệ",
    "lời kể": "cho thấy người viết đang thuật lại lời kể của người khác",
    "khả năng": "nêu một khả năng chứ chưa khẳng định chắc chắn",
    "điều kiện": "gợi ý rằng chỉ cần một điều kiện đơn giản",
    "phạm vi": "giới hạn phạm vi nhận xét, còn nhiều trường hợp khác",
    "thân mật": "tạo giọng điệu thân mật như khi trò chuyện",
}


def marker(text):
    for kind, terms in CUES:
        for term in terms:
            if re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text.casefold()):
                return kind, term
    return None


def describe(ev):
    relation = ev["relation"]
    if relation == "truncated":
        return "Mô hình chỉ đọc phần đầu. Hãy thử một câu ngắn hơn để xem cụm nào ảnh hưởng đến dự đoán."
    if relation == "unavailable":
        return "Câu này chưa có đủ cụm từ để thử bỏ riêng từng phần."
    if relation == "negligible":
        return "Bỏ riêng từng cụm đã thử gần như không làm thay đổi dự đoán. Chưa có đủ căn cứ để chỉ ra một cụm quyết định."
    phrase, label = ev["phrase"], ev["label"]
    other = "tin thật" if label == "tin giả" else "tin giả"
    flipped = ev["after"] < .5 or (ev["after"] == .5 and label == "tin giả")
    if flipped:
        message = f'Khi bỏ “{phrase}”, mô hình đổi dự đoán từ {label} sang {other}.'
    elif abs(ev["delta_pp"]) < 1:
        message = (f'Bỏ “{phrase}” làm xác suất thay đổi nhiều nhất trong các cụm đã thử, '
                   'nhưng mức chênh vẫn dưới một điểm phần trăm.')
    elif ev["delta_pp"] < 0:
        message = f'Khi bỏ “{phrase}”, mô hình vẫn chọn {label} nhưng mức tin cậy giảm.'
    else:
        message = f'Khi bỏ “{phrase}”, mô hình càng nghiêng về {label}. Cụm này làm yếu đi dự đoán ban đầu.'
    if re.search(r"\b(không|chưa|chẳng|đừng|chớ|chả)\b", phrase, re.I):
        message += " Bỏ phần phủ định có thể đảo nghĩa câu."
    return message


def caution(ev):
    if not ev["lime_reliable"]:
        return "LIME chưa mô phỏng sát dự đoán này, nên chưa thể xác định chắc chắn vai trò của từng từ."
    if ev["relation"] == "agree":
        verb = "ủng hộ" if ev["weight"] > 0 else "làm giảm điểm của"
        return f'LIME cũng cho thấy “{ev["word"]}” {verb} nhãn {ev["label"]}.'
    return {
        "conflict": "Thử bỏ cả cụm và phân tích từng từ cho kết quả trái chiều.",
        "mixed": "Một số từ trong cụm làm tăng điểm, số khác lại làm giảm điểm.",
        "unmatched": "LIME chưa tách được ảnh hưởng riêng của cụm này tại vị trí đang xét.",
    }.get(ev["relation"], "")

