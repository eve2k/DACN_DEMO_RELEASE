"""Offline Vietnamese LIME reports with signed word weights."""
import base64
from html import escape
from pathlib import Path
import textwrap

from matplotlib.figure import Figure

from .lime_explainer import NAMES

INK, MUTED = "#152f49", "#456078"
POS, NEG = "#007868", "#bd4930"


def highlighted(result):
    text = result["text"]
    spans = sorted((p, item["word"], item["weight"]) for item in result["features"]
                   for p in item["positions"])
    pieces, end = [], 0
    for start, word, weight in spans:
        if start < end or text[start:start+len(word)] != word:
            raise ValueError("Feature position does not match input")
        pieces.append(escape(text[end:start]))
        style = "pos" if weight >= 0 else "neg"
        pieces.append(f'<mark class="{style}" title="{weight:+.5f}">{escape(word)}</mark>')
        end = start + len(word)
    return "".join(pieces) + escape(text[end:])


def render(result, stem):
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    label = result["prediction"]
    variant = result.get("variant", "M6")
    target, actual = NAMES[label], NAMES[result["label"]]
    prob = result["probabilities"][label]
    status = "Dự đoán đúng" if actual == target else "Dự đoán sai"
    sample = f'{result["split"]} · #{result["row_index"]}'
    tag = "CHẠY THỬ" if result["fast_dev_run"] else "ĐÁNH GIÁ"
    words = [f["word"] for f in result["features"]]
    weights = [f["weight"] for f in result["features"]]
    lines = textwrap.wrap(result["text"], width=92)
    header = 2.1 + 0.26*len(lines)
    chart = max(1, len(words)*0.4)
    height = header + chart + 1.18
    fig = Figure(figsize=(11, height), facecolor="white")
    def line(y, text, size, color=INK, bold=False):
        fig.text(.055, 1-y/height, text, fontsize=size, color=color, va="top",
                 weight="bold" if bold else "normal", parse_math=False)

    line(.24, f'{variant}   /   LIME     •     {sample}     •     {tag}', 11, POS, True)
    line(.60, f"Dự đoán {target}  {prob:.1%}     /     Nhãn gốc {actual}", 19, INK, True)
    for i, text in enumerate(lines):
        line(1.12 + i*.26, text, 11)
    line(header-.5, f"Trọng số LIME đối với lớp {target}", 12, INK, True)
    ax = fig.add_axes([.315, 1-(header+chart)/height, .51, chart/height])
    limit = max(max(map(abs, weights)), 1e-7)
    ax.set(xlim=(-limit*1.08, limit*1.08), ylim=(len(words)-.5, -.5))
    ax.axvline(0, color="#acbccb", lw=1)
    ax.barh(range(len(words)), weights, height=.59, color=[POS if x >= 0 else NEG for x in weights])
    for i, (word, weight) in enumerate(zip(words, weights)):
        ax.text(-1.14*limit, i, word, ha="right", va="center", color=INK, fontsize=11,
                parse_math=False)
        ax.text(1.18*limit, i, f"{weight:+.5f}", va="center", color=INK, fontsize=10)
    ax.set_axis_off()
    line(header+chart+.12, f"Âm → giảm điểm {target}                       Dương → tăng điểm {target}", 11, MUTED)
    line(header+chart+.49, f'{status}    ·    R² cục bộ {result["r2"]:.3f}    ·    '
         f'{result["num_samples"]:,} mẫu LIME    ·    Không dùng để xác minh thông tin y tế.', 10, MUTED)
    png = stem.with_suffix(".png")
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=.25)
    encoded = base64.b64encode(png.read_bytes()).decode("ascii")
    title = escape(f"{variant} · {sample} · {status}")
    html = f"""<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>
body{{font:17px/1.65 system-ui,sans-serif;color:{INK};max-width:960px;margin:auto;padding:24px}}
mark{{border-radius:4px;padding:2px}} .pos{{background:#d9f5ea;color:#005649}}
.neg{{background:#ffe6dc;color:#8b321c}} img{{width:100%}} p{{overflow-wrap:anywhere}}
</style><main><h1>{title}</h1>
<p>{tag} · Nhãn gốc <b>{actual}</b> · Dự đoán <b>{target}</b> ({prob:.2%})</p>
<p><mark class="pos">Tăng điểm {target}</mark> &nbsp; <mark class="neg">Giảm điểm {target}</mark>
 · Di chuột lên từ để xem trọng số.</p>
<p>{highlighted(result)}</p>
<img alt="Biểu đồ trọng số LIME" src="data:image/png;base64,{encoded}">
<p>R² cục bộ {result["r2"]:.3f} đo độ khớp của mô hình tuyến tính trên các văn bản biến đổi.
Điểm mô phỏng tại mẫu gốc {result["local_prediction"]:.4f}, xác suất {variant} {prob:.4f}.
Trọng số phản ánh liên hệ cục bộ, không xác nhận nội dung y tế.</p></main></html>"""
    stem.with_suffix(".html").write_text(html, encoding="utf8")
