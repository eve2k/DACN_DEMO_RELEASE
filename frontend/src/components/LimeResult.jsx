import { MODEL_NAMES, displayModelNames } from "../modelNames.js";
import {
  Download,
  ExternalLink,
  Info,
  Scissors,
  Sparkles,
} from "lucide-react";
import {
  cx,
  formatMs,
  formatNumber,
  formatProbability,
  getLabelStyle,
} from "../lib/format.js";
import { LabelBadge, MetaItem, ProbabilityBars } from "./ui.jsx";

function formatNumberOrDash(value, digits = 4) {
  if (value === null || value === undefined || value === "") return "—";
  const number = Number(value);
  return Number.isFinite(number) ? number.toFixed(digits) : "—";
}

export default function LimeResult({ result }) {
  if (!result) return null;

  const features = [...(result.features || [])].sort(
    (a, b) => Math.abs(Number(b.weight)) - Math.abs(Number(a.weight)),
  );
  const maxAbs = Math.max(
    1e-9,
    ...features.map((feature) => Math.abs(Number(feature.weight))).filter(Number.isFinite),
  );
  const style = getLabelStyle(result.label_name);
  // Khớp tên tệp máy chủ đặt cho tệp tải về: lime_<8 ký tự đầu của id>.<kind>
  const fileStem = `lime_${String(result.id || "explanation").slice(0, 8)}`;
  const htmlName = `${fileStem}.html`;
  const pngName = `${fileStem}.png`;

  return (
    <article className="animate-fade-up" aria-label="Kết quả giải thích LIME">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-base font-bold text-slate-900">Kết quả giải thích LIME</h3>
            <span className="chip border-slate-200 bg-slate-50 text-slate-600">
              {MODEL_NAMES[result.model] || result.model}
            </span>
          </div>
          <div className="mt-2 flex flex-wrap items-center gap-2">
            <LabelBadge labelName={result.label_name} />
            <span className={cx("text-xs font-medium", style.text)}>
              Lớp được giải thích: {result.label}
            </span>
          </div>
        </div>

        <div className="flex flex-wrap gap-2">
          {result.html_url ? (
            <a
              href={`${result.html_url}?download=1`}
              download={htmlName}
              className="btn btn-secondary px-3 py-2 text-xs"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
              Tải HTML
            </a>
          ) : null}
          {result.png_url ? (
            <a
              href={`${result.png_url}?download=1`}
              download={pngName}
              className="btn btn-secondary px-3 py-2 text-xs"
            >
              <Download className="h-3.5 w-3.5" aria-hidden="true" />
              Tải PNG
            </a>
          ) : null}
          {result.html_url ? (
            <a
              href={result.html_url}
              target="_blank"
              rel="noopener noreferrer"
              className="btn btn-ghost border border-slate-200 px-3 py-2 text-xs"
            >
              <ExternalLink className="h-3.5 w-3.5" aria-hidden="true" />
              Mở HTML
            </a>
          ) : null}
        </div>
      </div>

      {(result.html_url || result.png_url) ? (
        <p className="mt-2 text-[11px] text-slate-500">
          Tệp: {htmlName}
          {result.png_url ? ` · ${pngName}` : ""}
        </p>
      ) : null}

      <div className="mt-4 grid gap-4 md:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-4">
          <ProbabilityBars probabilities={result.probabilities} compact />
        {result.text && (
          <details className="mt-3 rounded-lg bg-slate-50 p-3 text-sm">
            <summary className="cursor-pointer font-medium">Văn bản mô hình phân tích</summary>
            <p className="mt-2 break-words">{result.text}</p>
          </details>
        )}
        </div>
        <dl className="grid grid-cols-2 gap-2">
          <MetaItem
            label="R² (độ trung thực cục bộ)"
            value={formatNumberOrDash(result.r2, 4)}
          />
          <MetaItem
            label="Dự đoán cục bộ"
            value={formatNumberOrDash(result.local_prediction, 4)}
          />
          <MetaItem
            label="Token"
            value={`${formatNumber(result.tokens)} / ${formatNumber(result.max_length)}`}
          />
          <MetaItem label="Thời gian" value={formatMs(result.processing_ms)} />
          <MetaItem
            label="Số mẫu LIME"
            value={formatNumber(result.num_samples)}
          />
          <MetaItem label="Kích thước batch" value={formatNumber(result.batch_size)} />
        </dl>
      </div>

      {result.truncated ? (
        <div className="mt-3 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs leading-relaxed text-amber-900">
          <p className="flex items-start gap-2 font-semibold">
            <Scissors className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
            Văn bản đã bị cắt bớt trước khi giải thích
          </p>
          <p className="mt-1 opacity-90">
            Chỉ {formatNumber(result.max_length)} token đầu tiên được dùng. Các từ ở phần
            bị cắt không xuất hiện trong giải thích.
          </p>
        </div>
      ) : null}

      <p className="mt-5 break-words rounded-xl bg-teal-50 p-4 font-medium leading-relaxed text-teal-950">
        {displayModelNames(result.summary)}
      </p>

      <div className="mt-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h4 className="text-sm font-bold text-slate-900">
            Trọng số từ theo ảnh hưởng tới lớp {result.label_name}
          </h4>
          <span className="text-xs text-slate-500">
            Tổng cộng {formatNumber(features.length)} đặc trưng
          </span>
        </div>

        <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 text-[11px] text-slate-500">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-teal-500" aria-hidden="true" />
            Làm tăng khả năng dự đoán lớp
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-rose-500" aria-hidden="true" />
            Làm giảm khả năng dự đoán lớp
          </span>
        </div>

        {features.length ? (
          <ol className="mt-3 space-y-2.5" aria-label="Danh sách trọng số LIME">
            {features.map((feature, index) => {
              const weight = Number(feature.weight);
              const positive = weight >= 0;
              const width = Math.min(50, (Math.abs(weight) / maxAbs) * 50);
              const positions = Array.isArray(feature.positions)
                ? feature.positions.join(", ")
                : "—";
              return (
                <li
                  key={`${feature.word}-${index}`}
                  className="grid grid-cols-[minmax(4.5rem,9rem)_minmax(0,1fr)_4.25rem] items-center gap-2 sm:gap-3"
                >
                  <span
                    className="truncate text-sm font-medium text-slate-700"
                    title={`${feature.word || "(từ trống)"} · vị trí: ${positions}`}
                  >
                    {feature.word || "(từ trống)"}
                  </span>
                  <span
                    className="relative block h-2.5 rounded-full bg-slate-100"
                    aria-hidden="true"
                    title={`Trọng số ${weight.toFixed(4)}`}
                  >
                    <span className="absolute inset-y-0 left-1/2 w-px bg-slate-300" />
                    <span
                      className={cx(
                        "absolute inset-y-0 rounded-full",
                        positive ? "left-1/2 bg-teal-500" : "right-1/2 bg-rose-500",
                      )}
                      style={{ width: `${Math.max(1, width)}%` }}
                    />
                  </span>
                  <span
                    className={cx(
                      "text-right text-xs font-semibold tabular-nums",
                      positive ? "text-teal-700" : "text-rose-700",
                    )}
                  >
                    {positive ? "+" : ""}
                    {Number.isFinite(weight) ? weight.toFixed(3) : "—"}
                  </span>
                </li>
              );
            })}
          </ol>
        ) : (
          <p className="mt-3 rounded-lg border border-dashed border-slate-300 bg-slate-50 p-4 text-sm text-slate-500">
            Không có đặc trưng nào được trả về cho văn bản này.
          </p>
        )}

        <div className="mt-4 flex items-start gap-2 rounded-lg border border-sky-200 bg-sky-50 p-3 text-xs leading-relaxed text-sky-900">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-sky-600" aria-hidden="true" />
          <p>
            Trọng số LIME chỉ có ý nghĩa cục bộ cho lần dự đoán này và phụ thuộc vào số
            mẫu nhiễu. Đây là công cụ diễn giải mô hình, không phải kiểm chứng y khoa hay
            bằng chứng về tính xác thực của nội dung.
          </p>
        </div>
        <p className="sr-only">
          Xác suất Fake: {formatProbability(result.probabilities?.fake)}; Real:{" "}
          {formatProbability(result.probabilities?.real)}.
        </p>
        <p className="mt-3 flex items-center gap-1.5 text-[11px] text-slate-500">
          <Sparkles className="h-3 w-3" aria-hidden="true" />
          Giải thích được tạo bằng LIME trên pipeline có tách từ tiếng Việt.
        </p>
      </div>
    </article>
  );
}
