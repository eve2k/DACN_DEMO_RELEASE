/**
 * Các hàm định dạng dùng chung.
 * API có thể trả về tỉ lệ dạng 0–1 hoặc dạng phần trăm (0–100) tùy báo cáo,
 * vì vậy `toPercent` chuẩn hóa một cách phòng thủ.
 */

function isBlank(value) {
  return value === null || value === undefined || value === "";
}

export function toPercent(value) {
  if (isBlank(value)) return null;
  const number = Number(value);
  if (!Number.isFinite(number)) return null;
  return Math.abs(number) <= 1.5 ? number * 100 : number;
}

export function formatPercent(value, digits = 2) {
  const percent = toPercent(value);
  if (percent === null) return "—";
  return `${percent.toFixed(digits)}%`;
}

export function formatProbability(value, digits = 2) {
  if (isBlank(value)) return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return `${(number * 100).toFixed(digits)}%`;
}

export function formatDelta(value, digits = 2) {
  if (isBlank(value)) return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  const sign = number > 0 ? "+" : "";
  return `${sign}${number.toFixed(digits)} pp`;
}

export function formatNumber(value) {
  if (isBlank(value)) return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return number.toLocaleString("vi-VN");
}

export function formatMs(value) {
  if (isBlank(value)) return "—";
  const number = Number(value);
  if (!Number.isFinite(number)) return "—";
  return `${number.toLocaleString("vi-VN", {
    maximumFractionDigits: 1,
    minimumFractionDigits: 0,
  })} ms`;
}

export function formatDateTime(value) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return date.toLocaleString("vi-VN", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function cx(...classes) {
  return classes.filter(Boolean).join(" ");
}

export const LABEL_STYLES = {
  Fake: {
    vi: "Tin giả",
    badge: "border-rose-200 bg-rose-50 text-rose-700",
    dot: "bg-rose-500",
    bar: "bg-rose-500",
    soft: "bg-rose-50",
    text: "text-rose-700",
  },
  Real: {
    vi: "Thông tin thật",
    badge: "border-emerald-200 bg-emerald-50 text-emerald-700",
    dot: "bg-emerald-500",
    bar: "bg-emerald-500",
    soft: "bg-emerald-50",
    text: "text-emerald-700",
  },
};

export function getLabelStyle(labelName) {
  return LABEL_STYLES[labelName] || LABEL_STYLES.Fake;
}

export function truncateText(text, max = 260) {
  const value = String(text || "");
  if (value.length <= max) return value;
  return `${value.slice(0, max).trimEnd()}…`;
}
