export const MODEL_ORDER = ["M2", "M3", "M4", "M5", "M6"];

export const MODEL_INFO = {
  M2: {
    label: "M2",
    name: "PhoBERT + Linear",
    description: "Đặc trưng PhoBERT kết hợp bộ phân loại tuyến tính.",
    accent: "teal",
  },
  M6: {
    label: "M6",
    name: "Hybrid + SupCon",
    description:
      "PhoBERT + CNN đa thang + Attention, huấn luyện với CE và học tương phản.",
    accent: "rose",
  },
};

export const CONDITION_INFO = {
  original: { label: "Gốc", short: "Gốc" },
  no_commas: { label: "Bỏ dấu phẩy", short: "Bỏ phẩy" },
  no_punctuation: { label: "Bỏ dấu câu", short: "Bỏ dấu câu" },
  lowercase: { label: "Viết thường", short: "Viết thường" },
  mask_source: { label: "Xóa dấu hiệu nguồn", short: "Che nguồn" },
  combined: { label: "Kết hợp", short: "Kết hợp" },
};

export const CONDITION_ORDER = [
  "original",
  "no_commas",
  "no_punctuation",
  "lowercase",
  "mask_source",
  "combined",
];

export const HISTORY_KIND_INFO = {
  predict: { label: "Dự đoán", className: "border-teal-200 bg-teal-50 text-teal-700" },
  compare: { label: "So sánh", className: "border-sky-200 bg-sky-50 text-sky-700" },
  explain: { label: "LIME", className: "border-violet-200 bg-violet-50 text-violet-700" },
};

export const SERIES_COLORS = {
  M2: "#0f766e",
  M3: "#2563eb",
  M4: "#7c3aed",
  M5: "#d97706",
  M6: "#e11d48",
};

export const EXTRA_SERIES_COLORS = [
  "#0891b2",
  "#4d7c0f",
  "#c2410c",
  "#7e22ce",
  "#0f172a",
];

export function getSeriesColor(name, index = 0) {
  return SERIES_COLORS[name] || EXTRA_SERIES_COLORS[index % EXTRA_SERIES_COLORS.length];
}

/**
 * Ưu tiên nhãn tiếng Việt do API trả về trong `robustness.conditions[case]`,
 * nếu thiếu thì dùng nhãn dự phòng. `short` dùng cho trục biểu đồ.
 */
export function getConditionInfo(key, labels) {
  const fallback = String(key || "Không xác định")
    .replaceAll("_", " ")
    .replace(/^\w/, (char) => char.toUpperCase());
  const base = CONDITION_INFO[key];
  const provided =
    labels && typeof labels === "object" ? labels[key] : null;
  const apiLabel =
    typeof provided === "string" && provided.trim() && provided.trim() !== key
      ? provided.trim()
      : null;
  const label = apiLabel || base?.label || fallback;
  const short =
    base?.short || (label.length > 12 ? `${label.slice(0, 10)}…` : label);
  return { label, short };
}

export function sortConditions(keys) {
  const unique = Array.from(new Set(keys));
  const known = CONDITION_ORDER.filter((key) => unique.includes(key));
  const extra = unique.filter((key) => !CONDITION_ORDER.includes(key)).sort();
  return [...known, ...extra];
}
