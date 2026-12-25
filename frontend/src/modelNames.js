export const MODEL_NAMES = { M5: "PhoBERT + CNN đa tỉ lệ + Attention" };

export function displayModelNames(text) {
  return text?.replace(/\bM5\b/g, MODEL_NAMES.M5);
}
