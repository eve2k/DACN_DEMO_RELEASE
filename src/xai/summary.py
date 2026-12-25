"""Diễn giải các trọng số LIME đối với nhãn dự đoán."""
import math
import re
import unicodedata

MIN_R2 = 0.5


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def supporting_words(features):
    candidates = []
    for item in features or ():
        weight = item.get("weight")
        word = item.get("word")
        if not finite(weight) or weight <= 0 or not isinstance(word, str):
            continue
        word = unicodedata.normalize("NFC", " ".join(word.split()))
        if re.fullmatch(r"[^\W_]+(?:[ -][^\W_]+)*", word):
            candidates.append((weight, word))

    words = {}
    for _, word in sorted(candidates, key=lambda pair: -pair[0]):
        words.setdefault(word.casefold(), word)
        if len(words) == 2:
            break
    return list(words.values())


def summarize(variant, prediction, features, r2):
    label = ("Tin giả", "Tin thật")[prediction]
    words = supporting_words(features) if finite(r2) and r2 >= MIN_R2 else []
    if not words:
        return (f"Mô hình {variant} nghiêng về nhãn {label}, nhưng LIME chưa xác định rõ "
                "từ nào ảnh hưởng nhiều nhất đến dự đoán này.")
    terms = " và ".join(f"“{word}”" for word in words)
    return f"Theo LIME, {terms} khiến mô hình {variant} nghiêng về nhãn {label} trong đoạn văn này."
