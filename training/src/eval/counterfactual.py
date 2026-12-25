"""Paired validation interventions. All edits take place before segmentation."""
import re
import unicodedata

from src.datasets.preprocessing import normalize

CASES = ("original", "no_commas", "no_punctuation", "lowercase", "mask_source", "combined")

# Explicit outlet names and source credits only. Do not erase occupations, hospitals
# or unqualified words such as "thanh niên" which also have ordinary meanings.
SOURCE = re.compile(
    r"(?<!\w)(?:SKĐS|TTO|TTXVN|VOV(?:\.VN)?|VTV(?:\.vn)?|"
    r"(?i:vnexpress(?:\.net)?|vietnamnet(?:\.vn)?|vietnamplus|suckhoedoisong\.vn|"
    r"(?:báo|theo)\s+(?:tuổi trẻ|thanh niên|dân trí|sức khỏe (?:và|&) đời sống))|"
    r"(?:Báo )?Sức khỏe (?:và|&) Đời sống|Tuổi Trẻ Online|Dân trí|Zing News)(?!\w)"
)


def transform(text, case):
    if case not in CASES:
        raise ValueError(case)
    if case in ("mask_source", "combined"):
        text = SOURCE.sub(" ", text)
    if case in ("lowercase", "combined"):
        text = text.lower()
    if case == "no_commas":
        text = text.replace(",", " ").replace("，", " ")
    if case in ("no_punctuation", "combined"):
        text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    return normalize(text)


def prepare(frame, cache, workers):
    from src.datasets.segmentation import segment_all
    original = frame.clean_text.tolist()
    known = dict(zip(original, frame.segmented_text))
    known[""] = ""
    edits = {case: [transform(s, case) for s in original] for case in CASES}
    missing = list(dict.fromkeys(s for texts in edits.values() for s in texts if s not in known))
    print(f"Underthesea: {len(missing)} new texts", flush=True)
    if missing:
        known.update(zip(missing, segment_all(missing, cache, workers, 128), strict=True))
    return {case: [known[s] for s in texts] for case, texts in edits.items()}
