"""Kiểm tra dữ liệu 10.2 sau khi ghi CSV, giữ nguyên cách chia Robust V2."""
from collections import Counter, defaultdict
from math import ceil

import pandas as pd

from src.datasets.intro_filter import LEVELS, filter_intro
from src.datasets.leakage import THRESHOLD, keys, shingles


def cross_matches(train, val):
    """Đếm dòng val có đối tác train. Tìm chính xác cả Jaccard ≥ 0,8."""
    index = defaultdict(list)
    grams = []
    for i, (s, seg) in enumerate(zip(val.clean_text, val.segmented_text)):
        for key in keys(s, seg):
            index[key].append(i)
        grams.append(shingles(s))
    freq = Counter(g for row in grams for g in row)
    candidates = defaultdict(list)
    for i, row in enumerate(grams):
        # Nếu J ≥ t thì phải chung ít nhất ceil(t * |val|) phần tử.
        # Do đó không thể bỏ sót toàn bộ k phần tử hiếm nhất dưới đây.
        k = len(row) - ceil(THRESHOLD * len(row)) + 1
        for g in sorted(row, key=freq.get)[:k]:
            candidates[g].append(i)
    hits = {key: set() for key in ("clean", "segmented", "prefix", "suffix", "sentence", "near")}
    for s, seg in zip(train.clean_text, train.segmented_text):
        for key in keys(s, seg):
            hits[key[0]].update(index.get(key, ()))
        row = shingles(s)
        possible = {i for g in row for i in candidates.get(g, ())}
        for i in possible - hits["near"]:
            other = grams[i]
            common = len(row & other)
            if common / (len(row) + len(other) - common) >= THRESHOLD:
                hits["near"].add(i)
    return hits


def validate(base, filtered, log, level):
    stable = base.columns.difference(["clean_text", "segmented_text"])
    if not base.columns.equals(filtered.columns) or not base[stable].equals(filtered[stable]):
        raise ValueError("Thay đổi cột, thứ tự, định danh, nhãn hoặc nhóm")
    changed = base.clean_text.ne(filtered.clean_text)
    if (log.row_index.tolist() != base.index[changed].tolist()
            or not filtered.segmented_text.str.strip().all()
            or not base.segmented_text[~changed].equals(filtered.segmented_text[~changed])):
        raise ValueError("Sai nhật ký thay đổi hoặc tách từ")
    for row in log.itertuples():
        i = row.row_index
        edit = filter_intro(base.at[i, "clean_text"], level)
        if (row.before != base.at[i, "clean_text"] or row.after != filtered.at[i, "clean_text"]
                or row.group_id != base.at[i, "group_id"] or row.label != base.at[i, "label"]
                or (row.after, row.rule, row.removed, row.inserted) !=
                (edit.text, edit.rule, edit.removed, edit.inserted)):
            raise ValueError(f"Sai vết thay đổi ở dòng {i}")
    return changed


def audit(data, dest):
    def load(path):
        return pd.read_csv(path, keep_default_na=False)

    base = {s: load(data/f"{s}.csv") for s in ("train", "val")}
    coverage, duplicates, matches = [], [], []
    for level in ("original", *LEVELS):
        frames = {}
        stats = {"level": level}
        for split, original in base.items():
            folder = dest/level
            frame = original if level == "original" else load(folder/f"{split}.csv")
            frames[split] = frame
            if level != "original":
                mask = validate(original, frame, load(folder/f"{split}_changes.csv"), level)
                for label in (0, 1):
                    selected = frame.label.eq(label)
                    subset = frame.loc[mask & selected]
                    coverage.append(dict(level=level, split=split, label=label, total=int(selected.sum()),
                                         changed=len(subset), groups=subset.group_id.nunique(),
                                         pct=100*len(subset)/selected.sum()))
            for col in ("clean_text", "segmented_text"):
                values = frame[col].str.casefold()
                stats[f"{split}_{col}_repeated"] = int(values.duplicated().sum())
                stats[f"{split}_{col}_conflicts"] = int((frame.label.groupby(values).nunique() > 1).sum())
        hits = cross_matches(**frames)
        for kind, ids in hits.items():
            stats[f"val_in_train_{kind}"] = len(ids)
            matches.extend((level, kind, i) for i in sorted(ids))
        duplicates.append(stats)
        print(stats, flush=True)
    pd.DataFrame(matches, columns=["level", "kind", "val_index"]).to_csv(dest/"overlap.csv", index=False)
    pd.DataFrame(coverage).to_csv(dest/"coverage.csv", index=False)
    pd.DataFrame(duplicates).to_csv(dest/"duplicates.csv", index=False)
