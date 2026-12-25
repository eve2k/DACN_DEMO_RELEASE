"""Tạo bản lọc nhẹ 10.3 và đối chứng validation từ Robust V2 và 10.2."""
import json
import shutil
import sys
from importlib.metadata import version
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets.intro_filter import filter_intro
from src.datasets.intro_light import (FILES, MODELS, aligned, csv, leakage, mapping,
                                      predictions, read, sha256, verify_files)
from src.datasets.segmentation import segment_all
from src.eval.intro_audit import validate

DATA = ROOT / "data/processed/robust_v2"
DEST = DATA.with_name("robust_v2_light_103")
PREVIOUS = ROOT / "outputs/intro_filter"
OFFICIAL = ROOT / "DACN_Official_Results"


def reference(val, trace, run, sources):
    result = trace[["row_index", "group_id", "label", "text_key", "changed"]].copy()
    for model in MODELS:
        folder = OFFICIAL / "evaluation/robust_v2/full/val" / model
        scores = read(folder / "metrics.json")
        table = csv(folder / "predictions.csv")
        prior = PREVIOUS / f"{model}_probabilities.csv"
        local = csv(prior)
        aligned(val, local)
        if (run[model]["epoch"] != scores["epoch"] or not local.light_changed.equals(trace.changed)
                or not table.predicted.eq(local.original.gt(.5).astype(int)).all()
                or not local.light.between(0, 1).all()
                or not local.original[~trace.changed].equals(local.light[~trace.changed])):
            raise ValueError(f"Sai đối chiếu 10.2 {model}")
        result[f"{model}_official"] = predictions(val, table, scores, model)
        result[f"{model}_inference"] = local.light
        sources.extend([folder / "metrics.json", folder / "predictions.csv", prior])
    return result


def main():
    official = OFFICIAL / "checkpoints/robust_v2/study/manifest.json"
    sources = [official, PREVIOUS / "run.json", ROOT / "src/datasets/intro_filter.py"]
    base = read(official)
    run = read(PREVIOUS / "run.json")
    if (base["config"]["seed"] != 42 or run["seed"] != 42 or run["max_length"] != 192
            or not run["fp16"] or run["underthesea"] != version("underthesea")):
        raise ValueError("Sai cấu hình đối chứng")
    for name in FILES[:4]:
        if sha256(DATA / name) != base["sha256"][name]:
            raise ValueError(f"Sai SHA-256 Robust V2 {name}")
    frames, maps, stats = {}, {}, []
    for split in ("train", "val"):
        original = csv(DATA / f"{split}.csv")
        path = PREVIOUS / "light" / f"{split}.csv"
        log = path.with_name(f"{split}_changes.csv")
        sources.extend([path, log])
        frame = frames[split] = csv(path)
        changed = validate(original, frame, csv(log), "light")
        if not original.clean_text.map(lambda s: filter_intro(s, "light").text).equals(frame.clean_text):
            raise ValueError("Thiếu phép lọc nhẹ")
        edits = frame[changed]
        texts = edits.clean_text.unique().tolist()
        segments = segment_all(texts, ROOT / "outputs/intro_light_103/.segments", 2, 128)
        if not edits.clean_text.map(dict(zip(texts, segments, strict=True))).equals(edits.segmented_text):
            raise ValueError("Sai tách từ 10.2")
        trace = maps[split] = mapping(frame, split, changed)
        for label, rows in trace.groupby("label"):
            first = rows[rows.representative]
            stats.append(dict(split=split, label=label, original=len(rows), changed=int(rows.changed.sum()),
                              unique=len(first), duplicates=len(rows)-len(first),
                              repeated_keys=int(first.multiplicity.gt(1).sum()),
                              maximum=int(first.multiplicity.max()), groups=rows.group_id.nunique(),
                              output=len(first) if split == "train" else len(rows),
                              clean_conflicts=0, segmented_conflicts=0))
    audit = {"after": {"train_val": leakage(**frames)}, "statistics": stats}
    print(json.dumps(audit, indent=2), flush=True)
    if (len(frames["val"]) != 8759 or len(frames["train"]) != 70067
            or [r["duplicates"] for r in stats] != [0, 1540, 0, 130]):
        raise ValueError("Dữ liệu không khớp kiểm kê 10.2")
    ref = reference(frames["val"], maps["val"], run, sources)
    (DEST / "tokenizer").mkdir(parents=True, exist_ok=True)
    for split, trace in maps.items():
        trace.to_csv(DEST / f"{split}_map.csv", index=False)
        output = frames[split].loc[trace.representative] if split == "train" else frames[split]
        output.to_csv(DEST / f"{split}.csv", index=False, encoding="utf-8-sig")
    for name in FILES[2:4]:
        shutil.copyfile(DATA / name, DEST / name)
    ref.to_csv(DEST / "reference.csv", index=False)
    pd.DataFrame(stats).to_csv(DEST / "statistics.csv", index=False)
    (DEST / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
    manifest = dict(seed=42, key="SHA256(NFC(clean_text).casefold())", train="first",
                    val="all", unique="first", official=base, inference=run,
                    sources={p.relative_to(ROOT).as_posix(): sha256(p) for p in sources},
                    sha256={name: sha256(DEST / name) for name in FILES})
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    verify_files(DEST)


if __name__ == "__main__":
    main()
