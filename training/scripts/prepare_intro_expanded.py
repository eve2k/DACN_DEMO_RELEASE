"""Tạo và kiểm toán train/val 10.4, bảo toàn mọi dòng validation."""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets.intro_expanded import EXPANDED, prepare_text
from src.datasets.intro_light import FILES, csv, keys, mapping, predictions, read, sha256
from src.datasets.segmentation import segment_all
from src.eval.intro_audit import cross_matches

DATA = ROOT / "data/processed/robust_v2"
DEST = DATA.with_name("robust_v2_expanded_104")
OFFICIAL = ROOT / "DACN_Official_Results"


def prepare(split):
    frame = csv(DATA / f"{split}.csv")
    edits = [prepare_text(text, EXPANDED) for text in frame.clean_text]
    after = pd.Series([edit.text for edit in edits], index=frame.index)
    changed = after.ne(frame.clean_text)
    log = frame.loc[changed, ["group_id", "label"]].assign(
        before=frame.clean_text[changed], after=after[changed],
        rule=[edits[i].rule for i in frame.index[changed]],
        removed=[edits[i].removed for i in frame.index[changed]])
    log.to_csv(DEST / f"{split}_changes.csv", index_label="row_index")
    texts = after[changed].unique().tolist()
    segments = segment_all(texts, ROOT / "outputs/intro_expanded_104/.segments", 2, 128)
    frame.loc[changed, "segmented_text"] = after[changed].map(dict(zip(texts, segments, strict=True)))
    frame["clean_text"] = after
    return frame, mapping(frame, split, changed)


def overlaps(train, val):
    hits = cross_matches(train, val)
    hits["group_id"] = set(val.index[val.group_id.isin(train.group_id)])
    return hits


def main():
    (DEST / "tokenizer").mkdir(parents=True, exist_ok=True)
    train, tm = prepare("train")
    val, vm = prepare("val")
    for field in ("clean_text", "segmented_text"):
        joined = pd.concat([train, val], ignore_index=True)
        if joined.label.groupby(keys(joined[field])).nunique().gt(1).any():
            raise ValueError(f"Xung đột nhãn {field}")
    val_hits = overlaps(train, val)
    train_hits = overlaps(val, train) if any(val_hits.values()) else {}
    blocked = set().union(*train_hits.values())
    tm["excluded_overlap"] = tm.index.isin(blocked)
    keep = tm.representative & ~tm.excluded_overlap
    output_rows = pd.Series(range(int(keep.sum())), index=tm.index[keep])
    tm["output_row"] = tm.first_row.map(output_rows).fillna(-1).astype(int)
    tm.loc[tm.excluded_overlap, "output_row"] = -1
    kept = train.loc[keep].reset_index(drop=True)
    final = overlaps(kept, val) if blocked else val_hits
    if any(final.values()):
        raise ValueError("Còn trùng train/val sau loại dòng train")
    audit = {
        "before_exclusion": {k: len(v) for k, v in val_hits.items()},
        "after": {"train_val": {k: len(v) for k, v in final.items()}},
        "excluded_train": len(blocked),
        "label_conflicts": 0,
    }
    pd.DataFrame([(k, i) for k, ids in train_hits.items() for i in sorted(ids)],
                 columns=["kind", "row_index"]).to_csv(DEST / "train_overlap.csv", index=False)
    stats = []
    for split, full, trace, out in (("train", train, tm, kept), ("val", val, vm, val)):
        out.to_csv(DEST / f"{split}.csv", index=False)
        trace.to_csv(DEST / f"{split}_map.csv", index=False)
        for label, rows in trace.groupby("label"):
            stats.append(dict(split=split, label=int(label), original=len(rows),
                              changed=int(rows.changed.sum()), unique=int(rows.representative.sum()),
                              output=int(out.label.eq(label).sum())))
    refs = vm[["row_index", "group_id", "label", "text_key", "changed"]].copy()
    epochs = {}
    for model in ("M2", "M6"):
        epochs[model] = {}
        for arm, directory in (("official", "robust_v2"), ("light", "robust_v2_light_103")):
            folder = OFFICIAL / f"evaluation/{directory}/full/val" / model
            if arm == "light" and not folder.exists():
                continue
            metrics = read(folder / "metrics.json")
            refs[f"{model}_{arm}"] = predictions(val, csv(folder / "predictions.csv"), metrics, model)
            epochs[model][arm] = metrics["epoch"]
    refs.to_csv(DEST / "reference.csv", index=False)
    pd.DataFrame(stats).to_csv(DEST / "statistics.csv", index=False)
    (DEST / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf8")
    for name in FILES[2:4]:
        shutil.copyfile(DATA / name, DEST / name)
    official = read(OFFICIAL / "checkpoints/robust_v2/study/manifest.json")
    manifest = dict(filter_version=EXPANDED, seed=42, key="SHA256(NFC(clean_text).casefold())",
                    official=official, reference_epochs=epochs,
                    source_sha256={name: sha256(DATA / name) for name in FILES[:4]},
                    sha256={name: sha256(DEST / name) for name in FILES})
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    print(json.dumps(dict(audit=audit, statistics=stats), indent=2), flush=True)


if __name__ == "__main__":
    main()
