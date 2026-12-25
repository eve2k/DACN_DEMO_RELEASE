"""Giai đoạn 10.2 · tạo dữ liệu và đo độ nhạy của M2/M6 trên validation."""
import argparse
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.counterfactual import read, run
from src.datasets.intro_filter import LEVELS, filter_intro
from src.datasets.segmentation import segment_all

OUT = ROOT / "outputs/intro_filter"
SPLITS = ("train", "val")


def verify(data, checkpoints):
    manifest = read(checkpoints / "study/manifest.json")["sha256"]
    for name in ("train.csv", "val.csv", "tokenizer/bpe.codes", "tokenizer/vocab.txt"):
        with (data / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != manifest[name]:
                raise ValueError(f"Sai SHA-256 của {name}")


def prepare(frame, split, dest, workers):
    import pandas as pd

    # Mỗi mức xét trên cùng bản gốc. Tách lại mỗi chuỗi đã sửa duy nhất một lần.
    edits = {level: {i: e for i, s in enumerate(frame.clean_text)
                     if (e := filter_intro(s, level)).rule} for level in LEVELS}
    for lower, upper in zip(LEVELS, LEVELS[1:]):
        if any(edits[upper].get(i) != e for i, e in edits[lower].items()):
            raise ValueError("Các mức không tích lũy")
    missing = list(dict.fromkeys(e.text for e in edits["extended"].values()))
    print(split, "Underthesea", len(missing), flush=True)
    segments = dict(zip(missing, segment_all(missing, dest/".segments", workers, 128), strict=True))
    texts = {"original": frame.segmented_text.tolist()}
    for level, changes in edits.items():
        folder = dest / level
        folder.mkdir(exist_ok=True, parents=True)
        result = frame.copy()
        trace = []
        for i, e in changes.items():
            result.at[i, "clean_text"] = e.text
            result.at[i, "segmented_text"] = segments[e.text]
            trace.append([i, frame.at[i, "group_id"], frame.at[i, "label"], e.rule,
                          e.removed, e.inserted, frame.at[i, "clean_text"], e.text])
        log = pd.DataFrame(trace, columns=["row_index", "group_id", "label", "rule",
                                           "removed", "inserted", "before", "after"])
        log.to_csv(folder/f"{split}_changes.csv", index=False, encoding="utf-8-sig")
        result.to_csv(folder/f"{split}.csv", index=False, encoding="utf-8-sig")
        texts[level] = result.segmented_text.tolist()
        print(split, level, log.label.value_counts().to_dict(), flush=True)
    return texts


def main():
    import pandas as pd
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/official_local.yaml")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--action", choices=["all", "run", "audit", "report"], default="all")
    args = parser.parse_args()
    args.device = "cuda"
    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    training = cfg["training"]
    if (cfg["processed_dir"] != "data/processed/robust_v2" or training["fast_dev_run"]
            or training["max_length"] != 192 or not training["fp16"] or training["max_vram_gb"] > 3.5):
        raise ValueError("Cần cấu hình Robust V2 chính thức, FP16, 192 token và tối đa 3,5 GB")
    data = ROOT / cfg["processed_dir"]
    official = ROOT / cfg["official_dir"]
    checkpoints = official / "checkpoints/robust_v2"
    verify(data, checkpoints)
    if args.action in ("all", "run"):
        OUT.mkdir(exist_ok=True, parents=True)
        for split in SPLITS:
            frame = pd.read_csv(data/f"{split}.csv", keep_default_na=False)
            texts = prepare(frame, split, OUT, args.workers)
            if split == "val":
                if len(frame) != 8759:
                    raise ValueError("Sai số mẫu validation")
                run(cfg, args, data, official, checkpoints, frame, texts, OUT)
        meta = read(OUT/"run.json")
        meta.update(underthesea=version("underthesea"), torch=version("torch"),
                    config=str(args.config), seed=cfg["seed"])
        (OUT/"run.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
        verify(data, checkpoints)
    if args.action in ("all", "audit"):
        from src.eval.intro_audit import audit
        audit(data, OUT)
    if args.action in ("all", "report"):
        from src.eval.intro_report import report
        report(data, official, OUT)


if __name__ == "__main__":
    main()
