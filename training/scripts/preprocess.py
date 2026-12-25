import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets.preprocessing import load_clean
from src.datasets.segmentation import segment_all
from src.datasets.splitting import check_overlap, split_frame
from src.datasets.tokenizer import BLOBS, PUBLIC_REPO, REVISION, load_tokenizer


def length_stats(lengths):
    stats = {f"p{q}": int(np.percentile(lengths, q, method="higher")) for q in (50, 95, 99)}
    stats["max"] = int(lengths.max())
    stats["over_limit"] = {str(n): int((lengths > n).sum()) for n in (128, 160, 192, 256)}
    return stats


def measure(texts, tokenizer):
    lengths = []
    for i in tqdm(range(0, len(texts), 512), desc="PhoBERT", unit="batch"):
        ids = tokenizer(texts[i:i+512], add_special_tokens=True, padding=False,
                        truncation=False, verbose=False, return_attention_mask=False)["input_ids"]
        lengths.extend(map(len, ids))
    return np.asarray(lengths)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    out = ROOT / cfg["processed_dir"]
    out.mkdir(parents=True, exist_ok=True)
    frame, rejected = load_clean({k: ROOT / v for k, v in cfg["raw_data"].items()})
    removed = sum(sum(v.values()) for v in rejected.values())
    print(f"Kept {len(frame)}, removed {removed}. Splitting by prefix...", flush=True)
    splits = split_frame(frame, cfg["seed"])
    overlap = check_overlap(splits)
    for name, part in splits.items():
        expected = 0.8 if name == "train" else 0.1
        if (abs(len(part)/len(frame) - expected) > 0.01 or
                abs(part.label.mean() - frame.label.mean()) > 0.01):
            raise ValueError(f"Unbalanced split: {name}")
    frame["segmented_text"] = segment_all(frame.clean_text.tolist(), out / ".segments",
                                          cfg["workers"], cfg["segmentation_batch_size"])
    tokenizer = load_tokenizer(out / "tokenizer")
    lengths = measure(frame.segmented_text.tolist(), tokenizer)
    report = {
        "seed": cfg["seed"], "raw": len(frame)+removed, "removed": removed,
        "reasons": rejected, "kept": len(frame), "overlap": overlap,
        "versions": {k: version(k) for k in ("underthesea", "transformers", "scikit-learn")},
        "tokenizer": {"target": cfg["model"]["backbone"], "source": PUBLIC_REPO,
                      "revision": REVISION, "blobs": BLOBS, "special_tokens": True,
                      "truncation": False, "percentile_method": "higher"},
        "token_lengths": length_stats(lengths), "splits": {}
    }
    columns = ["text", "clean_text", "segmented_text", "label", "group_id"]
    for name, part in splits.items():
        part["segmented_text"] = frame.loc[part.index, "segmented_text"]
        report["splits"][name] = {
            "rows": len(part), "groups": int(part.group_id.nunique()),
            "labels": {str(y): int((part.label == y).sum()) for y in (0, 1)},
            "real_fraction": float(part.label.mean()),
            "token_lengths": length_stats(lengths[part.index])
        }
        part[columns].to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
    result = json.dumps(report, ensure_ascii=False, indent=2)
    (out / "data_report.json").write_text(result, encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
