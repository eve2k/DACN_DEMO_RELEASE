"""Run official M2 and M6 on Robust V2 validation. No test reader."""
import argparse
import gc
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def main():
    import pandas as pd
    import yaml
    from src.eval.counterfactual import prepare

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT/"configs/official_local.yaml")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    data = ROOT / cfg["processed_dir"]
    official = ROOT / cfg["official_dir"]
    checkpoints = official / "checkpoints/robust_v2"
    manifest = read(checkpoints / "study/manifest.json")
    if cfg["processed_dir"] != "data/processed/robust_v2" or cfg["training"]["fast_dev_run"]:
        raise ValueError("Expected full Robust V2 configuration")
    for filename, digest in manifest["sha256"].items():
        with (data / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Manifest mismatch: {filename}")
    frame = pd.read_csv(data / "val.csv", keep_default_na=False)
    dest = ROOT / "outputs/counterfactual"
    dest.mkdir(exist_ok=True, parents=True)
    if not args.report_only:
        texts = prepare(frame, ROOT/"data/processed/.cf_segments", args.workers)
        run(cfg, args, data, official, checkpoints, frame, texts, dest)
    from src.eval.counter_report import report
    report(ROOT, frame, dest, args.device)


def run(cfg, args, data, official, checkpoints, frame, texts, dest):
    import numpy as np
    import pandas as pd
    import torch
    from scripts.evaluate import infer, load_model
    from src.datasets.tokenizer import load_tokenizer
    from src.datasets.collator import DataCollator

    device = torch.device(args.device)
    cuda = device.type == "cuda"
    size = args.batch_size
    if size < 1:
        raise ValueError("Positive inference batch size required")
    collate = DataCollator(load_tokenizer(data/"tokenizer"), cfg["training"]["max_length"])
    # Evaluate each unique segmented input once per checkpoint. Unchanged inputs
    # reuse their exact probability, so rounding noise cannot cause spurious flips.
    unique = sorted(dict.fromkeys(t for items in texts.values() for t in items), key=len)
    index = {text: i for i, text in enumerate(unique)}
    print("Tokenizing", len(unique), "unique inputs", flush=True)
    batches = [collate([{"segmented_text": s, "label": 0} for s in unique[i:i+size]])
               for i in range(0, len(unique), size)]
    metadata = {"rows": len(frame), "unique": len(unique), "batch_size": size,
                "device": torch.cuda.get_device_name() if cuda else "cpu",
                "fp16": cuda and cfg["training"]["fp16"], "max_length": collate.max_length}
    for variant in ("M2", "M6"):
        folder = checkpoints / "M2" if variant == "M2" else checkpoints
        path = folder / "best_model.pt"
        if path.stat().st_size != read(folder/"completed.json")["best"]:
            raise ValueError(f"Checkpoint size mismatch: {path}")
        reference = official/"evaluation/robust_v2/full/val"/variant
        prev = pd.read_csv(reference/"predictions.csv", keep_default_na=False)
        columns = ["label", "text", "group_id"]
        if not prev[columns].equals(frame[columns]):
            raise ValueError("Misaligned Colab rows")
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        model, epoch, _ = load_model(path, variant, cfg)
        if epoch != read(reference/"metrics.json")["epoch"]:
            raise ValueError("Wrong epoch")
        probs, seconds = infer(model, batches, device, metadata["fp16"], variant)
        if not np.isfinite(probs).all() or not np.allclose(probs.sum(1), 1, atol=1e-6):
            raise ValueError("Invalid probabilities")
        rows = frame[["label", "group_id"]].copy()
        for case, items in texts.items():
            rows[case] = probs[[index[s] for s in items], 1]
            rows[case+"_changed"] = np.array(items) != np.array(texts["original"])
        peak = torch.cuda.max_memory_reserved() if cuda else 0
        metadata[variant] = {"epoch": epoch, "seconds": seconds, "peak_mib": peak/2**20,
                             "label_mismatch": int(((rows.original > .5) != prev.predicted).sum()),
                             "max_probability_diff": float((rows.original-prev.p_real).abs().max())}
        print(variant, metadata[variant], flush=True)
        if peak > cfg["training"]["max_vram_gb"] * 1e9:
            raise RuntimeError("VRAM limit exceeded")
        rows.to_csv(dest/f"{variant}_probabilities.csv", index_label="row_index")
        del model
        gc.collect()
    (dest/"run.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
