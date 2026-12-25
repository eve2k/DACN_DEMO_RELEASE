"""Evaluate selected baselines and independently trained neural variants."""
import argparse
import gc
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets.collator import DataCollator
from src.datasets.tokenizer import load_tokenizer
from src.eval.baselines import fit_baseline, inputs
from src.eval.error_analysis import analyze, overlap_audit
from src.eval.metrics import classification_metrics, plot_matrix
from src.models.hybrid_model import HybridModel
from src.models.phobert_encoder import verified_backbone
from src.trainers.checkpoint import checkpoint_path, save_atomic

VARIANTS = ("M0", "M1", "M2", "M3", "M4", "M5", "M6")


def load_model(path, variant, cfg):
    state = torch.load(path, map_location="cpu", weights_only=True)
    saved = state["config"]
    if cfg.get("intro_light"):
        expected = cfg
        if variant in ("M2", "M5"):
            expected = dict(cfg, model=dict(cfg["model"], variant=variant),
                            training=dict(cfg["training"], lambda_cl=0.0))
        if saved != expected:
            raise ValueError("Cấu hình hoặc dữ liệu không khớp checkpoint 10.3")
    if saved["processed_dir"] != cfg["processed_dir"]:
        raise ValueError("Checkpoint and evaluation dataset versions differ")
    spec = saved["model"].copy()
    if spec.get("variant", "M6") != variant:
        raise ValueError(f"Wrong checkpoint for {variant}: {path}")
    for key in ("max_length", "fast_dev_run"):
        if saved["training"][key] != cfg["training"][key]:
            raise ValueError(f"Checkpoint mismatch: {key}")
    if spec["backbone"] == "vinai/phobert-base-v2":
        spec["backbone"] = verified_backbone(ROOT / "outputs/backbones/phobert-base-v2")
    model = HybridModel(**spec, freeze_phobert=True)
    model.load_state_dict(state["model"], strict=True)
    return model.eval(), state["epoch"], saved


@torch.inference_mode()
def infer(model, batches, device, amp, variant):
    model.to(device)
    results = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    for batch in tqdm(batches, desc=variant, mininterval=5):
        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=amp):
            output = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
        results.append(output.logits.float().softmax(-1).cpu().numpy())
    return np.concatenate(results), perf_counter() - start


def evaluate(variant, cfg, args, frame, lengths, batches, output):
    t = cfg["training"]
    folder = ROOT / cfg["processed_dir"]
    meta = {"variant": variant, "split": args.split, "seed": cfg["seed"]}
    if variant in ("M0", "M1"):
        train = pd.read_csv(folder / "train.csv", keep_default_na=False,
                            usecols=["clean_text", "segmented_text", "label"])
        model = fit_baseline(variant, train, cfg["seed"])
        if variant == "M0":
            meta["threshold"] = float(model.tree_.threshold[0])
        data = inputs(variant, frame)
        start = perf_counter()
        probs = model.predict_proba(data)
        elapsed = perf_counter() - start
        meta.update(device="cpu", training="full_train", train_samples=len(train))
    else:
        path = args.checkpoint or checkpoint_path(ROOT, t, variant).with_name("best_model.pt")
        model, epoch, saved = load_model(path, variant, cfg)
        device = torch.device(args.device)
        cuda = device.type == "cuda"
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        probs, elapsed = infer(model, batches, device, cuda and t["fp16"], variant)
        meta.update(device=args.device, checkpoint=str(path), epoch=epoch,
                    training="two_batches" if t["fast_dev_run"] else "full_epochs",
                    freeze_phobert=saved["training"]["freeze_phobert"],
                    max_length=t["max_length"], truncated=int((lengths > t["max_length"]).sum()),
                    inference_batch_size=args.batch_size, fp16=cuda and t["fp16"])
        if cuda:
            meta.update(peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                        peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
            if torch.cuda.max_memory_reserved() >= t["max_vram_gb"] * 1e9:
                raise RuntimeError("VRAM budget exceeded")
    meta["inference_seconds"] = elapsed
    meta["ms_per_sample"] = elapsed * 1000 / len(frame)
    rows, errors, by_length = analyze(frame, probs, lengths)
    metrics = classification_metrics(rows.label, rows.predicted)
    dest = output / variant
    dest.mkdir(parents=True, exist_ok=True)
    for name, table in [("predictions", rows), ("errors", errors), ("by_length", by_length)]:
        table.to_csv(dest / f"{name}.csv", index=False, encoding="utf-8-sig")
    save_atomic(dest / "metrics.json", {**meta, **metrics})
    save_overlap_metrics(dest, rows, frame["same_last_20"])
    plot_matrix(metrics["confusion_matrix"], variant, args.split, dest / "confusion_matrix.png")
    print(f"{variant}: Macro F1={metrics['macro_f1']:.5f}, errors={len(errors)}", flush=True)
    return {**meta, **{k: v for k, v in metrics.items() if k not in ("per_class", "confusion_matrix")},
            "fake_as_real": metrics["confusion_matrix"][0][1],
            "real_as_fake": metrics["confusion_matrix"][1][0]}


def save_overlap_metrics(dest, rows, repeated):
    results = {}
    for key, mask in [("shared_suffix", repeated), ("other", ~repeated)]:
        subset = rows.loc[mask]
        if len(subset):
            results[key] = classification_metrics(subset.label, subset.predicted)
    save_atomic(dest / "suffix_analysis.json", results)


def audit(folder, frame, output):
    reference = pd.read_csv(folder / "train.csv", keep_default_na=False,
                            usecols=["group_id", "clean_text", "segmented_text"])
    stats, frame["same_last_20"] = overlap_audit(reference, frame)
    save_atomic(output / "overlap.json", stats)
    if stats["clean_text"] or stats["group_id"]:
        raise ValueError("Training overlap detected")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=VARIANTS, default=["M6"])
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--fast-dev-run", action=argparse.BooleanOptionalAction)
    args = parser.parse_args()
    if args.checkpoint and (len(args.models) != 1 or args.models[0] in ("M0", "M1")):
        parser.error("Use --checkpoint with exactly one neural model")
    if args.batch_size < 1:
        parser.error("Positive batch size required")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    t = cfg["training"]
    if args.fast_dev_run is not None:
        t["fast_dev_run"] = args.fast_dev_run
    if cfg.get("intro_light"):
        from src.datasets.intro_light import MODELS, verify_protocol
        allowed = set(MODELS)
        if cfg.get("filter_version") == "expanded_104":
            allowed.add("M5")
        if args.split != "val" or not set(args.models) <= allowed:
            parser.error("Chỉ đánh giá mô hình được hỗ trợ trên tập xác thực")
        cfg["data_manifest_sha256"] = verify_protocol(ROOT, cfg)
    folder = ROOT / cfg["processed_dir"]
    frame = pd.read_csv(folder / f"{args.split}.csv", keep_default_na=False)
    tokenizer = load_tokenizer(folder / "tokenizer")
    lengths = np.array([len(tokenizer.encode(text, truncation=False, verbose=False))
                        for text in frame.segmented_text])
    batches = []
    if any(v not in ("M0", "M1") for v in args.models):
        collate = DataCollator(tokenizer, t["max_length"])
        samples = frame[["segmented_text", "label"]].to_dict("records")
        batches = [collate(samples[i:i+args.batch_size]) for i in range(0, len(samples), args.batch_size)]
    mode = "fast_dev" if t["fast_dev_run"] else "full"
    output = ROOT / cfg.get("evaluation_dir", "outputs/evaluation") / mode / args.split
    audit(folder, frame, output)
    summary = []
    for variant in args.models:
        summary.append(evaluate(variant, cfg, args, frame, lengths, batches, output))
        gc.collect()
    filename = "comparison" if tuple(args.models) == VARIANTS else "_".join(args.models)
    pd.DataFrame(summary).to_csv(output / f"{filename}.csv", index=False)


if __name__ == "__main__":
    main()
