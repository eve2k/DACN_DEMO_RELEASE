"""Explain selected validation or test rows from a neural checkpoint."""
import argparse
from html import escape
from pathlib import Path
import sys

import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate import load_model
from src.datasets.tokenizer import load_tokenizer
from src.trainers.checkpoint import checkpoint_path, save_atomic
from src.xai.lime_explainer import VietnameseLIME, NAMES, prepare
from src.xai.report import render


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--variant", choices=["M2","M3","M4","M5","M6"], default="M6")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--indices", type=int, nargs="+")
    parser.add_argument("--num-samples", type=int, default=2000)
    parser.add_argument("--num-features", type=int, default=10)
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fast-dev-run", action=argparse.BooleanOptionalAction)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    train = cfg["training"]
    if args.fast_dev_run is not None:
        train["fast_dev_run"] = args.fast_dev_run
    mode = "fast_dev" if train["fast_dev_run"] else "full"
    data = ROOT / cfg["processed_dir"]
    variant = args.variant
    original = ROOT / cfg["official_dir"] if "official_dir" in cfg else None
    if original:
        train["checkpoint"] = str(original / "checkpoints" / data.name / "last_checkpoint.pt")
    path = args.checkpoint or checkpoint_path(ROOT, train, variant).with_name("best_model.pt")
    frame = pd.read_csv(data / f"{args.split}.csv", keep_default_na=False)
    output = ROOT / "outputs/lime" / data.name / mode / args.split / variant
    indices = args.indices
    if indices is None:
        folder = ROOT / cfg.get("evaluation_dir", "outputs/evaluation") / mode / args.split / variant
        if original:
            folder = original / "evaluation" / data.name / mode / args.split / variant
        if not (folder / "predictions.csv").exists():
            parser.error("Run evaluate.py first or specify --indices")
        previous = pd.read_csv(folder / "predictions.csv", keep_default_na=False)
        if not previous.text.equals(frame.text) or not previous.label.equals(frame.label):
            parser.error("Predictions do not match this dataset")
        indices = previous.drop_duplicates("outcome").row_index.tolist()
    if any(i < 0 or i >= len(frame) for i in indices):
        parser.error("Row outside selected split")
    if cfg.get("intro_light"):
        from src.datasets.intro_light import verify_protocol
        cfg["data_manifest_sha256"] = verify_protocol(ROOT, cfg)
    model, epoch, saved = load_model(path, variant, cfg)
    tokenizer = load_tokenizer(data / "tokenizer")
    wrapper = VietnameseLIME(model, tokenizer, args.device, cfg["lime_batch_size"],
                             train["max_length"], train["fp16"], cfg["seed"],
                             cfg.get("filter_version", "original"))
    summary, links = [], []
    for i in indices:
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        row = frame.iloc[i]
        if prepare(row.clean_text) != row.segmented_text:
            raise ValueError(f"Segmentation mismatch at row {i}")
        count = len(tokenizer.encode(row.segmented_text, truncation=False, verbose=False))
        result = wrapper.explain(row.text, args.num_samples, args.num_features)
        pred = result["prediction"]
        if args.indices is None and pred != previous.iloc[i].predicted:
            raise ValueError("Prediction changed. Re-evaluate or specify --indices.")
        peak = torch.cuda.max_memory_reserved()/2**20 if args.device == "cuda" else 0
        if peak * 2**20 >= train["max_vram_gb"] * 1e9:
            raise RuntimeError("VRAM budget exceeded")
        result.update(variant=variant, row_index=i, split=args.split, label=int(row.label), group_id=row.group_id,
                      dataset=cfg["processed_dir"], checkpoint=str(path), epoch=epoch,
                      fast_dev_run=train["fast_dev_run"], frozen=saved["training"]["freeze_phobert"],
                      tokens=count, max_length=train["max_length"], device=args.device,
                      peak_reserved_mib=peak)
        stem = output / f"row_{i}"
        save_atomic(stem.with_suffix(".json"), result)
        render(result, stem)
        item = {"row": i, "actual": NAMES[int(row.label)], "predicted": NAMES[pred],
                "probability": result["probabilities"][pred], "r2": result["r2"],
                "samples": args.num_samples, "peak_reserved_mib": peak}
        summary.append(item)
        print(item, flush=True)
        title = escape(f'#{i} · {item["actual"]} → {item["predicted"]} · R² {item["r2"]:.3f}')
        links.append(f'<li><a href="{stem.name}.html">{title}</a> · <a href="{stem.name}.png">PNG</a></li>')
    pd.DataFrame(summary).to_csv(output / "summary.csv", index=False)
    page = (f'<!doctype html><html lang="vi"><meta charset="utf-8"><title>LIME · {variant}</title>'
            '<style>body{font:18px/2 system-ui;max-width:800px;margin:4em auto;color:#152f49}'
            'a{color:#007868}</style><h1>LIME · ' + variant + '</h1>'
            f'<p>{escape(data.name)} · {mode} · {args.split} · Nhãn gốc → Dự đoán</p><ul>'
            + "".join(links) + "</ul></html>")
    (output / "index.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    main()
