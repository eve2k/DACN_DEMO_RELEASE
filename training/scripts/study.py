"""Sequential M2–M6 training. Each child releases the GPU before the next one."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval.study import MODELS, ablation_table, summarize
from src.trainers.checkpoint import checkpoint_path, checkpoint_root, save_atomic


def completed(path, target):
    """Only skip variants with a completion receipt matching both saved files."""
    receipt = path.parent / "completed.json"
    best = path.with_name("best_model.pt")
    history = path.with_name("history.json")
    if not all(p.is_file() for p in (receipt, path, best, history)):
        return False
    sizes = json.loads(receipt.read_text(encoding="utf8"))
    return (sizes == {"last": path.stat().st_size, "best": best.stat().st_size}
            and len(json.loads(history.read_text(encoding="utf8"))) == target)


def check_inputs(root, cfg):
    data = root / cfg["processed_dir"]
    audit = json.loads((data / "audit.json").read_text(encoding="utf8"))
    if any(any(pair.values()) for pair in audit["after"].values()):
        raise ValueError("Unresolved cross-split matches")
    signature = {}
    for name in ["train.csv", "val.csv", "tokenizer/bpe.codes", "tokenizer/vocab.txt"]:
        with (data / name).open("rb") as stream:
            signature[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    settings = cfg["training"]
    directory = checkpoint_root(root, settings)
    if cfg.get("intro_light"):
        from src.datasets.intro_light import verify_protocol
        signature["manifest.json"] = verify_protocol(root, cfg)
    file = directory / "study/manifest.json"
    manifest = {"sha256": signature, "config": cfg}
    if file.exists():
        if json.loads(file.read_text(encoding="utf8")) != manifest:
            raise ValueError("Data or configuration changed. Select a new checkpoint directory.")
    else:
        if cfg.get("intro_light") and any(directory.glob("M*/*.pt")):
            raise ValueError("Thiếu manifest của lần huấn luyện trước")
        save_atomic(file, manifest)


def run_child(script, config, device, *args):
    subprocess.run([sys.executable, "-u", str(ROOT / "scripts" / script), "--config",
                    str(config), "--device", device, *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--action", choices=["train", "report", "evaluate"], required=True)
    parser.add_argument("--models", nargs="+", choices=MODELS)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()
    config = args.config.resolve()
    cfg = yaml.safe_load(config.read_text(encoding="utf8"))
    settings = cfg["training"]
    variants = MODELS
    if cfg.get("intro_light"):
        from src.datasets.intro_light import MODELS as variants
        if (args.split != "val" or not set(args.models or variants) <= set(variants)
                or (not settings["fast_dev_run"] and args.device != "cuda")):
            parser.error("10.3 chỉ chạy M2/M6 trên validation, dùng CUDA khi huấn luyện đầy đủ")
    args.models = args.models or variants
    check_inputs(ROOT, cfg)
    target = 1 if settings["fast_dev_run"] else settings["epochs"]
    if args.action == "train":
        for variant in args.models:
            path = checkpoint_path(ROOT, settings, variant)
            if settings["auto_resume"] and completed(path, target):
                print(f"{variant} already completed", flush=True)
                continue
            print(f"Training {variant}", flush=True)
            # The trainer checks the saved config, restores AdamW, AMP and RNG, and
            # does no further updates for a run already at its target epoch.
            extra = ["--fast-dev-run"] if settings["fast_dev_run"] else []
            run_child("train.py", config, args.device, "--variant", variant, *extra)
            save_atomic(path.parent / "completed.json", {
                "last": path.stat().st_size, "best": path.with_name("best_model.pt").stat().st_size})
            summarize(ROOT, cfg, variants)
    summary = summarize(ROOT, cfg, variants)
    print(summary.to_string(index=False))
    if args.action == "evaluate":
        if len(summary) != len(variants) or not summary.complete.all():
            raise RuntimeError(f"Chưa hoàn tất {variants}")
        if cfg.get("intro_light") and not all(
                completed(checkpoint_path(ROOT, settings, v), target) for v in variants):
            raise RuntimeError("Cần chạy lại train để khôi phục checkpoint")
        run_child("evaluate.py", config, args.device, "--split", args.split, "--models", *variants)
        mode = "fast_dev" if settings["fast_dev_run"] else "full"
        folder = ROOT / cfg["evaluation_dir"] / mode / args.split
        if cfg.get("intro_light"):
            if not settings["fast_dev_run"]:
                from src.eval.light_report import report
                report(ROOT / cfg["processed_dir"], folder, summary)
        else:
            print(ablation_table(folder, summary).to_string(index=False))


if __name__ == "__main__":
    main()
