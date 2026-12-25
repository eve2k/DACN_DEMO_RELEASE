"""Lock the Robust V2 validation selections and evaluate the held-out test."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate import VARIANTS
from src.eval.final_report import write_report
from src.trainers.checkpoint import checkpoint_path, save_atomic


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    output = ROOT / "outputs/final_evaluation"
    if args.report_only:
        write_report(output, VARIANTS)
        return
    base = yaml.safe_load((ROOT / "configs/official_local.yaml").read_text(encoding="utf8"))
    official = ROOT / base["official_dir"]
    study = official / "checkpoints/robust_v2/study"
    manifest = json.loads((study / "manifest.json").read_text(encoding="utf8"))
    folder = ROOT / base["processed_dir"]
    for relative, expected in manifest["sha256"].items():
        if digest(folder / relative) != expected:
            raise ValueError(f"Official study input differs: {relative}")
    cfg = manifest["config"]
    cfg["evaluation_dir"] = "outputs/final_evaluation"
    cfg["training"].update(
        checkpoint="DACN_Official_Results/checkpoints/robust_v2/last_checkpoint.pt",
        max_vram_gb=base["training"]["max_vram_gb"],
    )
    selection = pd.read_csv(study / "best_validation.csv").set_index("variant")
    locked = {}
    for variant in VARIANTS[2:]:
        row = selection.loc[variant]
        if not row["complete"]:
            raise ValueError(f"Incomplete training: {variant}")
        path = checkpoint_path(ROOT, cfg["training"], variant).with_name("best_model.pt")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["epoch"] != row.best_epoch or state["config"]["model"].get("variant", "M6") != variant:
            raise ValueError(f"Checkpoint differs from validation selection: {variant}")
        locked[variant] = {
            "epoch": int(row.best_epoch),
            "validation_macro_f1": float(row.macro_f1),
            "checkpoint": path.relative_to(ROOT).as_posix(),
            "sha256": digest(path),
            "checkpoint_config": state["config"],
        }
        del state
    output = ROOT / cfg["evaluation_dir"]
    batch_size = 16
    save_atomic(output / "validation_lock.json", {
        "selection_metric": "macro_f1",
        "selected_neural_model": max(locked, key=lambda model: locked[model]["validation_macro_f1"]),
        "validation_input_sha256": manifest["sha256"],
        "checkpoints": locked,
        "baselines": {"M0": "train-only depth-1 decision tree on whitespace length",
                      "M1": "train-only segmented TF-IDF + logistic regression"},
        "device": args.device,
        "batch_size": batch_size,
        "decision": "argmax in label order [Fake, Real]",
    })
    config_path = output / "locked_config.yaml"
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf8")
    stats = {}
    from src.eval.error_analysis import overlap_audit

    heldout = pd.read_csv(folder / "test.csv", keep_default_na=False)
    for split in ("train", "val"):
        reference = pd.read_csv(folder / f"{split}.csv", keep_default_na=False,
                                usecols=["group_id", "clean_text", "segmented_text"])
        stats[split], _ = overlap_audit(reference, heldout)
        if any(stats[split][key] for key in ("group_id", "clean_text", "segmented_text")):
            raise ValueError(f"Exact overlap with {split}")
    save_atomic(output / "split_audit.json", {
        "test_sha256": digest(folder / "test.csv"), "overlap": stats,
    })
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/evaluate.py"), "--config", str(config_path),
         "--models", *VARIANTS, "--split", "test", "--device", args.device,
         "--batch-size", str(batch_size)],
        cwd=ROOT, check=True,
    )
    write_report(output, VARIANTS)


if __name__ == "__main__":
    main()
