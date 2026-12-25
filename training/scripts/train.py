import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets.collator import DataCollator
from src.datasets.dataset import BalancedBatchSampler, MedicalDataset
from src.datasets.tokenizer import load_tokenizer
from src.models.hybrid_model import HybridModel
from src.models.phobert_encoder import verified_backbone
from src.trainers.checkpoint import checkpoint_path, restore, save_atomic
from src.trainers.trainer import Trainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--variant", choices=["M2", "M3", "M4", "M5", "M6"], default="M6")
    parser.add_argument("--device", choices=["cuda", "cpu"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--freeze-phobert", action=argparse.BooleanOptionalAction)
    parser.add_argument("--fast-dev-run", action=argparse.BooleanOptionalAction)
    parser.add_argument("--restart-debug", action="store_true",
                        help="Start over in the isolated fast_dev directory")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    t = cfg["training"]
    for key in ("fast_dev_run", "freeze_phobert"):
        if getattr(args, key) is not None:
            t[key] = getattr(args, key)
    device = torch.device(args.device)
    if cfg.get("intro_light"):
        from src.datasets.intro_light import MODELS, verify_protocol
        if args.variant not in MODELS and not (args.variant == "M5" and cfg.get("filter_version") == "expanded_104"):
            parser.error("Phiên bản dữ liệu này không hỗ trợ mô hình đã chọn")
        cfg["data_manifest_sha256"] = verify_protocol(ROOT, cfg)
    if args.variant != "M6":
        cfg["model"]["variant"] = args.variant
        t["lambda_cl"] = 0.0
    path = checkpoint_path(ROOT, t, args.variant)
    if args.restart_debug and not t["fast_dev_run"]:
        parser.error("--restart-debug requires --fast-dev-run")
    torch.manual_seed(cfg["seed"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    folder = ROOT / cfg["processed_dir"]
    collate = DataCollator(load_tokenizer(folder / "tokenizer"), t["max_length"])
    dataset = MedicalDataset(folder / "train.csv")
    sampler = BalancedBatchSampler(dataset.labels, t["batch_size"], cfg["seed"])
    train = DataLoader(dataset, batch_sampler=sampler, collate_fn=collate)
    val = DataLoader(MedicalDataset(folder / "val.csv"), batch_size=t["batch_size"],
                     shuffle=False, collate_fn=collate)
    spec = cfg["model"].copy()
    if spec["backbone"] == "vinai/phobert-base-v2":
        spec["backbone"] = verified_backbone(ROOT / "outputs/backbones/phobert-base-v2")
    model = HybridModel(**spec, freeze_phobert=t["freeze_phobert"])
    trainer = Trainer(model, cfg, device, len(train))
    resumed = t["auto_resume"] and path.exists() and not args.restart_debug
    if t["fast_dev_run"] and not resumed:
        before = model.classifier.weight.detach().clone()
    trainer.fit(train, val, path, resume=not args.restart_debug)
    if resumed:
        # Recover history if Drive disconnected after last_checkpoint.pt was committed.
        save_atomic(path.with_name("history.json"), trainer.history)
    if t["fast_dev_run"] and not resumed:
        delta = (model.classifier.weight.detach() - before).norm().item()
        if not delta > 0:
            raise RuntimeError("Classifier did not change")
        # Verify on-disk checkpoint against a deliberately changed parameter.
        expected = model.classifier.weight.detach().clone()
        with torch.no_grad():
            model.classifier.weight.zero_()
        epoch = restore(path, trainer)
        torch.testing.assert_close(model.classifier.weight, expected, rtol=0, atol=0)
        report = {"classifier_delta_l2": delta, "restored_epoch": epoch,
                  "restored_step": trainer.steps, "scaler": trainer.scaler.state_dict(),
                  "device": torch.cuda.get_device_name() if trainer.cuda else "cpu"}
        save_atomic(path.with_name("restore_check.json"), report)
        print(json.dumps(report))


if __name__ == "__main__":
    main()
