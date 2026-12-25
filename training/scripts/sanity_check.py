"""Run two forward/backward passes without updating model weights."""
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
from src.models.losses import HybridLoss
from src.models.phobert_encoder import verified_backbone


def gradient_norm(module):
    grads = [p.grad for p in module.parameters() if p.requires_grad]
    if not grads or any(g is None for g in grads):
        raise RuntimeError("Missing gradient")
    norm = torch.stack([g.float().norm() for g in grads]).norm()
    if not torch.isfinite(norm) or norm.item() == 0:
        raise RuntimeError(f"Invalid gradient norm: {norm}")
    return norm.item()


def run(cfg, device, fast_dev_run=True):
    if not fast_dev_run:
        raise ValueError("Only fast_dev_run is supported")
    torch.manual_seed(cfg["seed"])
    train, spec = cfg["training"], cfg["model"].copy()
    cuda = device.type == "cuda"
    amp = cuda and train["fp16"]
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    folder = ROOT / cfg["processed_dir"]
    dataset = MedicalDataset(folder / "train.csv")
    sampler = BalancedBatchSampler(dataset.labels, train["batch_size"], cfg["seed"])
    loader = DataLoader(dataset, batch_sampler=sampler,
                        collate_fn=DataCollator(load_tokenizer(folder / "tokenizer"),
                                                train["max_length"]))
    cached = ROOT / "outputs/backbones/phobert-base-v2"
    if spec["backbone"] == "vinai/phobert-base-v2":
        spec["backbone"] = verified_backbone(cached)
    model = HybridModel(**spec, freeze_phobert=train["freeze_phobert"]).to(device).train()
    loss_fn = HybridLoss(train["lambda_cl"], train["temperature"])
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.)
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=1024)
    report = {"device": torch.cuda.get_device_name() if cuda else "cpu", "fp16": amp,
              "torch": torch.__version__, "backbone": cfg["model"]["backbone"],
              "freeze_phobert": model.encoder.frozen, "fast_dev_run": True,
              "parameters": sum(p.numel() for p in model.parameters()),
              "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "batches": []}
    shapes = {}

    def capture(name):
        def hook(module, inputs, output):
            value = output[0] if isinstance(output, tuple) else output
            shapes[name] = list(value.shape)
        return hook

    for name in ("encoder", "cnn", "attention", "fusion", "classifier", "projection"):
        getattr(model, name).register_forward_hook(capture(name))
    iterator = iter(loader)
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        batch = {key: tensor.to(device) for key, tensor in next(iterator).items()}
        labels = batch.pop("labels")
        b, length = batch["input_ids"].shape
        if labels.bincount(minlength=2).tolist() != [b//2, b//2]:
            raise RuntimeError("Unbalanced batch")
        with torch.amp.autocast(device.type, dtype=torch.float16, enabled=amp):
            output = model(**batch)
            losses = loss_fn(output, labels)
        expected = {"encoder": [b, length, 768], "cnn": [b, spec["filters"]*len(spec["kernels"])],
                    "attention": [b, 768], "fusion": [b, spec["fusion_dim"]],
                    "classifier": [b, spec["num_classes"]], "projection": [b, spec["projection_dim"]]}
        if shapes != expected or not all(torch.isfinite(v) for v in losses.values()):
            raise RuntimeError(f"Invalid shapes or losses: {shapes}, {losses}")
        scaler.scale(losses["total_loss"]).backward()
        scaler.unscale_(optimizer)
        scaler.update()
        norms = {name: gradient_norm(module) for name, module in model.named_children()
                 if name != "encoder" or not model.encoder.frozen}
        enc_grads = sum(p.grad is not None for p in model.encoder.parameters())
        if model.encoder.frozen and (enc_grads or model.encoder.model.training):
            raise RuntimeError("Frozen encoder received gradients or enabled dropout")
        report["batches"].append({"shapes": shapes.copy(), "labels": labels.tolist(),
                                  "loss": {k: v.item() for k, v in losses.items()},
                                  "gradient_norms": norms, "encoder_grad_tensors": enc_grads})
    if cuda:
        report["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
        report["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
        if torch.cuda.max_memory_reserved() >= train["max_vram_gb"] * 1e9:
            raise RuntimeError("VRAM budget exceeded")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/local_4gb.yaml")
    parser.add_argument("--freeze-phobert", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    if args.freeze_phobert:
        cfg["training"]["freeze_phobert"] = True
    report = run(cfg, torch.device(args.device), fast_dev_run=True)
    destination = ROOT / "outputs/metrics" / f"sanity_{args.device}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    result = json.dumps(report, indent=2)
    destination.write_text(result, encoding="utf8")
    print(result)
