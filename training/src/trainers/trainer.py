import math
from itertools import islice

import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from src.models.losses import HybridLoss
from .checkpoint import restore, save_epoch


class Trainer:
    def __init__(self, model, config, device, train_batches):
        self.config = config
        t = config["training"]
        self.device = device
        self.cuda = device.type == "cuda"
        self.amp = self.cuda and t["fp16"]
        self.fast = t["fast_dev_run"]
        self.epochs = 1 if self.fast else t["epochs"]
        self.accum = t["gradient_accumulation_steps"]
        self.batches = 2 if self.fast else train_batches
        if train_batches < self.batches or min(self.accum, self.batches, self.epochs) < 1:
            raise ValueError("Invalid batch count, accumulation or epoch count")
        self.model = model.to(device)
        self.loss_fn = HybridLoss(t["lambda_cl"], t["temperature"])
        groups = []
        for encoder, lr in [(True, t["backbone_lr"]), (False, t["head_lr"])]:
            params = [p for n, p in model.named_parameters()
                      if p.requires_grad and n.startswith("encoder.") == encoder]
            if params:
                groups.append({"params": params, "lr": lr})
        self.optimizer = torch.optim.AdamW(groups, weight_decay=t["weight_decay"])
        updates = math.ceil(self.batches / self.accum) * self.epochs
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer, int(updates * t["warmup_ratio"]), updates)
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp, init_scale=1024)
        self.history = []
        self.best = -1.0
        self.steps = 0

    def _forward(self, batch):
        ids, mask, labels = (batch[k].to(self.device)
                             for k in ("input_ids", "attention_mask", "labels"))
        with torch.amp.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
            output = self.model(ids, mask)
        if output.logits.shape != (len(labels), 2):
            raise ValueError("Expected logits [B,2]")
        return output, labels

    def _update(self):
        self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0,
                                              error_if_nonfinite=self.fast or not self.amp)
        if self.fast and norm.item() == 0:
            raise RuntimeError("Zero gradient")
        scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if self.scaler.get_scale() >= scale:  # AMP skips a step on overflow
            self.scheduler.step()
            self.steps += 1
        self.optimizer.zero_grad(set_to_none=True)
        return norm.item()

    def train_epoch(self, loader):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        start = self.steps
        totals = {}
        debug = []
        batches = islice(loader, self.batches)
        for i, batch in enumerate(tqdm(batches, total=self.batches, desc="Train")):
            output, labels = self._forward(batch)
            losses = self.loss_fn(output, labels)
            if not torch.isfinite(losses["total_loss"]):
                raise FloatingPointError(f"Non-finite loss at batch {i}")
            # The final window may contain fewer microbatches than configured.
            window = min(self.accum, self.batches - (i // self.accum) * self.accum)
            self.scaler.scale(losses["total_loss"] / window).backward()
            for name, value in losses.items():
                totals[name] = totals.get(name, 0) + value.detach()
            if self.fast:
                debug.append({"input": list(batch["input_ids"].shape),
                              "logits": list(output.logits.shape),
                              "projection": list(output.embeddings.shape) if output.embeddings is not None else None,
                              "labels": labels.tolist(),
                              **{k: v.item() for k, v in losses.items()}})
            if (i + 1) % self.accum == 0 or i + 1 == self.batches:
                norm = self._update()
                if self.fast:
                    debug[-1]["gradient_norm_before_clip"] = norm
        if self.steps == start:
            raise RuntimeError("No optimizer update completed")
        stats = {k: v.item() / self.batches for k, v in totals.items()}
        stats.update(updates=self.steps-start, skipped=math.ceil(self.batches/self.accum)-(self.steps-start))
        if self.fast:
            stats["batches"] = debug
        return stats

    @torch.no_grad()
    def validate(self, loader):
        self.model.eval()
        truth, preds = [], []
        ce_sum = 0.0
        for batch in islice(loader, 2 if self.fast else None):
            output, labels = self._forward(batch)
            if not torch.isfinite(output.logits).all():
                raise FloatingPointError("Non-finite validation logits")
            ce_sum += torch.nn.functional.cross_entropy(
                output.logits.float(), labels, reduction="sum").item()
            truth.extend(labels.tolist())
            preds.extend(output.logits.argmax(-1).tolist())
        if not truth:
            raise ValueError("Empty validation set")
        precision, recall, macro, _ = precision_recall_fscore_support(
            truth, preds, labels=[0, 1], average="macro", zero_division=0)
        return {"samples": len(truth), "ce_loss": ce_sum / len(truth), "macro_f1": float(macro),
                "weighted_f1": float(f1_score(truth, preds, average="weighted")),
                "accuracy": float(accuracy_score(truth, preds)),
                "macro_precision": float(precision), "macro_recall": float(recall),
                "confusion_matrix": confusion_matrix(truth, preds, labels=[0, 1]).tolist()}

    def fit(self, train, val, path, resume=True):
        t = self.config["training"]
        start = restore(path, self) if resume and t["auto_resume"] and path.is_file() else 0
        print(f"Restored epochs: {start}, global_step: {self.steps}", flush=True)
        for epoch in range(start, self.epochs):
            train.batch_sampler.set_epoch(epoch)
            stats = self.train_epoch(train)
            metrics = self.validate(val)
            improved = metrics["macro_f1"] > self.best
            self.best = max(self.best, metrics["macro_f1"])
            row = {"epoch": epoch+1, "train": stats, "validation": metrics,
                   "global_step": self.steps, "best_macro_f1": self.best, "amp": self.amp}
            if self.cuda:
                peak = torch.cuda.max_memory_reserved()
                row["peak_reserved_mib"] = peak / 2**20
                row["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
                if self.fast and peak >= t["max_vram_gb"] * 1e9:
                    raise RuntimeError("Exceeded VRAM budget")
            self.history.append(row)
            save_epoch(path, self, improved)
            if self.config.get("learning_curves"):
                from src.eval.study import plot_history
                plot_history(path.parent, self.history, self.config["model"].get("variant", "M6"))
            print(row, flush=True)
        return self.history
