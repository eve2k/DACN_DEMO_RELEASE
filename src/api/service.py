"""Sequential local inference, comparison and LIME explanation for official checkpoints."""
import gc
import re

from src.xai.occlusion import occlude
import os
import threading
import time
from pathlib import Path
from uuid import uuid4

import torch
import yaml

from src.datasets.collator import DataCollator
from src.datasets.intro_expanded import prepare_text
from src.datasets.segmentation import segment
from src.datasets.tokenizer import load_tokenizer
from src.xai.summary import finite, summarize
from src.xai.lime_explainer import NAMES, VietnameseLIME, prepare

ROOT = Path(__file__).resolve().parents[2]
MODELS = DEMO_MODELS = ("M5",)
SUPPORTED = set(MODELS)
DEFAULT_MODEL = "M5"


class DemoError(Exception):
    status_code = 400


class EmptyTextError(DemoError):
    status_code = 422


class UnknownModelError(DemoError):
    status_code = 422


class MissingWeightsError(DemoError):
    status_code = 503


class VramBudgetError(DemoError):
    status_code = 503


def _label_name(label):
    return NAMES[int(label)]


class InferenceService:
    """Holds at most one model on the GPU and caches the other on CPU."""

    def __init__(self, config_path=None, device=None, project_root=None):
        self.root = Path(project_root) if project_root else ROOT
        config_path = Path(config_path or os.environ.get("DACN_DEMO_CONFIG")
                           or self.root / "configs/official_local.yaml")
        self.config = yaml.safe_load(config_path.read_text(encoding="utf8"))
        self.filter_version = self.config["filter_version"]
        prepare_text("", self.filter_version)
        training = self.config["training"]
        self.dataset_dir = self.root / "model"
        self.max_length = int(training["max_length"])
        self.max_vram_gb = float(training["max_vram_gb"])
        self.amp = bool(training.get("fp16", True))
        self.seed = int(self.config.get("seed", 42))
        self.lime_batch_size = int(self.config.get("lime_batch_size", 8))
        chosen = device or os.environ.get("DACN_DEMO_DEVICE")
        if chosen is None:
            chosen = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(chosen)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Thiết bị CUDA không khả dụng")
        self._lock = threading.RLock()
        self._tokenizer = None
        self._collator = None
        self._model = None
        self._active = None
        self._cpu_cache = {}
        self._epochs = {}
        self.peak_vram_mib = 0.0
        self.last_load_ms = None

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = load_tokenizer(self.dataset_dir / "tokenizer")
        return self._tokenizer

    @property
    def collator(self):
        if self._collator is None:
            self._collator = DataCollator(self.tokenizer, self.max_length)
        return self._collator

    def checkpoint_path(self, variant):
        if variant not in SUPPORTED:
            raise UnknownModelError(f"Mô hình không hỗ trợ: {variant}")
        return self.root / "model/best_model.pt"

    def tokenizer_ready(self):
        folder = self.dataset_dir / "tokenizer"
        return all((folder / name).is_file() for name in ("vocab.txt", "bpe.codes"))

    def health(self, models_to_check=MODELS):
        models = {}
        for variant in models_to_check:
            path = self.checkpoint_path(variant)
            models[variant] = {
                "available": path.is_file() and self.tokenizer_ready(),
                "checkpoint_exists": path.is_file(),
                "checkpoint": str(path.relative_to(self.root)) if path.is_relative_to(self.root) else str(path),
                "loaded": self._active == variant,
            }
        return {
            "status": "ok" if all(m["available"] for m in models.values()) else "degraded",
            "default_model": models_to_check[0],
            "device": str(self.device),
            "cuda_available": bool(torch.cuda.is_available()),
            "max_length": self.max_length,
            "filter_version": self.filter_version,
            "models": models,
            "tokenizer_ready": self.tokenizer_ready(),
            "vram_peak_mib": round(self.peak_vram_mib, 1) if self.peak_vram_mib else None,
            "vram_budget_mib": round(self.max_vram_gb * 1e9 / 2**20, 1),
        }

    def _release_active(self):
        if self._model is None or self._active is None:
            return
        variant = self._active
        if self.device.type == "cuda":
            self._model.to("cpu")
        self._cpu_cache[variant] = self._model
        self._model = None
        self._active = None
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _ensure_model(self, variant):
        if variant not in SUPPORTED:
            raise UnknownModelError(f"Mô hình không hỗ trợ: {variant}")
        if self._active == variant and self._model is not None:
            return self._model
        if self._model is not None:
            self._release_active()
        model = self._cpu_cache.pop(variant, None)
        if model is None:
            path = self.checkpoint_path(variant)
            if not path.is_file():
                raise MissingWeightsError(f"Thiếu trọng số mô hình {variant}: {path}")
            if not self.tokenizer_ready():
                raise MissingWeightsError(
                    f"Thiếu tokenizer trong {self.dataset_dir / 'tokenizer'}")
            from .weights import load_model

            start = time.perf_counter()
            try:
                model, epoch, _ = load_model(path, variant, self.config)
            except FileNotFoundError as exc:
                raise MissingWeightsError(f"Thiếu tệp mô hình: {path}") from exc
            self._epochs[variant] = epoch
            self.last_load_ms = (time.perf_counter() - start) * 1000
        else:
            start = time.perf_counter()
        self._model = model.to(self.device).eval()
        self._active = variant
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return self._model

    def _update_vram(self):
        if self.device.type != "cuda":
            return
        reserved = torch.cuda.max_memory_reserved()
        self.peak_vram_mib = max(self.peak_vram_mib, reserved / 2**20)
        if reserved >= self.max_vram_gb * 1e9:
            raise VramBudgetError(
                f"Vượt ngân sách VRAM: {reserved / 2**20:.0f} MiB "
                f"≥ {self.max_vram_gb * 1e9 / 2**20:.0f} MiB")

    def _prepare(self, text):
        if not isinstance(text, str):
            raise EmptyTextError("Văn bản không hợp lệ.")
        clean = prepare_text(text, self.filter_version).text
        if not re.search(r"\w", clean):
            raise EmptyTextError("Văn bản không được để trống.")
        if not self.tokenizer_ready():
            raise MissingWeightsError(f"Thiếu tokenizer trong {self.dataset_dir / 'tokenizer'}")
        segmented = segment(clean)
        tokens = len(self.tokenizer.encode(segmented, truncation=False, verbose=False))
        return clean, segmented, tokens, tokens > self.max_length

    def _infer(self, model, segmented):
        batch = self.collator([{"segmented_text": segmented, "label": 0}])
        ids = batch["input_ids"].to(self.device)
        mask = batch["attention_mask"].to(self.device)
        with torch.inference_mode():
            with torch.amp.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                output = model(ids, mask)
            probs = output.logits.float().softmax(-1)[0].detach().cpu().tolist()
        if len(probs) != 2 or not all(map(lambda p: 0.0 <= p <= 1.0, probs)):
            raise RuntimeError("Xác suất đầu ra không hợp lệ")
        return probs

    def predict(self, text, model=DEFAULT_MODEL):
        variant = model or DEFAULT_MODEL
        if variant not in SUPPORTED:
            raise UnknownModelError(f"Mô hình không hỗ trợ: {variant}")
        start = time.perf_counter()
        with self._lock:
            clean, segmented, tokens, truncated = self._prepare(text)
            net = self._ensure_model(variant)
            probs = self._infer(net, segmented)
            self._update_vram()
            elapsed_ms = (time.perf_counter() - start) * 1000
        label = int(probs[1] >= probs[0])
        return {
            "model": variant,
            "variant": variant,
            "label": label,
            "label_name": _label_name(label),
            "probabilities": {"fake": float(probs[0]), "real": float(probs[1])},
            "truncated": bool(truncated),
            "tokens": int(tokens),
            "max_length": self.max_length,
            "processing_ms": round(elapsed_ms, 2),
            "device": str(self.device),
            "text": clean,
            "filter_version": self.filter_version,
        }

    def explain(self, text, model=DEFAULT_MODEL, num_samples=1000, num_features=10):
        variant = model or DEFAULT_MODEL
        if variant not in SUPPORTED:
            raise UnknownModelError(f"Mô hình không hỗ trợ: {variant}")
        if num_samples < 2 or num_samples > 5000:
            raise DemoError("num_samples phải nằm trong khoảng 2–5000.")
        if num_features < 1 or num_features > 30:
            raise DemoError("num_features phải nằm trong khoảng 1–30.")
        start = time.perf_counter()
        with self._lock:
            clean, segmented, tokens, truncated = self._prepare(text)
            net = self._ensure_model(variant)
            wrapper = VietnameseLIME(
                net, self.tokenizer, self.device,
                batch_size=self.lime_batch_size, max_length=self.max_length,
                fp16=self.amp, seed=self.seed, filter_version=self.filter_version,
            )
            direct_probs = self._infer(net, segmented)
            if len(direct_probs) != 2:
                raise RuntimeError("Mô hình trả về xác suất không hợp lệ")
            label = int(direct_probs[1] >= direct_probs[0])
            result = wrapper.explain(clean, num_samples, num_features, label=label,
                                     kernel_width=12.5 if variant in DEMO_MODELS else 25)
            try:
                occlusion = occlude(clean, wrapper, label, direct_probs[label], num_features, truncated)
            finally:
                prepare.cache_clear()
                torch.cuda.empty_cache()
            probs = direct_probs
            explanation_id = uuid4().hex
            stem = self.root / "outputs/demo/explanations" / explanation_id / "lime"
            r2 = result.get("r2")
            r2 = float(r2) if finite(r2) else None
            display_name = "PhoBERT + CNN đa tỉ lệ + Attention" if variant == "M5" else variant
            summary = summarize(display_name, label, result["features"], r2)
            render_result = {
                "summary": summary,
                "display_name": display_name,
                "text": result["text"],
                "prediction": label,
                "probabilities": probs,
                "features": result["features"],
                "r2": r2,
                "local_prediction": result["local_prediction"],
                "intercept": result["intercept"],
                "num_samples": result["num_samples"],
                "variant": variant,
                "label": label,
                "unlabeled": True,
                "split": "demo",
                "row_index": 0,
                "fast_dev_run": False,
            }
            from src.xai.report import render

            render(render_result, stem)
            self._update_vram()
            elapsed_ms = (time.perf_counter() - start) * 1000
        return {
            "id": explanation_id,
            "text": clean,
            "filter_version": self.filter_version,
            "model": variant,
            "variant": variant,
            "label": label,
            "label_name": _label_name(label),
            "probabilities": {"fake": float(probs[0]), "real": float(probs[1])},
            "truncated": bool(truncated),
            "tokens": int(tokens),
            "max_length": self.max_length,
            "processing_ms": round(elapsed_ms, 2),
            "device": str(self.device),
            "features": result["features"],
            "r2": r2,
            "summary": summary,
            "local_prediction": float(result["local_prediction"]),
            "intercept": float(result["intercept"]),
            "occlusion": occlusion,
            "lime_kernel_width": result.get("kernel_width"),
            "lime_probabilities": {
                "fake": float(result["probabilities"][0]),
                "real": float(result["probabilities"][1]),
            },
            "num_samples": int(result["num_samples"]),
            "num_features": int(num_features),
            "batch_size": self.lime_batch_size,
            "html_url": f"/api/explanations/{explanation_id}/html",
            "png_url": f"/api/explanations/{explanation_id}/png",
        }

    def explanation_file(self, explanation_id, kind):
        if kind not in ("html", "png") or not explanation_id.isalnum() or len(explanation_id) != 32:
            raise FileNotFoundError(explanation_id)
        path = self.root / "outputs/demo/explanations" / explanation_id / f"lime.{kind}"
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def reset_peak_vram(self):
        """Testing helper: reset CUDA high-water mark and service peak."""
        self.peak_vram_mib = 0.0
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    def release(self):
        with self._lock:
            if self._model is not None:
                self._release_active()
            for model in list(self._cpu_cache.values()):
                model.to("cpu")
            self._cpu_cache.clear()
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
