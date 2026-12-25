"""Word-level LIME with the training preprocessing and bounded GPU batches."""
import re
from functools import lru_cache

import numpy as np
import torch
from lime.lime_text import LimeTextExplainer

from src.datasets.collator import DataCollator
from src.datasets.intro_expanded import prepare_text
from src.datasets.segmentation import segment

NAMES = ("Fake", "Real")


@lru_cache(maxsize=4096)
def prepare(text):
    return segment(text) if text else ""


def word_tokens(text):
    """Map Underthesea compounds back to exact substrings of the normalized input."""
    tokens = []
    pos = 0
    for token in prepare(text).split():
        if not re.search(r"\w", token):
            continue
        raw = token.replace("_", " ")
        start = text.find(raw, pos)
        if start < 0:
            # Underthesea may rewrite spelling. Keep every original word explainable.
            return re.findall(r"\w+", text)
        tokens.append(raw)
        pos = start + len(raw)
    return tokens


class VietnameseLIME:
    def __init__(self, model, tokenizer, device, batch_size=8, max_length=128,
                 fp16=True, seed=42, filter_version="original"):
        if batch_size < 1:
            raise ValueError("Positive batch_size required")
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.collate = DataCollator(tokenizer, max_length)
        self.batch_size = batch_size
        self.amp = fp16 and self.device.type == "cuda"
        self.seed = seed
        self.filter_version = filter_version

    @torch.no_grad()
    def predict_proba(self, texts):
        """Raw Vietnamese -> [N,2], ordered Fake, Real. Empty perturbations are valid."""
        results = []
        for i in range(0, len(texts), self.batch_size):
            samples = [{"segmented_text": prepare(prepare_text(s, self.filter_version).text), "label": 0}
                       for s in texts[i:i+self.batch_size]]
            batch = self.collate(samples)
            with torch.amp.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                output = self.model(batch["input_ids"].to(self.device),
                                    batch["attention_mask"].to(self.device))
            results.append(output.logits.float().softmax(-1).cpu().numpy())
        probs = np.concatenate(results) if results else np.empty((0, 2), dtype=np.float32)
        if probs.shape != (len(texts), 2) or not np.isfinite(probs).all():
            raise ValueError("Invalid binary probabilities")
        return probs

    def _predict_unique(self, texts):
        # Giữ số lần lặp trong hồi quy LIME nhưng chỉ suy luận một lần mỗi biến thể.
        order = dict.fromkeys(texts)
        index = {text: i for i, text in enumerate(order)}
        probabilities = self.predict_proba(list(order))
        return probabilities[[index[text] for text in texts]]

    def explain(self, text, num_samples=2000, num_features=10, label=None, *, kernel_width=25):
        try:
            raw = prepare_text(text, self.filter_version).text
            if num_samples < 2 or num_features < 1 or not word_tokens(raw):
                raise ValueError("LIME requires words, at least two samples and one feature")
            explainer = LimeTextExplainer(class_names=list(NAMES), split_expression=word_tokens,
                                          bow=True, random_state=self.seed, kernel_width=kernel_width)
            if label is None:
                result = explainer.explain_instance(raw, self._predict_unique, top_labels=1,
                                                    num_features=num_features, num_samples=num_samples)
                label = int(result.top_labels[0])
            else:
                label = int(label)
                if label not in (0, 1):
                    raise ValueError("label must be 0 or 1")
                result = explainer.explain_instance(raw, self._predict_unique, labels=[label],
                                                    num_features=num_features, num_samples=num_samples)
            indexed = result.domain_mapper.indexed_string
            features = []
            for idx, weight in result.local_exp[label]:
                features.append({"word": indexed.word(idx), "weight": float(weight),
                                 "positions": [int(p) for p in indexed.string_position(idx)]})
            return {"text": raw, "prediction": label, "probabilities": result.predict_proba.tolist(),
                    "features": features, "r2": float(result.score),
                    "local_prediction": float(result.local_pred[0]),
                    "intercept": float(result.intercept[label]), "kernel_width": kernel_width, "seed": self.seed,
                    "num_samples": num_samples, "batch_size": self.batch_size, "fp16": self.amp}
        finally:
            prepare.cache_clear()
            torch.cuda.empty_cache()
