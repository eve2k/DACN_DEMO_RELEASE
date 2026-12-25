import torch


class DataCollator:
    def __init__(self, tokenizer, max_length=128):
        if not 5 <= max_length <= 256:
            raise ValueError("Expected 5 <= max_length <= 256")
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __call__(self, samples):
        texts = [s["segmented_text"] for s in samples]
        encoded = self.tokenizer(texts, padding=True, truncation=True,
                                 max_length=self.max_length, return_tensors="pt",
                                 return_token_type_ids=False, return_attention_mask=True)
        # Keep even a batch of short strings compatible with Conv1d(kernel_size=5).
        width = encoded["input_ids"].shape[1]
        if width < 5:
            for key, pad in (("input_ids", self.tokenizer.pad_token_id), ("attention_mask", 0)):
                encoded[key] = torch.nn.functional.pad(encoded[key], (0, 5-width), value=pad)
        return {"input_ids": encoded["input_ids"],       # [B, L]
                "attention_mask": encoded["attention_mask"],  # [B, L]
                "labels": torch.tensor([s["label"] for s in samples], dtype=torch.long)}  # [B]
