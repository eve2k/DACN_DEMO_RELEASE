"""Full-text mean pooling and exact blocked validation-to-train cosine search."""
import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm

REPO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REV = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"


@torch.inference_mode()
def encode(texts, root, device, batch=96):
    from transformers import AutoTokenizer, AutoModel
    folder = root / "outputs/backbones/semantic_minilm"
    files = ["config.json", "tokenizer_config.json", "special_tokens_map.json",
             "tokenizer.json", "model.safetensors"]
    if not all((folder / file).exists() for file in files):
        from huggingface_hub import snapshot_download
        snapshot_download(REPO, revision=REV, allow_patterns=files, local_dir=folder)
    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModel.from_pretrained(folder).eval().to(device)
    key = hashlib.sha256((REV+"mean512-v1"+"\0".join(texts)).encode()).hexdigest()
    cache = root / "data/processed/.audit" / key
    cache.mkdir(exist_ok=True, parents=True)
    order = np.argsort([len(x) for x in texts], kind="stable")
    result = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    lens = np.empty(len(texts), dtype=int)
    for i in tqdm(range(0, len(order), batch), mininterval=10, desc="MiniLM"):
        ids = order[i:i+batch]
        file = cache / f"{batch}_{i}.npz"
        if not file.exists():
            x = tokenizer([texts[j] for j in ids], padding=True, truncation=False,
                          return_tensors="pt", verbose=False)
            sizes = x.attention_mask.sum(1).numpy()
            if sizes.max() > 512:
                raise ValueError("Input exceeds maximum context, split into chunks first")
            x = x.to(device)
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=device.type=="cuda"):
                hidden = model(**x).last_hidden_state.float()
            mask = x.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            features = F.normalize(pooled, dim=-1)
            if not torch.isfinite(features).all():
                raise ValueError("Invalid embedding")
            tmp = file.with_suffix(".tmp.npz")
            np.savez(tmp, vectors=features.cpu().numpy(), lengths=sizes)
            tmp.replace(file)
        with np.load(file) as f:
            result[ids], lens[ids] = f["vectors"], f["lengths"]
    return result, lens


@torch.inference_mode()
def nearest(train, val, device, block=256):
    refs = torch.as_tensor(train, device=device, dtype=torch.float32)
    query = torch.as_tensor(val, device=device, dtype=torch.float32)
    indices, scores = [], []
    for chunk in query.split(block):
        score, index = (chunk @ refs.T).max(dim=1)
        scores.append(score.cpu())
        indices.append(index.cpu())
    return torch.cat(indices).numpy(), torch.cat(scores).numpy()


def compute(root, device):
    import pandas as pd
    data = root / "data/processed/robust_v2"
    train, val = [pd.read_csv(data / f"{s}.csv", keep_default_na=False)
                  for s in ("train", "val")]
    texts = train.clean_text.tolist()+val.clean_text.tolist()
    vectors, lengths = encode(texts, root, device)
    index, cosine = nearest(vectors[:len(train)], vectors[len(train):], device)
    out = root / "outputs/robustness"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"row_index": val.index, "train_index": index, "cosine": cosine,
                       "val_label": val.label, "train_label": train.label.to_numpy()[index],
                       "val_text": val.clean_text, "train_text": train.clean_text.to_numpy()[index]})
    df.to_csv(out/"nearest.csv", index=False, encoding="utf-8-sig")
    print("max tokens", lengths.max(), "pairs", len(train)*len(val), df.cosine.describe())


if __name__ == "__main__":
    compute(Path(__file__).resolve().parents[2], torch.device("cuda" if torch.cuda.is_available() else "cpu"))
