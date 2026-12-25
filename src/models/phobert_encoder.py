from hashlib import file_digest, sha1
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModel


def verified_backbone(directory):
    """Check both files against VinAI revision 5fa53c5412ff8eaa68ac485d9ed891a35441e83d."""
    from huggingface_hub import hf_hub_download

    for name in ("config.json", "pytorch_model.bin"):
        if not (directory / name).is_file():
            hf_hub_download("minhtt/phobert-base-v2", name, local_dir=directory,
                            revision="108d4528059282d0c1204d04facae424b36a84ba")
    config = (directory / "config.json").read_bytes()
    blob = sha1(f"blob {len(config)}\0".encode() + config).hexdigest()
    with (directory / "pytorch_model.bin").open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if (blob != "e800588c3293ac52317fecd3cec98e36cdfcfae8" or
            digest != "7ba09eb4c244a5b3a49ad76d52d129ac085b61f5c6287de7f99508b02be589f9"):
        raise ValueError(f"PhoBERT-base-v2 integrity check failed in {directory}")
    return directory


class PhoBERTEncoder(nn.Module):
    def __init__(self, backbone, freeze_phobert=False):
        super().__init__()
        self.model = AutoModel.from_pretrained(
            str(backbone), add_pooling_layer=False, weights_only=True
        ) if isinstance(backbone, (str, Path)) else backbone
        self.hidden_size = self.model.config.hidden_size
        self.frozen = freeze_phobert
        if self.frozen:
            self.model.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.model.eval()  # disable encoder dropout while training the heads
        return self

    def forward(self, input_ids, attention_mask):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            return self.model(input_ids=input_ids, attention_mask=attention_mask,
                              return_dict=True).last_hidden_state  # [B,L,768]
