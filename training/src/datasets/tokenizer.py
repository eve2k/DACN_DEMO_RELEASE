from hashlib import sha1
from pathlib import Path

# Git blob IDs published by vinai/phobert-base-v2.
BLOBS = {"vocab.txt": "0dbdec11459dd9d1f6e985bf6c58dbcf6adaeabd",
         "bpe.codes": "b9a70c1a314ef0c6d97dffd98b34a1c60b988a6e"}
PUBLIC_REPO = "wonrax/phobert-base-vietnamese-sentiment"
REVISION = "9076a5896971b5d551588fe8a51c722c89731d36"


def load_tokenizer(directory):
    from huggingface_hub import hf_hub_download
    from transformers import PhobertTokenizer

    directory = Path(directory)
    for name, expected in BLOBS.items():
        path = directory / name
        if not path.exists():
            hf_hub_download(PUBLIC_REPO, name, revision=REVISION, local_dir=directory)
        data = path.read_bytes()
        header = f"blob {len(data)}\0".encode()
        if sha1(header + data).hexdigest() != expected:
            raise ValueError(f"Unexpected PhoBERT asset: {path}")
    return PhobertTokenizer(vocab_file=str(directory / "vocab.txt"),
                            merges_file=str(directory / "bpe.codes"), model_max_length=256)
