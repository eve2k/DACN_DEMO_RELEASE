"""Create a compact archive of the training sources and Robust V2, without checkpoints."""
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/02_Colab_Training.ipynb"
BUNDLE = ROOT / "outputs/colab/DACN_Robust_V2.zip"


def build():
    data = ROOT / "data/processed/robust_v2"
    files = [ROOT / "configs/colab_t4_robust.yaml", ROOT / "requirements.txt",
             ROOT / "requirements-colab.txt", ROOT / "README.md"]
    files.extend(data / name for name in ("train.csv", "val.csv", "test.csv", "audit.json",
                                         "tokenizer/bpe.codes", "tokenizer/vocab.txt"))
    files.extend(sorted((ROOT / "src").rglob("*.py")))
    files.extend(ROOT / "scripts" / name for name in
                 ("train.py", "study.py", "evaluate.py", "sanity_check.py"))
    BUNDLE.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(BUNDLE, "w", compression=ZIP_DEFLATED, compresslevel=5) as output:
        for path in files:
            output.write(path, path.relative_to(ROOT).as_posix())
    with ZipFile(BUNDLE) as check:
        if check.testzip() is not None:
            raise ValueError("Archive verification failed")
    with BUNDLE.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    nb = json.loads(NOTEBOOK.read_text(encoding="utf8"))
    header = next(cell for cell in nb["cells"] if cell["id"] == "setup")
    header["source"] = [f'BUNDLE_SHA256 = "{digest}"\n' if line.startswith("BUNDLE_SHA256 = ")
                        else line for line in header["source"]]
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
    print(BUNDLE, BUNDLE.stat().st_size, digest)


if __name__ == "__main__":
    build()
