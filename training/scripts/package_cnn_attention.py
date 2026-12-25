"""Đóng gói dữ liệu sau lọc và kết quả PhoBERT để so sánh trên Colab."""
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.datasets.intro_light import FILES, predictions, sha256, verify_protocol


def build():
    config = "configs/colab_t4_expanded.yaml"
    cfg = yaml.safe_load((ROOT / config).read_text(encoding="utf8"))
    verify_protocol(ROOT, cfg)
    data = ROOT / cfg["processed_dir"]
    official = ROOT / "DACN_Official_Results/evaluation" / data.name / "full/val/M2"
    val = pd.read_csv(data / "val.csv", keep_default_na=False)
    metrics = json.loads((official / "metrics.json").read_text(encoding="utf8"))
    predictions(val, pd.read_csv(official / "predictions.csv", keep_default_na=False), metrics, "M2")
    archive = ROOT / "outputs/colab/PhoBERT_CNN_Attention.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    files = [ROOT / config, ROOT / "requirements-colab.txt", ROOT / "scripts/train.py",
             ROOT / "scripts/evaluate.py", *sorted((ROOT / "src").rglob("*.py"))]
    files.extend(data / name for name in (*FILES, "manifest.json"))
    with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=5) as z:
        for path in files:
            z.write(path, path.relative_to(ROOT).as_posix())
        for name in ("metrics.json", "predictions.csv"):
            z.write(official / name, "baseline/" + name)
    with ZipFile(archive) as z:
        if z.testzip():
            raise ValueError("Lỗi đọc gói dữ liệu")
    notebook = ROOT / "notebooks/05_Colab_PhoBERT_CNN_Attention.ipynb"
    nb = json.loads(notebook.read_text(encoding="utf8"))
    digest = sha256(archive)
    for cell in nb["cells"]:
        if cell["id"] == "setup":
            cell["source"] = [f'BUNDLE_SHA256 = "{digest}"\n' if line.startswith("BUNDLE_SHA256 = ")
                              else line for line in cell["source"]]
    notebook.write_text(json.dumps(nb, ensure_ascii=False, indent=1)+"\n", encoding="utf8")
    print(archive, archive.stat().st_size, digest)


if __name__ == "__main__":
    build()

