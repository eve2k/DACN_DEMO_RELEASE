"""Đóng gói train/val, đối chứng 10.3 và mã chạy Colab. Ghim SHA-256 vào notebook."""
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.datasets.intro_light import FILES, read, sha256, verify_protocol
from src.eval.light_report import report

NOTEBOOK = ROOT / "notebooks/03_Colab_Light_103.ipynb"
BUNDLE = ROOT / "outputs/colab/DACN_Light_103.zip"
CONFIG = ROOT / "configs/colab_t4_light.yaml"


def build(expanded=False):
    notebook, bundle, config = NOTEBOOK, BUNDLE, CONFIG
    if expanded:
        notebook = ROOT / "notebooks/04_Colab_Expanded_104.ipynb"
        bundle = ROOT / "outputs/colab/DACN_Expanded_104.zip"
        config = ROOT / "configs/colab_t4_expanded.yaml"
    cfg = yaml.safe_load(config.read_text(encoding="utf8"))
    verify_protocol(ROOT, cfg)
    data = ROOT / cfg["processed_dir"]
    report(data, ROOT / "outputs" / data.name / "reference" if expanded else ROOT / "outputs/intro_light_103/reference")
    files = [config, ROOT / "requirements-colab.txt", data / "manifest.json"]
    files.extend(data / name for name in FILES)
    if expanded:
        files.extend(data / name for name in ("train_changes.csv", "val_changes.csv", "train_overlap.csv"))
    files.extend(sorted((ROOT / "src").rglob("*.py")))
    files.extend(ROOT / "scripts" / name for name in
                 ("train.py", "study.py", "evaluate.py", "sanity_check.py"))
    bundle.parent.mkdir(parents=True, exist_ok=True)
    temp = bundle.with_suffix(".zip.tmp")
    with ZipFile(temp, "w") as archive:
        for path in files:
            # Mốc thời gian cố định để cùng nội dung tạo cùng mã băm.
            info = ZipInfo(path.relative_to(ROOT).as_posix())
            archive.writestr(info, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=5)
    with ZipFile(temp) as archive:
        if archive.testzip() is not None:
            raise ValueError("Lỗi kiểm tra CRC của ZIP")
    digest = sha256(temp)
    nb = read(notebook)
    setup = next(c for c in nb["cells"] if c["id"] == "setup")
    lines = setup["source"]
    index, = [i for i, line in enumerate(lines) if line.startswith("BUNDLE_SHA256 = ")]
    lines[index] = f'BUNDLE_SHA256 = "{digest}"\n'
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), cell["id"], "exec")
    temp.replace(bundle)
    notebook.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf8")
    print(bundle, bundle.stat().st_size, digest)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--expanded", action="store_true")
    build(parser.parse_args().expanded)
