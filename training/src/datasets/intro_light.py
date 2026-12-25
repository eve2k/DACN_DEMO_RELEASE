"""Giai đoạn 10.3 · khóa văn bản, ánh xạ dòng và kiểm tra dữ liệu."""
import hashlib
import json

import pandas as pd

MODELS = ("M2", "M6")
FILES = ("train.csv", "val.csv", "tokenizer/bpe.codes", "tokenizer/vocab.txt",
         "train_map.csv", "val_map.csv", "reference.csv", "statistics.csv", "audit.json")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def csv(path):
    return pd.read_csv(path, keep_default_na=False)


def keys(column):
    return column.str.normalize("NFC").str.casefold().map(
        lambda s: hashlib.sha256(s.encode("utf8")).hexdigest())


def mapping(frame, split, changed):
    """Đại diện đầu tiên theo thứ tự Robust V2, độc lập với nhãn và dự đoán."""
    if split not in ("train", "val") or not frame.index.equals(pd.RangeIndex(len(frame))):
        raise ValueError("Sai tập hoặc thứ tự chỉ mục")
    result = frame[["group_id", "label"]].copy()
    result.insert(0, "row_index", frame.index)
    result.insert(0, "split", split)
    result["changed"] = changed
    for field in ("clean_text", "segmented_text"):
        key = keys(frame[field])
        if (frame.label.groupby(key).nunique() > 1).any():
            raise ValueError(f"Xung đột nhãn {split}/{field}")
        if field == "clean_text":
            result["text_key"] = key
        elif (key.factorize()[0] != result.text_key.factorize()[0]).any():
            raise ValueError("Khác phân hoạch trước và sau tách từ")
    groups = result.groupby("text_key", sort=False)
    result["first_row"] = groups.row_index.transform("first")
    result["multiplicity"] = groups.row_index.transform("size")
    result["representative"] = result.row_index.eq(result.first_row)
    result["output_row"] = groups.ngroup() if split == "train" else frame.index
    return result


def leakage(train, val):
    from src.eval.intro_audit import cross_matches

    hits = cross_matches(train, val)
    hits["group_id"] = set(val.index[val.group_id.isin(train.group_id)])
    for field in ("clean_text", "segmented_text"):
        left, right = keys(train[field]), keys(val[field])
        hits[field] = set(val.index[right.isin(left)])
        if hits[field]:
            labels = pd.concat([train.label, val.label], ignore_index=True)
            grouped = labels.groupby(pd.concat([left, right], ignore_index=True))
            if grouped.nunique().gt(1).any():
                raise ValueError(f"Xung đột nhãn train/val trên {field}")
    counts = {kind: len(ids) for kind, ids in hits.items()}
    if any(counts.values()):
        raise ValueError(f"Rò rỉ train/val sau lọc nhẹ {counts}")
    return counts


def verify_files(directory):
    manifest = read(directory / "manifest.json")
    if manifest["sha256"] != {name: sha256(directory / name) for name in FILES}:
        raise ValueError("Dữ liệu 10.3 khác manifest")
    if any(read(directory / "audit.json")["after"]["train_val"].values()):
        raise ValueError("Rò rỉ train/val")
    return manifest


def verify_protocol(root, cfg):
    directory = root / cfg["processed_dir"]
    manifest = verify_files(directory)
    from src.datasets.intro_expanded import EXPANDED

    profile = cfg.get("filter_version")
    if profile not in (None, EXPANDED) or profile != manifest.get("filter_version"):
        raise ValueError("Phiên bản lọc khác manifest")
    name = "robust_v2_expanded_104" if profile else "robust_v2_light_103"
    baseline = manifest["official"]["config"]
    t = cfg["training"]
    if (cfg["seed"] != 42 or cfg["model"] != baseline["model"] or not t["variant_subdirs"]
            or not t["auto_resume"] or not t["fp16"]
            or cfg["processed_dir"] != f"data/processed/{name}"
            or name not in t["checkpoint"].split("/")
            or name not in cfg["evaluation_dir"].split("/")):
        raise ValueError("Sai cấu hình 10.3 hoặc thư mục chưa tách biệt")
    if not t["fast_dev_run"] and any(t[k] != value for k, value in baseline["training"].items()
                                    if k != "checkpoint"):
        raise ValueError("Thông số huấn luyện khác đối chứng chính thức")
    return sha256(directory / "manifest.json")


def aligned(frame, table):
    if (table.row_index.tolist() != list(range(len(frame)))
            or not all(frame[col].equals(table[col]) for col in ("group_id", "label"))
            or ("text" in table and not frame.text.equals(table.text))):
        raise ValueError("Sai thứ tự, văn bản, nhóm hoặc nhãn validation")


def predictions(frame, table, metrics, model):
    from src.eval.metrics import classification_metrics

    aligned(frame, table)
    if (metrics["seed"] != 42 or metrics["split"] != "val" or metrics["variant"] != model
            or metrics["training"] != "full_epochs" or metrics["max_length"] != 192
            or not metrics["fp16"] or metrics["freeze_phobert"]
            or not table.p_real.between(0, 1).all() or not table.p_fake.between(0, 1).all()
            or not table.predicted.eq(table.p_real.gt(.5).astype(int)).all()
            or not table.predicted.eq(table.p_real.gt(table.p_fake).astype(int)).all()
            or not (table.p_fake + table.p_real - 1).abs().lt(1e-5).all()):
        raise ValueError(f"Sai giao thức hoặc dự đoán {model}")
    scores = classification_metrics(table.label, table.predicted)
    if scores["confusion_matrix"] != metrics["confusion_matrix"] or any(
            abs(scores[k] - metrics[k]) > 1e-10 for k in
            ("samples", "macro_f1", "accuracy", "weighted_f1", "macro_precision", "macro_recall")):
        raise ValueError(f"Chỉ số không khớp dự đoán {model}")
    return table.p_real
