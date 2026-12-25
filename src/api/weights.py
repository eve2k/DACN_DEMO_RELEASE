"""Khởi tạo kiến trúc từ cấu hình cục bộ và nạp đầy đủ trọng số đã tinh chỉnh."""
import torch
from transformers import AutoConfig, AutoModel
from src.models.hybrid_model import HybridModel


def load_model(path, variant, cfg):
    state = torch.load(path, map_location="cpu", weights_only=True)
    saved = state["config"]
    if saved.get("filter_version") != cfg["filter_version"]:
        raise ValueError("Sai phiên bản tiền xử lý")
    if saved["processed_dir"] != cfg["processed_dir"]:
        raise ValueError("Checkpoint and evaluation dataset versions differ")
    spec = saved["model"].copy()
    if spec.get("variant", "M6") != variant:
        raise ValueError(f"Wrong checkpoint for {variant}: {path}")
    for key in ("max_length", "fast_dev_run"):
        if saved["training"][key] != cfg["training"][key]:
            raise ValueError(f"Checkpoint mismatch: {key}")
    if spec["backbone"] == "vinai/phobert-base-v2":
        spec["backbone"] = AutoModel.from_config(
            AutoConfig.from_pretrained(path.parent, local_files_only=True), add_pooling_layer=False
        )
    model = HybridModel(**spec, freeze_phobert=True)
    model.load_state_dict(state["model"], strict=True)
    return model.eval(), state["epoch"], saved


