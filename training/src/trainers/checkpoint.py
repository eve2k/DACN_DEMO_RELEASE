import json
import os
from pathlib import Path

import torch


def checkpoint_root(root, settings):
    raw = settings["checkpoint"]
    if raw.startswith("/content/drive/"):
        mount = Path("/content/drive")
        if not os.path.ismount(mount) or not (mount / "MyDrive").is_dir():
            raise RuntimeError("Mount Google Drive at /content/drive before training.")
    path = root / raw
    if settings["fast_dev_run"]:
        path = path.parent / "fast_dev" / path.name
    return path.parent


def checkpoint_path(root, settings, variant="M6"):
    directory = checkpoint_root(root, settings)
    if variant != "M6" or settings.get("variant_subdirs"):
        directory = directory / variant
    return directory / Path(settings["checkpoint"]).name


def save_atomic(path, data):
    """Replace a complete artifact only after its temporary sibling is closed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as stream:
        if path.suffix == ".json":
            stream.write(json.dumps(data, indent=2, allow_nan=False).encode())
        else:
            torch.save(data, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)


def save_epoch(path, trainer, improved):
    state = {"epoch": len(trainer.history), "model": trainer.model.state_dict(),
             "best_macro_f1": trainer.best, "config": trainer.config}
    # 10.3 ghi last trước để có thể dựng lại best nếu Drive ngắt giữa hai lần ghi.
    last_first = trainer.config.get("intro_light", False)
    if improved and not last_first:
        save_atomic(path.with_name("best_model.pt"), state)
    save_atomic(path, dict(state, optimizer=trainer.optimizer.state_dict(),
                           scheduler=trainer.scheduler.state_dict(), scaler=trainer.scaler.state_dict(),
                           global_step=trainer.steps, history=trainer.history,
                           rng=torch.get_rng_state(),
                           cuda_rng=torch.cuda.get_rng_state() if trainer.cuda else None))
    if improved and last_first:
        save_atomic(path.with_name("best_model.pt"), state)
    save_atomic(path.with_name("history.json"), trainer.history)


def restore(path, trainer):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["config"] != trainer.config:
        raise ValueError("Checkpoint configuration mismatch. Use a separate checkpoint directory.")
    if trainer.config.get("intro_light"):
        best = path.with_name("best_model.pt")
        history = path.with_name("history.json")
        winner = max(state["history"], key=lambda row: row["validation"]["macro_f1"])
        if winner["epoch"] == state["epoch"]:
            if (not best.exists() or not history.exists()
                    or json.loads(history.read_text(encoding="utf8")) != state["history"]):
                save_atomic(best, {k: state[k] for k in ("epoch", "model", "best_macro_f1", "config")})
        elif not best.exists():
            raise RuntimeError("Thiếu best_model.pt của epoch trước, cần khôi phục bản sao")
    trainer.model.load_state_dict(state["model"])
    trainer.optimizer.load_state_dict(state["optimizer"])
    trainer.scheduler.load_state_dict(state["scheduler"])
    trainer.scaler.load_state_dict(state["scaler"])
    trainer.steps = state["global_step"]
    trainer.history = state["history"]
    trainer.best = state["best_macro_f1"]
    torch.set_rng_state(state["rng"])
    if trainer.cuda and state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"])
    return state["epoch"]
