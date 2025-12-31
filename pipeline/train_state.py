import json
from pathlib import Path
from typing import Optional

from pipeline.train_types import TrainConfig


def _state_dir() -> Path:
    root = Path(__file__).resolve().parents[1] / "_system" / "train_state"
    root.mkdir(parents=True, exist_ok=True)
    return root


def state_path_for(run_id: str) -> Path:
    return _state_dir() / f"{run_id}.json"


def write_train_state(config: TrainConfig, *, epoch: Optional[int], step: Optional[int]) -> Path:
    path = Path(config.state_path) if config.state_path else state_path_for(config.run_id)
    payload = {
        "run_id": config.run_id,
        "epoch": epoch,
        "step": step,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_train_state(run_id: str, path: Optional[str] = None) -> Optional[dict]:
    target = Path(path) if path else state_path_for(run_id)
    if not target.exists():
        return None
    try:
        return json.loads(target.read_text(encoding="utf-8"))
    except Exception:
        return None
