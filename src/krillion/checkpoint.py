"""Atomic training checkpoints, and the settings record that guards resuming."""

import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np

CHECKPOINT_FILE = "state.safetensors"
SETTINGS_FILE = "settings.json"


def write_atomic(path: Path, content: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    tmp.replace(path)


def check_settings(directory: Path, settings: dict) -> None:
    """Record the settings of a new run, or raise ValueError if they differ from its record.

    A directory that has files but no record is from before records existed. It is accepted
    unchecked, and gets no record because its real settings are unknown.
    """
    path = directory / SETTINGS_FILE
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        changed = [
            f"{key}: {saved.get(key)!r} -> {settings.get(key)!r}"
            for key in sorted(saved.keys() | settings.keys())
            if saved.get(key) != settings.get(key)
        ]
        if changed:
            raise ValueError(f"{directory} was made with other settings: {', '.join(changed)}")
    elif directory.exists() and any(directory.iterdir()):
        print(f"{directory} has no {SETTINGS_FILE}: its settings were not checked", flush=True)
    else:
        directory.mkdir(parents=True, exist_ok=True)
        write_atomic(path, json.dumps(settings, indent=1) + "\n")


def save_checkpoint(
    directory: Path | str, step: int, adapter: dict, opt_state: dict, rng: dict
) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / CHECKPOINT_FILE
    tmp = directory / "state.tmp.safetensors"
    tensors = {}

    def encode(value):
        key = str(len(tensors))
        if isinstance(value, mx.array):
            tensors[key] = value
            return {"mlx_array": key}
        if isinstance(value, np.ndarray):
            return {"numpy_array": value.tolist(), "dtype": value.dtype.str}
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"cannot checkpoint {type(value).__name__}")

    state = json.dumps([step, adapter, opt_state, rng], default=encode)
    mx.save_safetensors(str(tmp), tensors, metadata={"state": state})
    with tmp.open("rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_checkpoint(directory: Path | str) -> tuple[int, dict, dict, dict]:
    tensors, metadata = mx.load(str(Path(directory) / CHECKPOINT_FILE), return_metadata=True)

    def decode(value):
        if "mlx_array" in value:
            return tensors[value["mlx_array"]]
        if "numpy_array" in value:
            return np.array(value["numpy_array"], dtype=value["dtype"])
        return value

    step, adapter, opt_state, rng = json.loads(metadata["state"], object_hook=decode)
    return step, adapter, opt_state, rng


def restore_mlx_rng(key: mx.array) -> None:
    """Restore a saved mx.random.state[0], whose two words form the seed."""
    high, low = key.tolist()
    mx.random.seed((high << 32) | low)
