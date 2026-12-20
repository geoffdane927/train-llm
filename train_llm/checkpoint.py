from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import torch

from .model import TinyGPT


def checkpoint_path(run_dir: Path) -> Path:
    return run_dir / "latest.pt"


def save_checkpoint(
    run_dir: Path,
    model: TinyGPT,
    optimizer: torch.optim.Optimizer,
    step: int,
    loss: float | None,
) -> Path:
    """Write to a temporary file, then atomically publish the complete checkpoint."""
    run_dir.mkdir(parents=True, exist_ok=True)
    destination = checkpoint_path(run_dir)
    temporary = destination.with_name(destination.name + ".tmp")
    payload = {
        "format_version": 1,
        "model_config": model.config,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": int(step),
        "loss": None if loss is None else float(loss),
        "saved_at": time.time(),
    }
    torch.save(payload, temporary)
    os.replace(temporary, destination)
    return destination


def read_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"No saved model found at {path}. Run 'python main.py train' first."
        )
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        # Compatibility with PyTorch versions before the weights_only argument.
        return torch.load(path, map_location=device)


def load_model(path: Path, device: torch.device) -> tuple[TinyGPT, dict[str, Any]]:
    checkpoint = read_checkpoint(path, device)
    config = checkpoint.get("model_config")
    state = checkpoint.get("model_state_dict")
    if not isinstance(config, dict) or not isinstance(state, dict):
        raise RuntimeError(f"{path} is not a valid TrainLLM checkpoint.")

    model = TinyGPT(**config).to(device)
    model.load_state_dict(state)
    model.eval()
    return model, checkpoint
