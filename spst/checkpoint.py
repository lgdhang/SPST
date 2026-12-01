"""Shared checkpoint loading with variant and final-iteration validation."""

import json
from pathlib import Path

import torch


def read_config(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_checkpoint(path, model, optimizer, iteration, config):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 2,
        "iteration": iteration,
        "variant": model.variant,
        "config": config,
        "learnable_state": model.learnable_state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
    }
    torch.save(payload, path)


def load_checkpoint(path, model, config, require_final=True):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint.get("format_version") != 2:
        raise ValueError("Exploratory checkpoints are incompatible with the corrected architecture")
    if checkpoint["variant"] != model.variant:
        raise ValueError(f"Checkpoint variant {checkpoint['variant']} does not match model {model.variant}")
    expected_iteration = config["final_checkpoint_iteration"]
    if require_final and checkpoint["iteration"] != expected_iteration:
        raise ValueError(
            f"Expected the final iteration {expected_iteration}, got {checkpoint['iteration']}; "
            "do not use exploratory checkpoints for paper tables"
        )
    for key in ("dgsa", "fusion", "decoder", "content_layers", "style_layers", "lambda_d"):
        if checkpoint["config"].get(key) != config.get(key):
            raise ValueError(f"Architecture/loss setting differs for {key}")
    model.load_learnable_state_dict(checkpoint["learnable_state"])
    return checkpoint
