"""Configuration normalization shared by the three RhoDesign wrappers."""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional


def _flatten_file_config(file_config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not file_config:
        return {}
    flat = {
        key: copy.deepcopy(value)
        for key, value in file_config.items()
        if not isinstance(value, dict)
    }
    if "model_args" in file_config:
        flat["model_args"] = copy.deepcopy(file_config["model_args"])
    model = file_config.get("model") or {}
    inference = file_config.get("inference") or {}
    if "checkpoint" in model:
        flat["model_checkpoint"] = model["checkpoint"]
    if "args" in model:
        flat["model_args"] = copy.deepcopy(model["args"])
    for key in ("device", "temperature", "random_seed", "max_sequence_length"):
        if key in inference:
            flat[key] = inference[key]
    batch = file_config.get("batch_processing") or {}
    if "max_files" in batch:
        flat["max_files"] = batch["max_files"]
    return flat


def build_effective_config(
    *,
    defaults: Dict[str, Any],
    file_config: Optional[Dict[str, Any]] = None,
    explicit_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Apply defaults -> file values -> explicitly supplied overrides."""
    effective = copy.deepcopy(defaults)
    effective.update(_flatten_file_config(file_config))
    effective.update(
        {
            key: copy.deepcopy(value)
            for key, value in (explicit_overrides or {}).items()
            if value is not None
        }
    )
    return effective
