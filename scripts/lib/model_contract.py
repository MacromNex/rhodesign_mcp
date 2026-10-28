"""Pinned RhoDesign model arguments and device/result contracts."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


class ModelArgs:
    """Arguments matching ml4bio/RhoDesign@70b34f2 inference constructors."""

    def __init__(self) -> None:
        self.local_rank = -1
        self.device_id = [0]
        self.epochs = 100
        self.lr = 1e-5
        self.batch_size = 1
        self.encoder_embed_dim = 512
        self.decoder_embed_dim = 512
        self.dropout = 0.1
        self.gvp_top_k_neighbors = 15
        self.gvp_node_hidden_dim_vector = 256
        self.gvp_node_hidden_dim_scalar = 512
        self.gvp_edge_hidden_dim_scalar = 32
        self.gvp_edge_hidden_dim_vector = 1
        self.gvp_num_encoder_layers = 3
        self.gvp_dropout = 0.1
        self.encoder_layers = 3
        self.encoder_attention_heads = 4
        self.attention_dropout = 0.1
        self.encoder_ffn_embed_dim = 512
        self.decoder_layers = 3
        self.decoder_attention_heads = 4
        self.decoder_ffn_embed_dim = 512
        self.activation_fn = "gelu"
        self.activation_dropout = 0.0
        self.max_positions = 1024
        self.embed_scale = None
        self.encoder_normalize_before = False
        self.no_encoder_attn = False
        self.encoder_learned_pos = False


def resolve_cuda_device(
    device_id: int,
    *,
    cuda_available: bool,
    device_count: int,
) -> str:
    """Return an explicit CUDA device or reject the unsupported CPU path."""
    if device_id < 0:
        raise ValueError(
            "RhoDesign CPU inference is not supported by the pinned upstream "
            "sample() implementation; pass --device 0 or another CUDA device."
        )
    if not cuda_available:
        raise ValueError("CUDA is required by RhoDesign but torch.cuda is unavailable")
    if device_id >= device_count:
        raise ValueError(
            f"CUDA device {device_id} is unavailable; detected {device_count} device(s)"
        )
    return f"cuda:{device_id}"


def upstream_source_path(project_root: Path) -> Path:
    """Resolve the pinned upstream source without relying on the caller's cwd."""
    configured = os.environ.get("RHO_DESIGN_REPO")
    if configured:
        root = Path(configured)
        return root / "src" if (root / "src").is_dir() else root
    return project_root / "repo" / "RhoDesign" / "src"


def run_model_sample(
    model: Any,
    coords: Any,
    device_id: int,
    *,
    ss_contact_map: Any = None,
    temperature: float = 1.0,
) -> str:
    """Call the pinned upstream sample() API and validate its sequence return."""
    if ss_contact_map is None:
        sequence = model.sample(coords, device_id, temperature=temperature)
    else:
        sequence = model.sample(
            coords,
            ss_contact_map,
            device_id,
            temperature=temperature,
        )
    if not isinstance(sequence, str) or not sequence:
        raise ValueError("RhoDesign sample() returned an empty or non-string sequence")
    invalid = sorted(set(sequence) - set("ACGU"))
    if invalid:
        raise ValueError(f"RhoDesign returned invalid RNA symbols: {invalid}")
    return sequence


def load_checkpoint(model: Any, checkpoint_path: Any, device: Any) -> None:
    """Load a state dict with restricted unpickling when supported by torch."""
    import torch

    if not hasattr(torch, "__version__") or torch.__version__ < "2.0":
        raise RuntimeError(
            "Safe checkpoint loading requires torch>=2.0 with weights_only=True; "
            "refusing arbitrary pickle deserialization on this runtime"
        )
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
