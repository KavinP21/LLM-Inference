"""Export a Recurrent-Depth (850M-Looped) safetensors or .pt checkpoint to Instinct v4 .engine."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .format import ModelConfig, write_engine, write_manifest


def _to_bf16_u16(tensor: torch.Tensor) -> np.ndarray:
    """Convert any PyTorch tensor to contiguous raw BF16 bits stored as little-endian uint16."""
    bf16 = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    return bf16.view(torch.uint16).numpy().astype("<u2", copy=False)


def _load_source(source: str) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Load config + state_dict from a local .safetensors/.pt, local directory, or HF repo_id."""
    path = Path(source)
    if path.is_dir():
        st_path = path / "model.safetensors"
        cfg_path = path / "config.json"
        if not st_path.is_file() or not cfg_path.is_file():
            raise FileNotFoundError(
                f"Directory {path} must contain model.safetensors and config.json"
            )
        from safetensors.torch import load_file

        return json.loads(cfg_path.read_text()), load_file(str(st_path), device="cpu")

    if path.is_file() and path.suffix == ".safetensors":
        from safetensors import safe_open
        from safetensors.torch import load_file

        cfg_path = path.parent / "config.json"
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text())
        else:
            with safe_open(str(path), framework="pt", device="cpu") as f:
                raw_meta = f.metadata() or {}
            cfg = {
                k: json.loads(v) if k != "format" else v for k, v in raw_meta.items()
            }
        return cfg, load_file(str(path), device="cpu")

    if path.is_file():
        saved = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
        mcfg = saved.get("model_config") or saved["config"]["model"]
        enh = saved.get("enhancements") or {}
        cfg = {
            "vocab_size": int(mcfg["vocab_size"]),
            "hidden_size": int(mcfg["d_model"]),
            "intermediate_size": int(mcfg["d_ff"]),
            "num_attention_heads": int(mcfg["n_heads"]),
            "num_key_value_heads": int(mcfg["n_kv_heads"]),
            "prelude_layers": int(mcfg["prelude_layers"]),
            "core_layers": int(mcfg["core_layers"]),
            "coda_layers": int(mcfg["coda_layers"]),
            "default_recurrence": int(mcfg.get("mean_recurrence", 8)),
            "max_position_embeddings": int(saved.get("supported_context", 8192)),
            "original_max_position_embeddings": int(mcfg.get("block_size", 2048)),
            "rope_theta": float(mcfg.get("rope_base", 50000.0)),
            "rope_factor": float(saved.get("rope_factor", 4.0)),
            "rms_norm_eps": float(mcfg.get("norm_eps", 1e-6)),
            "qk_bias": bool(mcfg.get("qk_bias", True)),
            "tie_word_embeddings": bool(mcfg.get("tie_embeddings", True)),
            "embedding_scale": bool(mcfg.get("embedding_scale", True)),
            "loop_adapters": enh.get("loop_adapters"),
            "halting_gate": bool(enh.get("halting_gate", False)),
            "kv_share_interval": int(enh.get("kv_share_interval", 1)),
            "eos_token_id": 2,
        }
        return cfg, saved["model"]

    # Treat as Hugging Face repo_id (e.g., kavin251/850M-Looped)
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    cfg_file = hf_hub_download(repo_id=source, filename="config.json")
    st_file = hf_hub_download(repo_id=source, filename="model.safetensors")
    return json.loads(Path(cfg_file).read_text()), load_file(st_file, device="cpu")


def export_looped_engine(source: str, output_path: Path) -> dict[str, Any]:
    """Convert an 850M-Looped checkpoint into a checksummed Instinct v4 BF16 .engine file."""
    cfg, state = _load_source(source)

    # Support both HF config.json keys and nested model_config keys.
    mcfg = cfg.get("model_config") if isinstance(cfg.get("model_config"), dict) else cfg
    enh = cfg.get("enhancements") if isinstance(cfg.get("enhancements"), dict) else {}

    vocab_size = int(mcfg.get("vocab_size", 49152))
    hidden_size = int(mcfg.get("hidden_size", mcfg.get("d_model", 2816)))
    intermediate_size = int(mcfg.get("intermediate_size", mcfg.get("d_ff", 7936)))
    num_heads = int(mcfg.get("num_attention_heads", mcfg.get("n_heads", 44)))
    num_kv_heads = int(mcfg.get("num_key_value_heads", mcfg.get("n_kv_heads", 11)))
    prelude_layers = int(mcfg.get("prelude_layers", 2))
    core_layers = int(mcfg.get("core_layers", 4))
    coda_layers = int(mcfg.get("coda_layers", 2))
    default_recurrence = int(
        cfg.get("default_recurrence", mcfg.get("mean_recurrence", 8))
    )
    max_pos = int(
        cfg.get("max_position_embeddings", cfg.get("supported_context", 8192))
    )
    orig_max_pos = int(
        cfg.get("original_max_position_embeddings", mcfg.get("block_size", 2048))
    )
    rope_theta = float(cfg.get("rope_theta", mcfg.get("rope_base", 50000.0)))
    rope_factor = float(
        cfg.get("rope_factor", max(1.0, max_pos / max(1, orig_max_pos)))
    )
    if max_pos > orig_max_pos and rope_factor <= 1.0:
        rope_factor = float(max_pos) / float(orig_max_pos)
    rms_norm_eps = float(cfg.get("rms_norm_eps", mcfg.get("norm_eps", 1e-6)))
    qk_bias = bool(cfg.get("qk_bias", mcfg.get("qk_bias", True)))
    tie_emb = bool(cfg.get("tie_word_embeddings", mcfg.get("tie_embeddings", True)))
    use_emb_scale = bool(cfg.get("embedding_scale", mcfg.get("embedding_scale", True)))

    loop_adapters = cfg.get("loop_adapters") or enh.get("loop_adapters")
    lora_max_loops = int(loop_adapters["max_loops"]) if loop_adapters else 0
    lora_rank = int(loop_adapters["rank"]) if loop_adapters else 0
    lora_alpha = float(loop_adapters.get("alpha", 32.0)) if loop_adapters else 32.0
    has_halting_gate = bool(
        cfg.get(
            "halting_gate", enh.get("halting_gate", "halting_gate.proj.weight" in state)
        )
    )
    kv_share_interval = int(
        cfg.get("kv_share_interval", enh.get("kv_share_interval", 1))
    )
    eos = cfg.get("eos_token_id", 2)
    if isinstance(eos, (list, tuple)):
        eos = eos[0]

    config = ModelConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=prelude_layers + core_layers + coda_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        max_position_embeddings=max_pos,
        eos_token_id=int(eos),
        rope_theta=rope_theta,
        rms_norm_eps=rms_norm_eps,
        model_type="recurrent_depth",
        head_dim=hidden_size // num_heads,
        activation="silu",
        rope_local_theta=rope_theta,
        query_pre_attn_scalar=float(hidden_size // num_heads),
        embedding_scale=math.sqrt(hidden_size) if use_emb_scale else 1.0,
        prelude_layers=prelude_layers,
        core_layers=core_layers,
        coda_layers=coda_layers,
        default_recurrence=default_recurrence,
        original_max_position_embeddings=orig_max_pos,
        kv_share_interval=kv_share_interval,
        lora_max_loops=lora_max_loops,
        lora_rank=lora_rank,
        rope_factor=rope_factor,
        lora_alpha=lora_alpha,
        has_halting_gate=has_halting_gate,
        qk_bias=qk_bias,
        tie_word_embeddings=tie_emb,
    )

    tensors: dict[str, np.ndarray] = {}
    aliases: dict[str, str] = {}

    for key, val in state.items():
        if key == "adapter.weight":
            # Split [d, 2*d] column-wise into contiguous [d, d] W_s and [d, d] W_h (zero extra bytes).
            w_s, w_h = val.split(hidden_size, dim=1)
            tensors["adapter.weight_s"] = _to_bf16_u16(w_s)
            tensors["adapter.weight_h"] = _to_bf16_u16(w_h)
            continue
        if key.startswith("loop_adapters.adapter_loras.") and key.endswith(".A"):
            prefix = key[:-2]
            a_s, a_h = val.split(hidden_size, dim=1)
            tensors[f"{prefix}.A_s"] = _to_bf16_u16(a_s)
            tensors[f"{prefix}.A_h"] = _to_bf16_u16(a_h)
            continue
        if key == "lm_head.weight" and tie_emb:
            continue
        tensors[key] = _to_bf16_u16(val)

    if tie_emb:
        tensors["lm_head.weight"] = tensors["embedding.weight"]
        aliases["lm_head.weight"] = "embedding.weight"

    result = write_engine(output_path, config, tensors, aliases=aliases)
    write_manifest(output_path.with_suffix(".manifest.json"), result, source)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export a Recurrent-Depth 850M model to Instinct v4 BF16 .engine format"
    )
    parser.add_argument(
        "source",
        help="HF repo_id (e.g. kavin251/850M-Looped), local directory, .safetensors, or .pt file",
    )
    parser.add_argument("output", type=Path, help="Output .engine path")
    args = parser.parse_args(argv)
    result = export_looped_engine(args.source, args.output)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
