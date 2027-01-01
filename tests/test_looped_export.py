from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from instinct.export_looped import export_looped_engine
from instinct.model_file import ModelFile


def _make_tiny_looped_dir(root: Path) -> tuple[dict, dict[str, torch.Tensor]]:
    d = 16
    d_ff = 32
    n_heads = 4
    n_kv_heads = 2
    head_dim = d // n_heads
    q_width = n_heads * head_dim
    kv_width = n_kv_heads * head_dim
    qkv_width = q_width + 2 * kv_width
    vocab = 64
    prelude = 1
    core = 2
    coda = 1
    lora_rank = 4
    lora_max_loops = 4

    cfg = {
        "model_type": "recurrent_depth",
        "vocab_size": vocab,
        "hidden_size": d,
        "intermediate_size": d_ff,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv_heads,
        "prelude_layers": prelude,
        "core_layers": core,
        "coda_layers": coda,
        "default_recurrence": 4,
        "max_position_embeddings": 128,
        "original_max_position_embeddings": 32,
        "rope_theta": 50000.0,
        "rope_factor": 4.0,
        "rms_norm_eps": 1e-6,
        "qk_bias": True,
        "tie_word_embeddings": True,
        "embedding_scale": True,
        "kv_share_interval": 2,
        "halting_gate": True,
        "loop_adapters": {"max_loops": lora_max_loops, "rank": lora_rank, "alpha": 8.0},
        "eos_token_id": 2,
    }

    gen = torch.Generator().manual_seed(123)

    def _bf16(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen) * 0.2).to(torch.bfloat16)

    state: dict[str, torch.Tensor] = {
        "embedding.weight": _bf16(vocab, d),
        "final_norm.weight": _bf16(d),
        "adapter.weight": _bf16(d, 2 * d),
        "halting_gate.proj.weight": _bf16(1, d),
        "halting_gate.proj.bias": _bf16(1),
    }

    def _add_block(prefix: str) -> None:
        state[f"{prefix}norm1.weight"] = _bf16(d)
        state[f"{prefix}norm2.weight"] = _bf16(d)
        state[f"{prefix}norm3.weight"] = _bf16(d)
        state[f"{prefix}norm4.weight"] = _bf16(d)
        state[f"{prefix}attention.qkv.weight"] = _bf16(qkv_width, d)
        state[f"{prefix}attention.out_proj.weight"] = _bf16(d, q_width)
        state[f"{prefix}attention.q_bias"] = _bf16(n_heads, head_dim)
        state[f"{prefix}attention.k_bias"] = _bf16(n_kv_heads, head_dim)
        state[f"{prefix}mlp.gate_up.weight"] = _bf16(2 * d_ff, d)
        state[f"{prefix}mlp.down_proj.weight"] = _bf16(d, d_ff)

    for i in range(prelude):
        _add_block(f"prelude.{i}.")
    for i in range(core):
        _add_block(f"core.{i}.")
    for i in range(coda):
        _add_block(f"coda.{i}.")

    for loop in range(lora_max_loops):
        lp = f"loop_adapters.adapter_loras.{loop}."
        state[f"{lp}A"] = _bf16(lora_rank, 2 * d)
        state[f"{lp}B"] = _bf16(d, lora_rank)
        for i in range(core):
            bp = f"loop_adapters.block_loras.{loop}.{i}."
            state[f"{bp}qkv_lora.A"] = _bf16(lora_rank, d)
            state[f"{bp}qkv_lora.B"] = _bf16(qkv_width, lora_rank)
            state[f"{bp}out_lora.A"] = _bf16(lora_rank, d)
            state[f"{bp}out_lora.B"] = _bf16(d, lora_rank)
            state[f"{bp}gate_up_lora.A"] = _bf16(lora_rank, d)
            state[f"{bp}gate_up_lora.B"] = _bf16(2 * d_ff, lora_rank)
            state[f"{bp}down_lora.A"] = _bf16(lora_rank, d_ff)
            state[f"{bp}down_lora.B"] = _bf16(d, lora_rank)

    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(cfg))
    safetensors_torch.save_file(state, str(root / "model.safetensors"))
    return cfg, state


def test_looped_export_round_trip_and_cpp_validation(tmp_path: Path) -> None:
    src_dir = tmp_path / "tiny-looped"
    cfg, state = _make_tiny_looped_dir(src_dir)
    engine_path = tmp_path / "tiny-looped.engine"

    summary = export_looped_engine(str(src_dir), engine_path)
    assert summary["format_version"] == 4
    assert (tmp_path / "tiny-looped.manifest.json").is_file()

    with ModelFile(engine_path) as model:
        assert model.version == 4
        mc = model.config
        assert mc.model_type == "recurrent_depth"
        assert mc.prelude_layers == cfg["prelude_layers"]
        assert mc.core_layers == cfg["core_layers"]
        assert mc.coda_layers == cfg["coda_layers"]
        assert mc.default_recurrence == cfg["default_recurrence"]
        assert mc.original_max_position_embeddings == 32
        assert mc.kv_share_interval == 2
        assert mc.lora_max_loops == 4
        assert mc.lora_rank == 4
        assert mc.lora_alpha == pytest.approx(8.0)
        assert mc.rope_factor == pytest.approx(4.0)
        assert mc.has_halting_gate is True
        assert mc.qk_bias is True
        assert mc.tie_word_embeddings is True

        # Tied lm_head aliases embedding with zero duplicate storage.
        emb_info = model.tensor_info("embedding.weight")
        head_info = model.tensor_info("lm_head.weight")
        assert emb_info.dtype == np.dtype("<u2")
        assert emb_info.offset == head_info.offset
        assert emb_info.nbytes == head_info.nbytes

        # Bit-exact BF16 round trip + column-wise adapter split verification.
        d = cfg["hidden_size"]
        w_s_ref = state["adapter.weight"][:, :d].contiguous().view(torch.uint16).numpy()
        w_h_ref = state["adapter.weight"][:, d:].contiguous().view(torch.uint16).numpy()
        np.testing.assert_array_equal(model.tensor_numpy("adapter.weight_s"), w_s_ref)
        np.testing.assert_array_equal(model.tensor_numpy("adapter.weight_h"), w_h_ref)

        a_s_ref = (
            state["loop_adapters.adapter_loras.0.A"][:, :d]
            .contiguous()
            .view(torch.uint16)
            .numpy()
        )
        a_h_ref = (
            state["loop_adapters.adapter_loras.0.A"][:, d:]
            .contiguous()
            .view(torch.uint16)
            .numpy()
        )
        np.testing.assert_array_equal(
            model.tensor_numpy("loop_adapters.adapter_loras.0.A_s"), a_s_ref
        )
        np.testing.assert_array_equal(
            model.tensor_numpy("loop_adapters.adapter_loras.0.A_h"), a_h_ref
        )

    inspector = os.environ.get("INSTINCT_INSPECT_MODEL")
    if inspector:
        proc = subprocess.run(
            [inspector, str(engine_path)], capture_output=True, text=True, check=False
        )
        assert proc.returncode == 0, f"instinct-inspect-model failed: {proc.stderr}"
        assert "model_type: recurrent_depth" in proc.stdout
        assert "kv_share_interval: 2" in proc.stdout


def test_recurrent_depth_mlx_engine_prefill_and_decode(tmp_path: Path) -> None:
    pytest.importorskip("mlx.core")
    from instinct.backends.base import mlx_gpu_available
    from instinct.mlx_engine import MlxEngine

    if not mlx_gpu_available():
        pytest.skip("MLX GPU unavailable")

    src_dir = tmp_path / "tiny-looped"
    _make_tiny_looped_dir(src_dir)
    engine_path = tmp_path / "tiny-looped.engine"
    export_looped_engine(str(src_dir), engine_path)

    # Both the HF safetensors directory and exported v4 .engine must run and agree.
    prompt = [1, 5, 12, 3, 9]
    with MlxEngine(
        src_dir, max_num_sequences=2, max_model_length=64, kv_cache_bytes=8 << 20
    ) as dir_eng:
        out_dir = dir_eng.generate(prompt, max_new_tokens=6, eos_token_ids=[2])
    with MlxEngine(
        engine_path, max_num_sequences=2, max_model_length=64, kv_cache_bytes=8 << 20
    ) as bin_eng:
        out_bin = bin_eng.generate(prompt, max_new_tokens=6, eos_token_ids=[2])

    assert len(out_dir) > 0
    assert out_dir == out_bin
