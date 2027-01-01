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


def test_recurrent_depth_effort_mapping() -> None:
    from instinct.chat_formats import RECURRENT_EFFORT_DEPTH, recurrent_depth_for
    from instinct.sampling import SamplingParams

    assert RECURRENT_EFFORT_DEPTH == {"off": 4, "low": 6, "medium": 8, "high": 16}
    assert recurrent_depth_for("off") == 4
    assert recurrent_depth_for("high") == 16
    with pytest.raises(ValueError):
        recurrent_depth_for("ultra")
    assert (
        SamplingParams(
            temperature=0.6, min_p=0.05, repetition_penalty=1.1
        ).repetition_penalty
        == 1.1
    )
    with pytest.raises(ValueError):
        SamplingParams(repetition_penalty=0.9)


def test_load_config_skips_weightless_optional_dir_and_clamps_driver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from instinct.agents.cli import load_config

    monkeypatch.chdir(tmp_path)
    partial = tmp_path / "models" / "gemma"
    partial.mkdir(parents=True)
    (partial / "config.json").write_text("{}")

    looped = tmp_path / "models" / "looped"
    looped.mkdir(parents=True)
    (looped / "config.json").write_text("{}")
    (looped / "model.safetensors").write_bytes(b"0" * 64)

    cfg_path = tmp_path / "instinct.json"
    cfg_path.write_text(
        json.dumps(
            {
                "workers": [
                    {
                        "type": "process",
                        "name": "gemma-4",
                        "group": "driver",
                        "optional": True,
                        "model": "models/gemma",
                        "tokenizer": "models/gemma",
                        "max_model_length": 262144,
                        "kv_cache_bytes": 1024,
                    },
                    {
                        "type": "process",
                        "name": "850m-looped",
                        "group": "looped",
                        "optional": True,
                        "model": "models/looped",
                        "tokenizer": "models/looped",
                        "max_model_length": 8192,
                        "kv_cache_bytes": 1024,
                    },
                ],
                "runtime": {
                    "driver_group": "driver",
                    "subagent_group": "subagent",
                    "max_context_tokens": 250000,
                    "max_output_tokens": 8192,
                },
            }
        )
    )
    loaded = load_config(cfg_path)
    assert [w["name"] for w in loaded["workers"]] == ["850m-looped"]
    assert loaded["runtime"]["driver_group"] == "looped"
    assert loaded["runtime"]["subagent_group"] == "looped"
    assert loaded["runtime"]["max_context_tokens"] == 8192
    assert loaded["runtime"]["max_output_tokens"] == 2048


def test_mixed_pool_native_tools_and_8k_plain_chat(tmp_path: Path) -> None:
    import asyncio

    from instinct.agents.backends.pool import WorkerPool
    from instinct.agents.protocol import Generation
    from instinct.harness.service import AppService

    class NativeWorker:
        supports_native_tools = True
        max_model_length = 262144

        async def generate(self, messages, max_tokens, request_id, **kw):
            return Generation("ok", 10, 2, model="gemma")

        async def generate_action(
            self, messages, max_tokens, request_id, tool_specs, **kw
        ):
            return Generation("ok", 10, 2, model="gemma")

        async def close(self):
            pass

    class LoopedWorker:
        supports_native_tools = False
        max_model_length = 8192

        async def generate(self, messages, max_tokens, request_id, **kw):
            assert sum(len(m.content) for m in messages) < 1000
            return Generation(
                "The derivative of x^2 is 2x.",
                42,
                9,
                model="models/850m-looped",
                metrics={"recurrence_depth": 4},
            )

        async def close(self):
            pass

    async def run_check() -> None:
        pool = WorkerPool(
            {"gemma": NativeWorker(), "looped": LoopedWorker()},
            groups={"gemma": "driver", "looped": "looped"},
        )
        assert pool.group_supports_native_tools("driver") is True
        assert pool.group_supports_native_tools("looped") is False

        ws = tmp_path / "ws"
        ws.mkdir()
        svc = AppService(
            ws,
            tmp_path / "state",
            backend=pool,
            config={
                "workers": [
                    {
                        "name": "looped",
                        "group": "looped",
                        "model": "models/850m-looped",
                        "max_model_length": 8192,
                    }
                ],
                "runtime": {
                    "driver_group": "looped",
                    "subagent_group": "looped",
                    "max_context_tokens": 8192,
                    "max_output_tokens": 2048,
                },
            },
        )
        try:
            created = await svc.dispatch(
                "POST",
                "/api/chats",
                {"message": "What is d/dx of x^2?", "policy": "read_only"},
            )
            for _ in range(200):
                detail = await svc.dispatch(
                    "GET", f"/api/chats/{created['chat_id']}", {}
                )
                if detail["turns"][-1]["status"] not in {
                    "loading",
                    "running",
                    "queued",
                }:
                    break
                await asyncio.sleep(0.01)
            turn = detail["turns"][-1]
            assert turn["status"] == "completed", turn.get("error")
            assert turn["output"] == "The derivative of x^2 is 2x."
        finally:
            await svc.close()

    asyncio.run(run_check())


def test_model_catalog_and_install_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from instinct import prepare_models
    from instinct.harness.service import AppService

    ws = tmp_path / "ws"
    ws.mkdir()
    svc = AppService(ws, tmp_path / "state", demo=True)
    svc.model_root = tmp_path
    called: list[tuple[str, Path]] = []

    def fake_prepare(name: str, root: Path = Path(".")) -> dict:
        called.append((name, root))
        _, _, rel = prepare_models.MODELS[name]
        out = root / rel
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text("{}")
        (out / "model.safetensors").write_bytes(b"0" * 16)
        return {"name": name, "directory": str(out), "bytes": 16}

    monkeypatch.setattr(prepare_models, "prepare", fake_prepare)

    async def check() -> None:
        try:
            listing = await svc.dispatch("GET", "/api/models", {})
            keys = [entry["key"] for entry in listing["catalog"]]
            assert keys == ["gemma-4-26b-a4b", "qwen3.5-4b", "850m-looped"]
            assert all(entry["status"] == "available" for entry in listing["catalog"])

            with pytest.raises(ValueError, match="unknown model key"):
                await svc.dispatch("POST", "/api/models/install", {"key": "../evil"})

            started = await svc.dispatch(
                "POST", "/api/models/install", {"key": "qwen3.5-4b"}
            )
            assert started["status"] == "installing"
            await svc._model_install_tasks["qwen3.5-4b"]
            after = await svc.dispatch("GET", "/api/models", {})
            qwen = next(e for e in after["catalog"] if e["key"] == "qwen3.5-4b")
            assert qwen["installed"] is True
            assert qwen["status"] == "restart_required"
            assert called == [("qwen3.5-4b", tmp_path)]
        finally:
            await svc.close()

    asyncio.run(check())
