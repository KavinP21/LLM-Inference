"""Recurrent-Depth (850M-Looped) adapter for the Apple MLX backend.

Loads ``kavin251/850M-Looped`` directly from a HuggingFace safetensors directory
(``model.safetensors`` + ``config.json``) or an Instinct v4 ``.engine`` file.
Supports:
  * Scaled embeddings (``* sqrt(d_model)``)
  * Pre-split recurrent adapter (``Q = H @ W_h^T`` hoisted once outside the loop)
  * Sandwich RMSNorm blocks (``norm2(x + attn(norm1(x)))``)
  * Interleaved YaRN RoPE (2K -> 8K) + Q/K bias + 4:1 GQA
  * Per-loop rank-16 LoRA adapters (``loop_adapters``)
  * Cross-loop KV cache sharing (``kv_share_interval=2``) via Instinct's paged arena
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..model_file import ModelFile
from ..paged_kv import KVGroup
from . import portable
from .base import Weights, mlx


def _yarn_tables(
    dim: int, base: float, original_length: int, max_length: int, rope_factor: float
) -> tuple[np.ndarray, np.ndarray]:
    factor = (
        1.0
        if max_length <= original_length
        else max(float(rope_factor), float(max_length) / float(original_length))
    )
    inv = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float64) / dim))
    mag = 1.0
    if factor > 1.0:

        def correction(rotations: float) -> float:
            return (
                dim
                * math.log(original_length / (rotations * 2.0 * math.pi))
                / (2.0 * math.log(base))
            )

        low = max(math.floor(correction(32.0)), 0)
        high = min(math.ceil(correction(1.0)), dim - 1)
        if low == high:
            high += 0.001
        ramp = np.clip(
            (np.arange(dim // 2, dtype=np.float64) - low) / (high - low), 0.0, 1.0
        )
        inv = inv * (1.0 - ramp) + (inv / factor) * ramp
        mag = 1.0 + 0.1 * math.log(factor)
    angles = np.outer(np.arange(max_length, dtype=np.float64), inv)
    cos = (np.cos(angles) * mag).astype(np.float32)
    sin = (np.sin(angles) * mag).astype(np.float32)
    return cos, sin


def _apply_interleaved_rope(mx: Any, x: Any, cos: Any, sin: Any) -> Any:
    """Rotate interleaved adjacent pairs ``(x[..., 0::2], x[..., 1::2])``."""
    dtype = x.dtype
    x_f = x.astype(mx.float32)
    x0 = x_f[..., 0::2]
    x1 = x_f[..., 1::2]
    c = cos[:, None, :]
    s = sin[:, None, :]
    y0 = x0 * c - x1 * s
    y1 = x1 * c + x0 * s
    out = mx.stack([y0, y1], axis=-1).reshape(x.shape)
    return out.astype(dtype)


class RecurrentDepthModel:
    def __init__(
        self, path: str | Path, *, recurrence_depth: int | None = None
    ) -> None:
        self.mx = mx = mlx()
        self.file: ModelFile | None = None
        location = Path(path)

        if location.is_dir():
            cfg = json.loads((location / "config.json").read_text())
            self.vocab_size = int(cfg["vocab_size"])
            self.hidden_size = int(cfg["hidden_size"])
            self.intermediate_size = int(cfg["intermediate_size"])
            self.n_heads = int(cfg["num_attention_heads"])
            self.n_kv_heads = int(cfg["num_key_value_heads"])
            self.head_dim = self.hidden_size // self.n_heads
            self.prelude_layers = int(cfg.get("prelude_layers", 2))
            self.core_layers = int(cfg.get("core_layers", 4))
            self.coda_layers = int(cfg.get("coda_layers", 2))
            self.default_recurrence = int(cfg.get("default_recurrence", 8))
            self.max_position_embeddings = int(cfg.get("max_position_embeddings", 8192))
            self.original_max_position_embeddings = int(
                cfg.get("original_max_position_embeddings", 2048)
            )
            self.rope_theta = float(cfg.get("rope_theta", 50000.0))
            self.rope_factor = float(cfg.get("rope_factor", 4.0))
            self.rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-6))
            self.qk_bias = bool(cfg.get("qk_bias", True))
            self.embedding_scale = (
                math.sqrt(self.hidden_size) if cfg.get("embedding_scale", True) else 1.0
            )
            self.kv_share_interval = max(1, int(cfg.get("kv_share_interval", 1)))
            loop_cfg = cfg.get("loop_adapters") or {}
            self.lora_max_loops = int(loop_cfg.get("max_loops", 0))
            self.lora_rank = int(loop_cfg.get("rank", 0))
            self.lora_alpha = float(loop_cfg.get("alpha", 32.0))
            eos = cfg.get("eos_token_id", 2)
            self.eos_token_ids = (
                tuple(int(e) for e in eos)
                if isinstance(eos, (list, tuple))
                else (int(eos),)
            )
            raw = mx.load(str(location / "model.safetensors"))
            tensors: dict[str, Any] = {}
            for k, v in raw.items():
                arr = v.astype(mx.bfloat16)
                if k == "adapter.weight":
                    tensors["adapter.weight_s"] = arr[:, : self.hidden_size]
                    tensors["adapter.weight_h"] = arr[:, self.hidden_size :]
                elif k.startswith("loop_adapters.adapter_loras.") and k.endswith(".A"):
                    prefix = k[:-2]
                    tensors[f"{prefix}.A_s"] = arr[:, : self.hidden_size]
                    tensors[f"{prefix}.A_h"] = arr[:, self.hidden_size :]
                else:
                    tensors[k] = arr
            if "lm_head.weight" not in tensors:
                tensors["lm_head.weight"] = tensors["embedding.weight"]
        else:
            self.file = ModelFile(location)
            c = self.file.config
            if c.model_type != "recurrent_depth":
                self.file.close()
                raise ValueError(
                    f"expected recurrent_depth model, got {c.model_type!r}"
                )
            self.vocab_size = c.vocab_size
            self.hidden_size = c.hidden_size
            self.intermediate_size = c.intermediate_size
            self.n_heads = c.num_attention_heads
            self.n_kv_heads = c.num_key_value_heads
            self.head_dim = c.attention_head_dim
            self.prelude_layers = c.prelude_layers
            self.core_layers = c.core_layers
            self.coda_layers = c.coda_layers
            self.default_recurrence = c.default_recurrence
            self.max_position_embeddings = c.max_position_embeddings
            self.original_max_position_embeddings = c.original_max_position_embeddings
            self.rope_theta = c.rope_theta
            self.rope_factor = c.rope_factor
            self.rms_norm_eps = c.rms_norm_eps
            self.qk_bias = c.qk_bias
            self.embedding_scale = c.embedding_scale
            self.kv_share_interval = max(1, c.kv_share_interval)
            self.lora_max_loops = c.lora_max_loops
            self.lora_rank = c.lora_rank
            self.lora_alpha = c.lora_alpha
            self.eos_token_ids = (c.eos_token_id,)
            arrays: dict[tuple[int, tuple[int, ...]], Any] = {}
            tensors = {}
            for name, info in self.file.tensors.items():
                key = (info.offset, info.shape)
                if key not in arrays:
                    u16 = self.file.tensor_numpy(name)
                    arrays[key] = mx.array(u16).view(mx.bfloat16)
                tensors[name] = arrays[key]

        mx.eval(*tensors.values())
        self.model_type = "recurrent_depth"
        self.dtype = mx.bfloat16
        self.recurrence_depth = max(1, int(recurrence_depth or self.default_recurrence))
        self.max_recurrence = max(16, self.recurrence_depth)
        self.lora_scale = (
            self.lora_alpha / float(self.lora_rank) if self.lora_rank > 0 else 0.0
        )
        self._emb_scale_arr = mx.array(self.embedding_scale, dtype=self.dtype)
        # Pre-slice contiguous Q-only views once at load time for shared-KV odd loops.
        q_width = self.n_heads * self.head_dim
        for i in range(self.core_layers):
            qk_key = f"core.{i}.attention.qkv.weight"
            if qk_key in tensors:
                tensors[f"core.{i}.attention.q_only.weight"] = tensors[qk_key][:q_width]
        for loop in range(self.lora_max_loops):
            for i in range(self.core_layers):
                b_key = f"loop_adapters.block_loras.{loop}.{i}.qkv_lora.B"
                if b_key in tensors:
                    tensors[f"loop_adapters.block_loras.{loop}.{i}.qkv_lora.B_q"] = (
                        tensors[b_key][:q_width]
                    )
        mx.eval(self._emb_scale_arr, *tensors.values())
        self.weights = Weights(mx, tensors, {})

        # Compile hot elementwise ops into fused Metal kernels (cuts ~108 dispatches/tok at R=8).
        d_ff = self.intermediate_size
        eps = self.rms_norm_eps

        def _swiglu(gate_up: Any) -> Any:
            gate = gate_up[:, :d_ff]
            up = gate_up[:, d_ff:]
            return (gate * mx.sigmoid(gate)) * up

        def _sandwich_norm(x: Any, upd: Any, weight: Any) -> Any:
            return portable.rms_norm(mx, x + upd, weight, eps)

        def _interleaved_rope(x: Any, cos: Any, sin: Any) -> Any:
            return _apply_interleaved_rope(mx, x, cos, sin)

        self._swiglu = mx.compile(_swiglu)
        self._sandwich_norm = mx.compile(_sandwich_norm)
        self._interleaved_rope = mx.compile(_interleaved_rope)

        # Precompute deterministic truncated-normal latent state table up to max_position_embeddings
        # (matches PyTorch training/eval distribution N(0, sqrt(2/5)) truncated to [-3*std, 3*std]).
        rng = np.random.default_rng(42)
        std = math.sqrt(2.0 / 5.0)
        init_np = np.clip(
            rng.normal(0.0, std, size=(self.max_position_embeddings, self.hidden_size)),
            -3.0 * std,
            3.0 * std,
        ).astype(np.float32)
        self._init_state_table = mx.array(init_np).astype(mx.bfloat16)

        # YaRN cos/sin tables: 2K base (factor=1) and extended 8K (factor=rope_factor).
        cos_base, sin_base = _yarn_tables(
            self.head_dim,
            self.rope_theta,
            self.original_max_position_embeddings,
            self.original_max_position_embeddings,
            1.0,
        )
        cos_ext, sin_ext = _yarn_tables(
            self.head_dim,
            self.rope_theta,
            self.original_max_position_embeddings,
            self.max_position_embeddings,
            self.rope_factor,
        )
        self._rope_base = (mx.array(cos_base), mx.array(sin_base))
        self._rope_ext = (mx.array(cos_ext), mx.array(sin_ext))
        mx.eval(self._init_state_table, *self._rope_base, *self._rope_ext)

        self.max_kv_groups = (
            self.max_recurrence + self.kv_share_interval - 1
        ) // self.kv_share_interval
        self.coda_offset = self.prelude_layers + self.max_kv_groups * self.core_layers
        self.total_kv_layers = self.coda_offset + self.coda_layers
        self.kv_groups = [
            KVGroup(
                "full",
                tuple(range(self.total_kv_layers)),
                self.n_kv_heads,
                self.head_dim,
            )
        ]

    def _norm(self, x: Any, name: str) -> Any:
        return portable.rms_norm(self.mx, x, self.weights[name], self.rms_norm_eps)

    def _lora(self, x: Any, prefix: str) -> Any:
        w = self.weights
        return ((x @ w[prefix + ".A"].T) @ w[prefix + ".B"].T) * self.lora_scale

    def _block(
        self,
        prefix: str,
        x: Any,
        batch: Any,
        kv_layer: int,
        cos: Any,
        sin: Any,
        *,
        skip_kv_write: bool = False,
        lora_prefix: str | None = None,
    ) -> Any:
        w = self.weights
        n, d = batch.count, self.head_dim
        q_width = self.n_heads * d
        kv_width = self.n_kv_heads * d
        scale = d**-0.5

        h = self._norm(x, prefix + "norm1.weight")
        if skip_kv_write:
            q_only_key = prefix + "attention.q_only.weight"
            q_w = (
                w[q_only_key]
                if q_only_key in w
                else w[prefix + "attention.qkv.weight"][:q_width]
            )
            q_proj = h @ q_w.T
            if lora_prefix is not None:
                a_out = h @ w[lora_prefix + "qkv_lora.A"].T
                bq_key = lora_prefix + "qkv_lora.B_q"
                bq_w = (
                    w[bq_key]
                    if bq_key in w
                    else w[lora_prefix + "qkv_lora.B"][:q_width]
                )
                q_proj = q_proj + (a_out @ bq_w.T) * self.lora_scale
            q = q_proj.reshape(n, self.n_heads, d)
            if self.qk_bias:
                q = q + w[prefix + "attention.q_bias"]
            q = self._interleaved_rope(q, cos, sin)
            attn = batch.attend(kv_layer, q, None, None, scale=scale)
        else:
            qkv = h @ w[prefix + "attention.qkv.weight"].T
            if lora_prefix is not None:
                qkv = qkv + self._lora(h, lora_prefix + "qkv_lora")
            q = qkv[:, :q_width].reshape(n, self.n_heads, d)
            k = qkv[:, q_width : q_width + kv_width].reshape(n, self.n_kv_heads, d)
            v = qkv[:, q_width + kv_width :].reshape(n, self.n_kv_heads, d)
            if self.qk_bias:
                q = q + w[prefix + "attention.q_bias"]
                k = k + w[prefix + "attention.k_bias"]
            q = self._interleaved_rope(q, cos, sin)
            k = self._interleaved_rope(k, cos, sin)
            attn = batch.attend(kv_layer, q, k, v, scale=scale)

        out = attn @ w[prefix + "attention.out_proj.weight"].T
        if lora_prefix is not None:
            out = out + self._lora(attn, lora_prefix + "out_lora")
        x = self._sandwich_norm(x, out, w[prefix + "norm2.weight"])

        h = self._norm(x, prefix + "norm3.weight")
        gate_up = h @ w[prefix + "mlp.gate_up.weight"].T
        if lora_prefix is not None:
            gate_up = gate_up + self._lora(h, lora_prefix + "gate_up_lora")
        mlp_in = self._swiglu(gate_up)
        mlp_out = mlp_in @ w[prefix + "mlp.down_proj.weight"].T
        if lora_prefix is not None:
            mlp_out = mlp_out + self._lora(mlp_in, lora_prefix + "down_lora")
        return self._sandwich_norm(x, mlp_out, w[prefix + "norm4.weight"])

    def forward(self, batch: Any) -> Any:
        mx, w = self.mx, self.weights
        pos = batch.positions
        max_pos = batch.start + batch.count if batch.prefill else int(batch.longest)
        cos_table, sin_table = (
            self._rope_base
            if max_pos <= self.original_max_position_embeddings
            else self._rope_ext
        )
        cos = cos_table[pos]
        sin = sin_table[pos]

        h = w["embedding.weight"][batch.tokens] * self._emb_scale_arr
        for i in range(self.prelude_layers):
            h = self._block(f"prelude.{i}.", h, batch, i, cos, sin)

        state = self._init_state_table[pos]
        # Hoist constant H @ W_h^T outside the recurrent loop.
        q_const = h @ w["adapter.weight_h"].T

        requested = getattr(batch, "recurrence_depth", None)
        depth = (
            max(1, min(self.max_recurrence, int(requested)))
            if requested is not None
            else self.recurrence_depth
        )
        interval = self.kv_share_interval
        coda_offset = self.coda_offset

        for r in range(depth):
            nxt = state @ w["adapter.weight_s"].T + q_const
            loop_idx = min(r, self.lora_max_loops - 1) if self.lora_rank > 0 else -1
            if loop_idx >= 0:
                lp = f"loop_adapters.adapter_loras.{loop_idx}."
                a_out = state @ w[lp + "A_s"].T + h @ w[lp + "A_h"].T
                nxt = nxt + (a_out @ w[lp + "B"].T) * self.lora_scale
            state = nxt

            skip_kv = interval > 1 and (r % interval) != 0
            group_base = self.prelude_layers + (r // interval) * self.core_layers
            for i in range(self.core_layers):
                bp = (
                    f"loop_adapters.block_loras.{loop_idx}.{i}."
                    if loop_idx >= 0
                    else None
                )
                state = self._block(
                    f"core.{i}.",
                    state,
                    batch,
                    group_base + i,
                    cos,
                    sin,
                    skip_kv_write=skip_kv,
                    lora_prefix=bp,
                )

        x = self._norm(state, "final_norm.weight")
        for i in range(self.coda_layers):
            x = self._block(f"coda.{i}.", x, batch, coda_offset + i, cos, sin)
        if batch.prefill:
            x = x[-1:]
        x = self._norm(x, "final_norm.weight")
        return (x @ w["lm_head.weight"].T).astype(mx.float32)

    def close(self) -> None:
        self.weights.clear()
        if self.file is not None:
            self.file.close()
