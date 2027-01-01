"""Pick the model adapter for a checkpoint directory or ``.engine`` file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .dense import DenseModel


def _adapters() -> dict[str, Any]:
    from .gemma4 import Gemma4Model
    from .qwen35 import Qwen35Model
    from .recurrent_depth import RecurrentDepthModel

    return {
        "gemma4": Gemma4Model,
        "qwen3_5": Qwen35Model,
        "recurrent_depth": RecurrentDepthModel,
    }


def load_model(path: str | Path) -> Any:
    location = Path(path)
    if not location.is_dir():
        from ..model_file import ModelFile

        with ModelFile(location) as artifact:
            model_type = artifact.config.model_type
        if model_type == "recurrent_depth":
            from .recurrent_depth import RecurrentDepthModel

            return RecurrentDepthModel(location)
        return DenseModel(location)
    model_type = json.loads((location / "config.json").read_text()).get("model_type")
    adapter = _adapters().get(model_type)
    if adapter is None:
        raise ValueError(f"no MLX adapter for model type {model_type!r}")
    return adapter(location)
