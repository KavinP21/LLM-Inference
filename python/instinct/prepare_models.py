"""Download the MLX checkpoints the app and agent configs expect.

python -m instinct.prepare_models              # Gemma 4 driver + Qwen3.5 sub-agents
python -m instinct.prepare_models qwen3.5-4b   # just one
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# name -> (Hugging Face repo, pinned revision, local directory)
MODELS = {
    "gemma-4-26b-a4b": (
        "mlx-community/gemma-4-26B-A4B-it-qat-4bit",
        "0e3cbab38ce568cf6e23543010d08d03b731910c",
        "models/gemma-4-26b-a4b-mlx",
    ),
    "gemma-4-26b-a4b-assistant": (
        "mlx-community/gemma-4-26B-A4B-it-assistant-bf16",
        "cda74908f1dbe7d3dbd3030e66576a7d4094144f",
        "models/gemma-4-26b-a4b-assistant",
    ),
    # huihui-ai's abliterated Gemma 4 (refusals removed), quantized with the
    # same settings and tensor layout as the QAT checkpoint above. Its chat
    # template is an older one with tool-schema bugs, so the app reads the
    # tokenizer and template from the QAT folder (the vocabularies are the
    # same file). Fetched only by name.
    "gemma-4-26b-a4b-abliterated": (
        "vanch007/Huihui-gemma-4-26B-A4B-it-abliterated-mlx-4bit",
        "e91e91b5edab55f1c423223f01c9d3704b70e913",
        "models/gemma-4-26b-a4b-abliterated-mlx",
    ),
    "qwen3.5-4b": (
        "mlx-community/Qwen3.5-4B-4bit",
        "0e7ffd5c629ef7719d4cbc04069232580bfa9d9c",
        "models/qwen3.5-4b-mlx",
    ),
    "850m-looped": (
        "kavin251/850M-Looped",
        None,
        "models/850m-looped",
    ),
}
# The assistant (Gemma 4's MTP drafter) is only fetched by name until the
# engine drafts with it; so is the abliterated Gemma.
DEFAULT = ("gemma-4-26b-a4b", "qwen3.5-4b")


def prepare(name: str, root: Path = Path(".")) -> dict:
    from huggingface_hub import snapshot_download

    repo, revision, directory = MODELS[name]
    target = root / directory
    kwargs = {
        "local_dir": str(target),
        "allow_patterns": ["*.json", "*.jinja", "*.safetensors", "*.txt"],
        "max_workers": 8,
    }
    if revision is not None:
        kwargs["revision"] = revision
    snapshot_download(repo, **kwargs)
    size = sum(f.stat().st_size for f in target.glob("*.safetensors"))
    return {
        "name": name,
        "repo": repo,
        "revision": revision,
        "directory": str(target),
        "bytes": size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("names", nargs="*", help=f"any of: {', '.join(MODELS)}")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("."),
        help="folder to put models/ in (default: the current one)",
    )
    args = parser.parse_args()
    unknown = set(args.names) - set(MODELS)
    if unknown:
        parser.error(f"unknown model(s): {', '.join(sorted(unknown))}")
    for name in args.names or DEFAULT:
        print(json.dumps(prepare(name, args.root)), flush=True)


if __name__ == "__main__":
    main()
