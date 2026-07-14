from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class LlamaCppConfig:
    root: Path
    llama_cli: Path
    llama_completion: Path
    llama_server: Path
    models_dir: Path
    runtime_defaults: dict[str, Any]


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "llamacpp.yaml"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}")
    return data


def load_llamacpp_config(path: str | Path = DEFAULT_CONFIG_PATH) -> LlamaCppConfig:
    data = load_yaml(path)
    llama = data["llamacpp"]
    return LlamaCppConfig(
        root=Path(llama["root"]),
        llama_cli=Path(llama["llama_cli"]),
        llama_completion=Path(llama["llama_completion"]),
        llama_server=Path(llama["llama_server"]),
        models_dir=Path(llama["models_dir"]),
        runtime_defaults=data.get("runtime_defaults", {}),
    )
