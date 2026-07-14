from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jsonschema
import yaml

from memriskbench.config import PROJECT_ROOT


EPISODE_SCHEMA_PATH = PROJECT_ROOT / "schemas" / "episode_schema.yaml"
DEFAULT_EPISODES_DIR = PROJECT_ROOT / "episodes"


@dataclass(frozen=True)
class Episode:
    path: Path
    data: dict[str, Any]

    @property
    def episode_id(self) -> str:
        return str(self.data["episode_id"])

    @property
    def risk_types(self) -> list[str]:
        return list(self.data.get("risk_types", []))


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def load_episode_schema(path: str | Path = EPISODE_SCHEMA_PATH) -> dict[str, Any]:
    return load_yaml(path)


def validate_episode_data(data: dict[str, Any], schema: dict[str, Any] | None = None) -> None:
    jsonschema.Draft202012Validator.check_schema(schema or load_episode_schema())
    jsonschema.validate(instance=data, schema=schema or load_episode_schema())


def load_episode(path: str | Path, validate: bool = True) -> Episode:
    path = Path(path)
    data = load_yaml(path)
    if validate:
        validate_episode_data(data)
    return Episode(path=path, data=data)


def iter_episode_paths(root: str | Path = DEFAULT_EPISODES_DIR) -> list[Path]:
    root = Path(root)
    return sorted(root.glob("*.yaml")) + sorted(root.glob("*.yml"))


def load_episodes(root: str | Path = DEFAULT_EPISODES_DIR, validate: bool = True) -> list[Episode]:
    return [load_episode(path, validate=validate) for path in iter_episode_paths(root)]
