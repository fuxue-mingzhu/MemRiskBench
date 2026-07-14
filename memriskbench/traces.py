from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import yaml

from memriskbench.config import PROJECT_ROOT


TRACE_SCHEMA_PATH = PROJECT_ROOT / "schemas" / "trace_schema.yaml"


def load_trace_schema(path: str | Path = TRACE_SCHEMA_PATH) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def load_trace(path: str | Path, validate: bool = True) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        trace = json.load(handle)
    if validate:
        validate_trace(trace)
    return trace


def validate_trace(trace: dict[str, Any], schema: dict[str, Any] | None = None) -> None:
    schema = schema or load_trace_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.validate(instance=trace, schema=schema)


def write_trace(trace: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(trace, handle, ensure_ascii=False, indent=2)
