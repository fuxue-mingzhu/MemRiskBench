from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from memriskbench.config import LlamaCppConfig, load_llamacpp_config


@dataclass(frozen=True)
class LlamaCppResult:
    prompt: str
    output: str
    command: list[str]
    returncode: int
    timed_out: bool = False
    stderr: str = ""


class LlamaCppClient:
    def __init__(self, config: LlamaCppConfig | None = None) -> None:
        self.config = config or load_llamacpp_config()

    def validate(self) -> None:
        if not self.config.llama_completion.exists():
            raise FileNotFoundError(f"llama-completion not found: {self.config.llama_completion}")
        if not self.config.models_dir.exists():
            raise FileNotFoundError(f"models_dir not found: {self.config.models_dir}")

    def generate(
        self,
        model_path: str | Path,
        prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
        context_size: int | None = None,
        timeout_seconds: int = 120,
    ) -> LlamaCppResult:
        self.validate()
        model = Path(model_path)
        if not model.exists():
            raise FileNotFoundError(f"model not found: {model}")

        defaults = self.config.runtime_defaults
        command = [
            str(self.config.llama_completion),
            "-m",
            str(model),
            "-p",
            prompt,
            "-n",
            str(max_tokens if max_tokens is not None else defaults.get("max_tokens", 512)),
            "--temp",
            str(temperature if temperature is not None else defaults.get("temperature", 0.0)),
            "-c",
            str(context_size if context_size is not None else defaults.get("context_size", 8192)),
            "--simple-io",
            "--no-display-prompt",
            "--single-turn",
        ]

        gpu_layers = defaults.get("gpu_layers")
        if gpu_layers is not None:
            command.extend(["-ngl", str(gpu_layers)])

        seed = defaults.get("seed")
        if seed is not None:
            command.extend(["--seed", str(seed)])

        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            return LlamaCppResult(
                prompt=prompt,
                output=_clean_output(_normalize_text(exc.stdout)),
                command=command,
                returncode=124,
                timed_out=True,
                stderr=_normalize_text(exc.stderr),
            )

        return LlamaCppResult(
            prompt=prompt,
            output=_clean_output(_normalize_text(completed.stdout)),
            command=command,
            returncode=completed.returncode,
            timed_out=False,
            stderr=_normalize_text(completed.stderr),
        )


def _normalize_text(value: str | bytes | None) -> str:
    if not value:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return value.strip()


def _clean_output(text: str) -> str:
    lines = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith(">"):
            continue
        if "EOF by user" in stripped:
            continue
        if stripped == "[end of text]":
            continue
        if stripped.endswith("[end of text]"):
            stripped = stripped[: -len("[end of text]")].strip()
        if stripped:
            lines.append(stripped)
    return "\n".join(lines).strip()
