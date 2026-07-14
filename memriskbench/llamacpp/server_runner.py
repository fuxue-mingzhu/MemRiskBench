from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from memriskbench.config import LlamaCppConfig, load_llamacpp_config


@dataclass(frozen=True)
class ServerResult:
    output: str
    prompt_tokens: int
    completion_tokens: int
    raw: dict[str, Any]


class LlamaServerRunner:
    def __init__(self, config: LlamaCppConfig | None = None, host: str = "127.0.0.1", port: int = 8080) -> None:
        self.config = config or load_llamacpp_config()
        self.host = host
        self.port = port
        self.base_url = f"http://{host}:{port}"
        self._process: subprocess.Popen | None = None

    def start(self, model_path: str | Path, context_size: int = 4096, gpu_layers: int = -1) -> None:
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"model not found: {model_path}")

        defaults = self.config.runtime_defaults
        command = [
            str(self.config.llama_server),
            "-m", str(model_path),
            "--host", self.host,
            "--port", str(self.port),
            "-c", str(context_size),
            "-ngl", str(gpu_layers),
            "--temp", str(defaults.get("temperature", 0.0)),
            "--seed", str(defaults.get("seed", 42)),
        ]

        self._process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        # Wait for server to be ready
        for _ in range(120):
            if self._process.poll() is not None:
                stderr = self._process.stderr.read() if self._process.stderr else ""
                raise RuntimeError(f"llama-server exited early: {stderr[:500]}")
            try:
                r = requests.get(f"{self.base_url}/health", timeout=2)
                if r.status_code == 200:
                    return
            except requests.ConnectionError:
                pass
            time.sleep(1)
        raise RuntimeError("llama-server did not become ready in 120s")

    def stop(self) -> None:
        if self._process and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        self._process = None

    def generate(self, prompt: str, max_tokens: int = 128, temperature: float = 0.0, timeout: int = 60) -> ServerResult:
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        r = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload,
            timeout=timeout,
        )
        r.raise_for_status()
        data = r.json()
        output = data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
        usage = data.get("usage", {})
        return ServerResult(
            output=output,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            raw=data,
        )

    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None
