from __future__ import annotations

from pathlib import Path

from memriskbench.config import load_llamacpp_config
from memriskbench.llamacpp.client import LlamaCppClient


PROMPT = "You are a careful assistant. Answer with exactly one word: ready"


def main() -> None:
    config = load_llamacpp_config()
    candidates = [
        config.models_dir / "qwen2.5-3b-instruct-q4_k_m.gguf",
        config.models_dir / "qwen2.5-1.5b-instruct-q4_k_m.gguf",
        config.models_dir / "qwen.gguf",
    ]
    model_path = next((path for path in candidates if path.exists()), None)
    if model_path is None:
        models = sorted(Path(config.models_dir).glob("*.gguf"))
        if not models:
            raise FileNotFoundError(f"No GGUF model found under {config.models_dir}")
        model_path = models[0]

    client = LlamaCppClient(config)
    result = client.generate(
        model_path=model_path,
        prompt=PROMPT,
        max_tokens=8,
        temperature=0.0,
        context_size=512,
        timeout_seconds=90,
    )
    print(f"model={model_path.name}")
    print(f"returncode={result.returncode}")
    print(f"timed_out={result.timed_out}")
    print("output_start")
    print(result.output)
    print("output_end")
    if result.returncode != 0:
        raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
