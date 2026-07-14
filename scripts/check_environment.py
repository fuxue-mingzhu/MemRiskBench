from __future__ import annotations

from pathlib import Path

from memriskbench.config import load_llamacpp_config


def main() -> None:
    config = load_llamacpp_config()
    checks = {
        "llama.cpp root": config.root,
        "llama-cli": config.llama_cli,
        "llama-completion": config.llama_completion,
        "llama-server": config.llama_server,
        "models_dir": config.models_dir,
    }
    for label, path in checks.items():
        status = "OK" if Path(path).exists() else "MISSING"
        print(f"{label}: {status} ({path})")

    models = sorted(config.models_dir.glob("*.gguf")) if config.models_dir.exists() else []
    print(f"gguf_models: {len(models)}")
    for model in models[:20]:
        print(f"  - {model.name}")


if __name__ == "__main__":
    main()
