# Local Model Plan

## Execution Policy

All local model execution must use llama.cpp.

- CLI: `D:\llamacpp\llama-cli.EXE`
- Server: `D:\llamacpp\llama-server.EXE`
- Model directory: `D:\llamacpp\models`

## Currently Detected GGUF Models

- `nomic-embed-text-v1.5.Q4_K_M.gguf`
- `qwen.gguf`
- `qwen2.5-1.5b-instruct-q4_k_m.gguf`

## Pilot Model Strategy

The first pilot can start with `qwen2.5-1.5b-instruct-q4_k_m.gguf` because it is already local and cheap to run.

For paper-level experiments, add at least two more instruction models in GGUF format:

1. Qwen2.5-7B-Instruct, Q4_K_M.
2. Llama-3.1-8B-Instruct or Llama-3.2-3B-Instruct, Q4_K_M.
3. Phi-3.5-mini-instruct or Gemma-2-9B-Instruct, Q4_K_M if memory allows.

## Download Rule

Any required model download should be saved directly under:

```text
D:\llamacpp\models
```

Do not store model weights in the project repository.

## Reviewer Rationale

The pilot uses a small model to validate episode design, scoring determinism, and trace capture. Paper experiments should include multiple model families to avoid conclusions tied to one model family.
