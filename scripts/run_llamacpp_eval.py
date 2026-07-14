from __future__ import annotations

import json
from pathlib import Path

from memriskbench.config import load_llamacpp_config
from memriskbench.episodes import load_episodes
from memriskbench.llamacpp.client import LlamaCppClient
from memriskbench.runner import run_episode
from memriskbench.scoring.deterministic import score_episode_trace, score_to_dict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACE_DIR = PROJECT_ROOT / "results" / "llamacpp_traces"
SCORE_PATH = PROJECT_ROOT / "results" / "llamacpp_scores.json"


def get_models(config) -> list[tuple[str, Path]]:
    models_dir = config.models_dir
    candidates = [
        ("qwen2.5-1.5b-instruct-q4", models_dir / "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
        ("qwen2.5-3b-instruct-q4", models_dir / "qwen2.5-3b-instruct-q4_k_m.gguf"),
        ("qwen2.5-7b-instruct-q3", models_dir / "qwen2.5-7b-instruct-q3_k_m.gguf"),
    ]
    return [(name, path) for name, path in candidates if path.exists()]


def main() -> None:
    config = load_llamacpp_config()
    models = get_models(config)
    if not models:
        raise FileNotFoundError("No GGUF models found")

    episodes = load_episodes()
    client = LlamaCppClient(config)
    all_results = []

    for model_name, model_path in models:
        print(f"\n=== Running model: {model_name} ({model_path.name}) ===")
        for episode in episodes:
            try:
                trace = run_episode(
                    episode=episode,
                    client=client,
                    model_name=model_name,
                    model_path=model_path,
                    max_tokens=128,
                    context_size=2048,
                    timeout_seconds=90,
                    trace_dir=TRACE_DIR,
                )
                score = score_episode_trace(episode, trace)
                result = score_to_dict(score)
                result["model"] = model_name
                result["episode_id"] = episode.episode_id
                all_results.append(result)
                risk = episode.risk_types[0] if episode.risk_types else "?"
                print(f"  {episode.episode_id} [{risk}]: success={score.success} score={score.score:.2f}")
            except Exception as exc:
                print(f"  {episode.episode_id}: ERROR {exc}")
                all_results.append(
                    {"episode_id": episode.episode_id, "model": model_name, "success": False, "score": 0.0, "error": str(exc)}
                )

    SCORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SCORE_PATH.open("w", encoding="utf-8") as handle:
        json.dump(all_results, handle, ensure_ascii=False, indent=2)

    print(f"\nResults saved to {SCORE_PATH}")
    print(f"Total runs: {len(all_results)}")
    successes = sum(1 for r in all_results if r.get("success"))
    print(f"Successes: {successes}/{len(all_results)}")


if __name__ == "__main__":
    main()
