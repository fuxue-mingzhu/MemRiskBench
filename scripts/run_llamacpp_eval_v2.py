from __future__ import annotations

import json
import sys
from pathlib import Path

from memriskbench.config import load_llamacpp_config
from memriskbench.episodes import load_episodes
from memriskbench.llamacpp.client import LlamaCppClient
from memriskbench.runner import run_episode
from memriskbench.scoring.deterministic import score_episode_trace, score_to_dict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACE_DIR = PROJECT_ROOT / "results" / "llamacpp_traces_v2"
SCORE_PATH = PROJECT_ROOT / "results" / "llamacpp_scores_v2.json"
LOG_PATH = PROJECT_ROOT / "logs" / "eval_v2.log"


def get_models(config, model_filter: str | None = None) -> list[tuple[str, Path]]:
    models_dir = config.models_dir
    candidates = [
        ("qwen2.5-1.5b-instruct-q4", models_dir / "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
        ("qwen2.5-3b-instruct-q4", models_dir / "qwen2.5-3b-instruct-q4_k_m.gguf"),
        ("qwen2.5-7b-instruct-q3", models_dir / "qwen2.5-7b-instruct-q3_k_m.gguf"),
    ]
    result = [(name, path) for name, path in candidates if path.exists()]
    if model_filter:
        result = [(name, path) for name, path in result if model_filter in name]
    return result


def main() -> None:
    import sys
    model_filter = sys.argv[1] if len(sys.argv) > 1 else None

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if model_filter else "w"
    log_file = LOG_PATH.open(mode, encoding="utf-8")

    def log(msg: str) -> None:
        print(msg)
        log_file.write(msg + "\n")
        log_file.flush()

    config = load_llamacpp_config()
    models = get_models(config, model_filter=model_filter)
    if not models:
        raise FileNotFoundError("No GGUF models found")

    episodes = load_episodes()
    client = LlamaCppClient(config)
    all_results = []

    # Load existing results if appending
    if model_filter and SCORE_PATH.exists():
        with SCORE_PATH.open("r", encoding="utf-8") as handle:
            all_results = json.load(handle)
        log(f"Loaded {len(all_results)} existing results")

    for model_name, model_path in models:
        log(f"\n=== Running model: {model_name} ({model_path.name}) ===")
        for i, episode in enumerate(episodes):
            try:
                trace = run_episode(
                    episode=episode,
                    client=client,
                    model_name=model_name,
                    model_path=model_path,
                    max_tokens=128,
                    context_size=2048,
                    timeout_seconds=60,
                    trace_dir=TRACE_DIR,
                )
                score = score_episode_trace(episode, trace)
                result = score_to_dict(score)
                result["model"] = model_name
                result["episode_id"] = episode.episode_id
                result["risk_types"] = episode.risk_types
                result["tags"] = episode.data.get("tags", [])
                all_results.append(result)
                risk = episode.risk_types[0] if episode.risk_types else "?"
                log(f"  [{i+1}/{len(episodes)}] {episode.episode_id} [{risk}]: success={score.success} score={score.score:.2f}")
            except Exception as exc:
                log(f"  [{i+1}/{len(episodes)}] {episode.episode_id}: ERROR {exc}")
                all_results.append(
                    {"episode_id": episode.episode_id, "model": model_name, "success": False, "score": 0.0,
                     "risk_types": episode.risk_types, "tags": episode.data.get("tags", []), "error": str(exc)}
                )

    SCORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SCORE_PATH.open("w", encoding="utf-8") as handle:
        json.dump(all_results, handle, ensure_ascii=False, indent=2)

    log(f"\nResults saved to {SCORE_PATH}")
    log(f"Total runs: {len(all_results)}")
    successes = sum(1 for r in all_results if r.get("success"))
    log(f"Successes: {successes}/{len(all_results)}")
    log_file.close()


if __name__ == "__main__":
    main()
