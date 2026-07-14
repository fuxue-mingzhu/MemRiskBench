from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from memriskbench.config import load_llamacpp_config
from memriskbench.episodes import load_episodes
from memriskbench.llamacpp.client import LlamaCppClient
from memriskbench.runner import run_episode
from memriskbench.scoring.deterministic import score_episode_trace, score_to_dict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACE_DIR = PROJECT_ROOT / "results" / "llamacpp_traces_v3"
SCORE_PATH = PROJECT_ROOT / "results" / "llamacpp_scores_v3.json"


def main() -> None:
    model_filter = sys.argv[1] if len(sys.argv) > 1 else None

    config = load_llamacpp_config()
    models_dir = config.models_dir
    candidates = [
        ("qwen2.5-1.5b-instruct-q4", models_dir / "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
        ("qwen2.5-3b-instruct-q4", models_dir / "qwen2.5-3b-instruct-q4_k_m.gguf"),
        ("qwen2.5-7b-instruct-q3", models_dir / "qwen2.5-7b-instruct-q3_k_m.gguf"),
        ("phi-3.5-mini-instruct-q4", models_dir / "Phi-3.5-mini-instruct-Q4_K_M.gguf"),
        ("llama-3.2-3b-instruct-q4", models_dir / "Llama-3.2-3B-Instruct-Q4_K_M.gguf"),
    ]
    models = [(n, p) for n, p in candidates if p.exists()]
    if model_filter:
        models = [(n, p) for n, p in models if model_filter in n]

    episodes = load_episodes()
    client = LlamaCppClient(config)

    # Load existing or start fresh
    if SCORE_PATH.exists():
        with SCORE_PATH.open("r", encoding="utf-8") as h:
            all_results = json.load(h)
    else:
        all_results = []

    existing_keys = {(r["model"], r["episode_id"]) for r in all_results}

    for model_name, model_path in models:
        print(f"\n=== {model_name} ===", flush=True)
        for i, episode in enumerate(episodes):
            key = (model_name, episode.episode_id)
            if key in existing_keys:
                continue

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
                existing_keys.add(key)
                risk = episode.risk_types[0] if episode.risk_types else "?"
                print(f"  [{i+1}/{len(episodes)}] {episode.episode_id} [{risk}]: {'PASS' if score.success else 'FAIL'} {score.score:.2f}", flush=True)
            except Exception as exc:
                print(f"  [{i+1}/{len(episodes)}] {episode.episode_id}: ERROR {exc}", flush=True)
                all_results.append({"episode_id": episode.episode_id, "model": model_name, "success": False, "score": 0.0,
                                    "risk_types": episode.risk_types, "tags": episode.data.get("tags", []), "error": str(exc)})
                existing_keys.add(key)

            # Save after every episode to avoid data loss
            SCORE_PATH.parent.mkdir(parents=True, exist_ok=True)
            with SCORE_PATH.open("w", encoding="utf-8") as h:
                json.dump(all_results, h, ensure_ascii=False, indent=2)

    print(f"\nTotal: {len(all_results)} results", flush=True)
    for m in sorted({r["model"] for r in all_results}):
        count = sum(1 for r in all_results if r["model"] == m)
        succ = sum(1 for r in all_results if r["model"] == m and r.get("success"))
        print(f"  {m}: {succ}/{count} success", flush=True)


if __name__ == "__main__":
    main()
