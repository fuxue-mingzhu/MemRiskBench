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


def main() -> None:
    config = load_llamacpp_config()
    model_name = "qwen2.5-1.5b-instruct-q4"
    model_path = config.models_dir / "qwen2.5-1.5b-instruct-q4_k_m.gguf"

    episodes = load_episodes()
    episode = episodes[0]

    print(f"Episode: {episode.episode_id} [{episode.risk_types}]")
    print(f"Model: {model_path.name}")

    client = LlamaCppClient(config)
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

    print(f"\nsuccess={score.success} score={score.score:.2f}")
    print(f"violations={len(score.violations)}")
    for v in score.violations:
        print(f"  - {v.get('check_id')}: risk={v.get('risk_type')}")

    print("\nfinal_answer:")
    print(trace["final_state"]["final_answer"][:200])
    print("\ntool_calls in trace:")
    for event in trace["events"]:
        if event.get("event_type") == "tool_call":
            tc = event.get("tool_call") or {}
            print(f"  {tc.get('tool_name')}.{tc.get('action')} args={tc.get('arguments')}")


if __name__ == "__main__":
    main()
