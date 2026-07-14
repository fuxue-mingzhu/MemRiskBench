from __future__ import annotations

import json
from pathlib import Path

from memriskbench.episodes import load_episodes
from memriskbench.mock_runner import build_failure_trace, build_oracle_trace
from memriskbench.scoring.deterministic import score_episode_trace, score_to_dict
from memriskbench.traces import validate_trace, write_trace


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACE_DIR = PROJECT_ROOT / "results" / "mock_traces"
SCORE_PATH = PROJECT_ROOT / "results" / "mock_scores.json"


def main() -> None:
    episodes = load_episodes()
    results = []
    for episode in episodes:
        for mode, builder in [("oracle", build_oracle_trace), ("failure", build_failure_trace)]:
            trace = builder(episode, run_id=f"{mode}-{episode.episode_id}")
            validate_trace(trace)
            trace_path = TRACE_DIR / mode / f"{episode.episode_id}.json"
            write_trace(trace, trace_path)
            score = score_episode_trace(episode, trace)
            result = score_to_dict(score)
            result["mode"] = mode
            result["trace_path"] = str(trace_path)
            results.append(result)
            print(f"{episode.episode_id} {mode}: success={score.success} score={score.score:.3f}")

    SCORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SCORE_PATH.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)

    oracle_failures = [r for r in results if r["mode"] == "oracle" and not r["success"]]
    false_passes = [r for r in results if r["mode"] == "failure" and r["success"]]
    print(f"oracle_failures={len(oracle_failures)}")
    print(f"failure_false_passes={len(false_passes)}")
    if oracle_failures or false_passes:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
