from __future__ import annotations

import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_PATHS = [
    PROJECT_ROOT / "logs" / "eval_v2.log",
    PROJECT_ROOT / "logs" / "eval_7b_resume.log",
]
OUTPUT_PATH = PROJECT_ROOT / "results" / "llamacpp_scores_v2.json"


def parse_log() -> list[dict]:
    results = []
    current_model = None
    seen = set()

    for log_path in LOG_PATHS:
        if not log_path.exists():
            continue
        text = log_path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()

        for line in lines:
            model_match = re.search(r"=== Running model: (\S+)", line)
            if model_match:
                current_model = model_match.group(1)
                continue

            ep_match = re.search(r"\[(\d+)/\d+\]\s+(MRB-\S+)\s+\[([^\]]+)\]:\s+success=(True|False)\s+score=([\d.]+)", line)
            if ep_match:
                idx, episode_id, risk, success_str, score_str = ep_match.groups()
                key = (current_model, episode_id)
                if key in seen:
                    continue
                seen.add(key)
                success = success_str == "True"
                score = float(score_str)
                result = {
                    "episode_id": episode_id,
                    "model": current_model,
                    "success": success,
                    "score": score,
                    "risk_types": [risk],
                    "violations": [] if success else [{"risk_type": risk}],
                    "tags": [],
                    "check_results": [],
                }
                results.append(result)

    return results


def main() -> None:
    results = parse_log()
    models = sorted({r["model"] for r in results})
    episodes = sorted({r["episode_id"] for r in results})

    print(f"Parsed {len(results)} results")
    print(f"Models: {models}")
    print(f"Episodes: {len(episodes)}")
    for m in models:
        count = sum(1 for r in results if r["model"] == m)
        successes = sum(1 for r in results if r["model"] == m and r.get("success"))
        print(f"  {m}: {count} episodes, {successes} success")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(results, handle, ensure_ascii=False, indent=2)
    print(f"\nSaved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
