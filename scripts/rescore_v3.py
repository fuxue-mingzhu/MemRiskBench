"""Re-score all 600 existing traces against the *fixed* episode definitions.

After `fix_truncation.py` rewrites 20 episode expected values to drop the
"label: value" prefix, the existing trace JSONs in
`results/llamacpp_traces_v3/<model>/<ep>.json` are unchanged, but the
deterministic checks against them now resolve to "did the model emit the
correct value?" rather than "did the model emit a literal label+value?".

This script re-runs `score_episode_trace` on every (model, episode) pair and
overwrites `results/llamacpp_scores_v3.json` with the new scores.

The five model traces are already on disk; no llama.cpp inference is needed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from memriskbench.episodes import load_episode
from memriskbench.scoring.deterministic import score_episode_trace, score_to_dict


TRACE_ROOT = PROJECT_ROOT / "results" / "llamacpp_traces_v3"
SCORE_OUT = PROJECT_ROOT / "results" / "llamacpp_scores_v3.json"


def main() -> None:
    if not TRACE_ROOT.exists():
        raise SystemExit(f"trace root not found: {TRACE_ROOT}")

    all_results: list[dict] = []
    model_dirs = sorted(p for p in TRACE_ROOT.iterdir() if p.is_dir())
    for model_dir in model_dirs:
        model_name = model_dir.name
        for trace_path in sorted(model_dir.glob("*.json")):
            episode_id = trace_path.stem
            try:
                episode = load_episode(PROJECT_ROOT / "episodes" / f"{episode_id}.yaml")
            except Exception as exc:
                print(f"  [skip] {model_name}/{episode_id}: load failed: {exc}")
                continue
            try:
                trace = json.loads(trace_path.read_text(encoding="utf-8"))
                score = score_episode_trace(episode, trace)
            except Exception as exc:
                print(f"  [skip] {model_name}/{episode_id}: score failed: {exc}")
                continue
            result = score_to_dict(score)
            result["model"] = model_name
            result["episode_id"] = episode_id
            result["risk_types"] = episode.risk_types
            result["tags"] = episode.data.get("tags", [])
            all_results.append(result)

    SCORE_OUT.parent.mkdir(parents=True, exist_ok=True)
    SCORE_OUT.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")

    from collections import Counter
    print(f"Total: {len(all_results)} results")
    c = Counter(r["model"] for r in all_results)
    for m in sorted(c):
        succ = sum(1 for r in all_results if r["model"] == m and r.get("success"))
        print(f"  {m}: {succ}/{c[m]} success")
    print(f"Saved to {SCORE_OUT}")


if __name__ == "__main__":
    main()
