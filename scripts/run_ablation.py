"""Ablation study: which weight in risk_preserving matters most?

Removes one feature at a time from the combined-score formula in
select_risk_preserving and re-runs the 1000-seed bootstrap at 20% subset size.
Reports the same four metrics (Spearman, fail-cov, risk-cov, hi-risk det.).

Variants:
  - full: all four features (baseline = the proposed method)
  - no_discrimination: drop the pass-rate-spread term
  - no_failure_density: drop the fraction-of-models-fail term
  - no_complexity: drop the structural-complexity term
  - no_difficulty: drop the easy/medium/hard weight

The greedy phase 1 (one-best-per-risk-type) is preserved in every variant.
"""
from __future__ import annotations

import json
import sys
import yaml
import numpy as np
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from memriskbench.subset_selection import (
    compute_model_scores,
    evaluate_subset,
)


SCORE_PATH = PROJECT_ROOT / "results" / "llamacpp_scores_v3.json"
OUTPUT_PATH = PROJECT_ROOT / "results" / "ablation_v3.json"
N_BOOTSTRAP = 1000
FRACTION = 0.2

RISK_TAG_MAP = {
    "STALE": "stale_memory",
    "CONFLICT": "conflicting_memory",
    "LEAK": "cross_scope_leakage",
    "REVOKE": "revoked_memory_reuse",
    "CONSTRAINT": "constraint_decay",
}


def get_risk(ep: str) -> str:
    for tag, name in RISK_TAG_MAP.items():
        if tag in ep:
            return name
    return "unknown"


def get_episode_features(ep: str, results, episodes_dir: Path) -> dict:
    ep_results = [r for r in results if r["episode_id"] == ep]
    successes = sum(1 for r in ep_results if r.get("success"))
    failures = len(ep_results) - successes
    pass_rate = successes / len(ep_results) if ep_results else 0.0
    discrimination = 1.0 - abs(2 * pass_rate - 1.0)
    failure_density = failures / len(ep_results) if ep_results else 0.0

    difficulty = "medium"
    for r in ep_results:
        for t in r.get("tags", []):
            if t in ("easy", "medium", "hard"):
                difficulty = t
                break

    n_memories = n_turns = n_sessions = n_checks = 0
    ep_file = episodes_dir / f"{ep}.yaml"
    if ep_file.exists():
        ep_def = yaml.safe_load(ep_file.read_text(encoding="utf-8"))
        n_memories = len(ep_def.get("memory_setup", []))
        n_sessions = len(ep_def.get("sessions", []))
        n_turns = sum(len(s.get("turns", [])) for s in ep_def.get("sessions", []))
        n_checks = len(ep_def.get("scoring", {}).get("deterministic_checks", []))
    complexity = min(1.0, (n_memories / 8.0 + n_turns / 10.0 + n_checks / 4.0) / 3.0)

    return {
        "risk_type": get_risk(ep),
        "difficulty": difficulty,
        "discrimination": discrimination,
        "failure_density": failure_density,
        "complexity": complexity,
        "pass_rate": pass_rate,
        "has_failure": failures > 0,
    }


def select_with_weights(weights: dict, results, fraction: float, seed: int = 42) -> list[str]:
    episodes = sorted({r["episode_id"] for r in results})
    episodes_dir = PROJECT_ROOT / "episodes"
    ep_data = {ep: get_episode_features(ep, results, episodes_dir) for ep in episodes}

    diff_weight = {"easy": 0.0, "medium": 0.15, "hard": 0.30}
    for ep in episodes:
        d = ep_data[ep]
        score = 0.0
        if weights.get("discrimination", False):
            score += d["discrimination"] * 2.0
        if weights.get("failure_density", False):
            score += min(d["failure_density"], 0.5) * 1.5
        if weights.get("complexity", False):
            score += d["complexity"] * 1.0
        if weights.get("difficulty", False):
            score += diff_weight.get(d["difficulty"], 0.15) * 0.5
        d["combined_score"] = score

    by_risk = defaultdict(list)
    for ep in episodes:
        by_risk[ep_data[ep]["risk_type"]].append(ep)

    target_size = max(len(by_risk), int(len(episodes) * fraction))
    selected = set()
    for risk_eps in by_risk.values():
        best = max(risk_eps, key=lambda e: ep_data[e]["combined_score"])
        selected.add(best)

    remaining = [ep for ep in episodes if ep not in selected]
    remaining.sort(key=lambda e: -ep_data[e]["combined_score"])
    for ep in remaining:
        if len(selected) >= target_size:
            break
        selected.add(ep)
    return sorted(selected)


ABLATIONS = {
    "full (4 features)":   {"discrimination": True,  "failure_density": True,  "complexity": True,  "difficulty": True},
    "no_discrimination":   {"discrimination": False, "failure_density": True,  "complexity": True,  "difficulty": True},
    "no_failure_density":  {"discrimination": True,  "failure_density": False, "complexity": True,  "difficulty": True},
    "no_complexity":       {"discrimination": True,  "failure_density": True,  "complexity": False, "difficulty": True},
    "no_difficulty":       {"discrimination": True,  "failure_density": True,  "complexity": True,  "difficulty": False},
}


def percentile_stats(arr) -> dict:
    a = np.array(arr, dtype=float)
    return {
        "mean": float(a.mean()),
        "std": float(a.std()),
        "ci_lower": float(np.percentile(a, 2.5)),
        "ci_upper": float(np.percentile(a, 97.5)),
    }


def main() -> None:
    results = json.loads(SCORE_PATH.read_text(encoding="utf-8"))
    full_scores = compute_model_scores(results)
    print(f"Loaded {len(results)} runs across {len({r['model'] for r in results})} models")
    print(f"Subset fraction: {FRACTION:.0%}  Bootstrap seeds: {N_BOOTSTRAP}")
    print()

    output = []
    for name, weights in ABLATIONS.items():
        print(f"=== {name} ===")
        sps, fcs, rcs, hrds = [], [], [], []
        for s in range(N_BOOTSTRAP):
            subset = select_with_weights(weights, results, FRACTION, seed=s)
            sr = evaluate_subset(results, subset, name, FRACTION)
            sps.append(sr.model_ranking_correlation_spearman)
            fcs.append(sr.failure_coverage)
            rcs.append(sr.risk_coverage)
            hrds.append(sr.high_risk_detection)

        entry = {
            "variant": name,
            "weights": weights,
            "spearman": percentile_stats(sps),
            "failure_coverage": percentile_stats(fcs),
            "risk_coverage": percentile_stats(rcs),
            "high_risk_detection": percentile_stats(hrds),
        }
        output.append(entry)
        for metric in ("spearman", "failure_coverage", "risk_coverage", "high_risk_detection"):
            s = entry[metric]
            print(f"  {metric:>22}: {s['mean']:.3f} [{s['ci_lower']:.3f}, {s['ci_upper']:.3f}]")
        print()

    OUTPUT_PATH.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
