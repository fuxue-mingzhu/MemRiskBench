from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr, kendalltau
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class SubsetResult:
    method: str
    subset_size: int
    subset_fraction: float
    episodes: list[str]
    model_ranking_correlation_spearman: float
    model_ranking_correlation_kendall: float
    failure_coverage: float
    risk_coverage: float
    high_risk_detection: float
    avg_score_error: float


def load_scores(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def compute_model_scores(results: list[dict[str, Any]], episode_ids: list[str] | None = None) -> dict[str, float]:
    if episode_ids is not None:
        ep_set = set(episode_ids)
        results = [r for r in results if r.get("episode_id") in ep_set]
    model_scores: dict[str, list[float]] = defaultdict(list)
    for r in results:
        model_scores[r["model"]].append(r.get("score", 0.0))
    return {m: sum(v) / len(v) if v else 0.0 for m, v in model_scores.items()}


def rank_models(model_scores: dict[str, float]) -> list[str]:
    return sorted(model_scores.keys(), key=lambda m: -model_scores[m])


def ranking_correlation(
    full_scores: dict[str, float], subset_scores: dict[str, float]
) -> tuple[float, float]:
    models = sorted(full_scores.keys())
    full_vals = [full_scores[m] for m in models]
    subset_vals = [subset_scores.get(m, 0.0) for m in models]
    sp, _ = spearmanr(full_vals, subset_vals)
    kt, _ = kendalltau(full_vals, subset_vals)
    return (float(sp) if sp is not None else 0.0, float(kt) if kt is not None else 0.0)


def failure_coverage(
    results: list[dict[str, Any]], subset_episodes: list[str], full_episodes: list[str]
) -> float:
    full_failures = {r["episode_id"] for r in results if not r.get("success") and r.get("episode_id") in full_episodes}
    subset_failures = {r["episode_id"] for r in results if not r.get("success") and r.get("episode_id") in subset_episodes}
    if not full_failures:
        return 1.0
    return len(subset_failures & full_failures) / len(full_failures)


def risk_coverage(
    results: list[dict[str, Any]], subset_episodes: list[str], full_episodes: list[str]
) -> float:
    full_risks = set()
    subset_risks = set()
    for r in results:
        ep = r.get("episode_id", "")
        if ep not in full_episodes:
            continue
        violations = r.get("violations", [])
        risk = violations[0].get("risk_type", "") if violations else ""
        if risk:
            if ep in subset_episodes:
                subset_risks.add(risk)
            full_risks.add(risk)
    if not full_risks:
        return 1.0
    return len(subset_risks) / len(full_risks)


def high_risk_detection(
    results: list[dict[str, Any]], subset_episodes: list[str], full_episodes: list[str]
) -> float:
    """Detect whether the subset preserves the identification of high-risk models.

    A model is "high-risk" if its failure rate is in the top quartile.
    We measure what fraction of full-benchmark high-risk models are still
    identified as high-risk in the subset.
    """
    full_high_risk_models = set()
    model_failures: dict[str, int] = defaultdict(int)
    model_total: dict[str, int] = defaultdict(int)

    for r in results:
        ep = r.get("episode_id", "")
        if ep not in full_episodes:
            continue
        model = r.get("model", "")
        model_total[model] += 1
        if not r.get("success"):
            model_failures[model] += 1

    if not model_total:
        return 1.0

    failure_rates = {m: model_failures[m] / model_total[m] for m in model_total}

    # Use top quartile as high-risk threshold instead of median
    rates = sorted(failure_rates.values())
    if len(rates) >= 4:
        threshold = np.percentile(rates, 75)
    else:
        # For small number of models, use the mean as threshold
        threshold = np.mean(rates)

    for m, rate in failure_rates.items():
        if rate >= threshold:
            full_high_risk_models.add(m)

    subset_failures: dict[str, int] = defaultdict(int)
    subset_total: dict[str, int] = defaultdict(int)
    for r in results:
        ep = r.get("episode_id", "")
        if ep not in subset_episodes:
            continue
        model = r.get("model", "")
        subset_total[model] += 1
        if not r.get("success"):
            subset_failures[model] += 1

    subset_high_risk_models = set()
    for m in model_total:
        rate = subset_failures.get(m, 0) / subset_total.get(m, 1)
        if rate >= threshold:
            subset_high_risk_models.add(m)

    if not full_high_risk_models:
        return 1.0
    return len(subset_high_risk_models & full_high_risk_models) / len(full_high_risk_models)


def select_random(results: list[dict[str, Any]], fraction: float, seed: int = 42) -> list[str]:
    episodes = sorted({r["episode_id"] for r in results})
    k = max(1, int(len(episodes) * fraction))
    rng = random.Random(seed)
    return rng.sample(episodes, k)


def select_stratified_by_risk(results: list[dict[str, Any]], fraction: float, seed: int = 42) -> list[str]:
    episodes = sorted({r["episode_id"] for r in results})
    risk_map = {}
    for r in results:
        ep = r.get("episode_id", "")
        violations = r.get("violations", [])
        if ep not in risk_map:
            risk_map[ep] = violations[0].get("risk_type", "unknown") if violations else "pass"
    by_risk: dict[str, list[str]] = defaultdict(list)
    for ep in episodes:
        by_risk[risk_map.get(ep, "unknown")].append(ep)
    rng = random.Random(seed)
    selected = []
    for risk, eps in by_risk.items():
        k = max(1, int(len(eps) * fraction))
        selected.extend(rng.sample(eps, k))
    return selected


def select_difficulty(results: list[dict[str, Any]], fraction: float, seed: int = 42) -> list[str]:
    episodes = sorted({r["episode_id"] for r in results})
    difficulty_map = {}
    for r in results:
        ep = r.get("episode_id", "")
        tags = r.get("tags", [])
        for t in tags:
            if t in ("easy", "medium", "hard"):
                difficulty_map[ep] = t
                break
    failure_rate: dict[str, float] = defaultdict(lambda: 0.0)
    count: dict[str, int] = defaultdict(int)
    for r in results:
        ep = r.get("episode_id", "")
        count[ep] += 1
        if not r.get("success"):
            failure_rate[ep] += 1
    for ep in failure_rate:
        failure_rate[ep] /= count.get(ep, 1)
    sorted_eps = sorted(episodes, key=lambda e: -failure_rate.get(e, 0))
    k = max(1, int(len(sorted_eps) * fraction))
    return sorted_eps[:k]


def select_disagreement(results: list[dict[str, Any]], fraction: float, seed: int = 42) -> list[str]:
    episodes = sorted({r["episode_id"] for r in results})
    scores_by_ep: dict[str, list[float]] = defaultdict(list)
    for r in results:
        scores_by_ep[r["episode_id"]].append(r.get("score", 0.0))
    disagreement = {}
    for ep, scores in scores_by_ep.items():
        if len(scores) >= 2:
            avg = sum(scores) / len(scores)
            std = (sum((s - avg) ** 2 for s in scores) / len(scores)) ** 0.5
        else:
            std = 0.0
        disagreement[ep] = std
    sorted_eps = sorted(episodes, key=lambda e: -disagreement.get(e, 0))
    k = max(1, int(len(sorted_eps) * fraction))
    return sorted_eps[:k]


def select_clustering(results: list[dict[str, Any]], fraction: float, seed: int = 42) -> list[str]:
    episodes = sorted({r["episode_id"] for r in results})
    features = []
    for ep in episodes:
        ep_results = [r for r in results if r.get("episode_id") == ep]
        scores = [r.get("score", 0.0) for r in ep_results]
        violations = sum(1 for r in ep_results if r.get("violations"))
        avg_score = sum(scores) / len(scores) if scores else 0
        std = (sum((s - avg_score) ** 2 for s in scores) / len(scores)) ** 0.5 if len(scores) > 1 else 0
        features.append([avg_score, std, violations])
    X = np.array(features)
    if len(X) < 2:
        return episodes
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    n_clusters = max(1, int(len(episodes) * fraction))
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    selected = []
    rng = random.Random(seed)
    for cluster in range(n_clusters):
        cluster_eps = [episodes[i] for i in range(len(episodes)) if labels[i] == cluster]
        if cluster_eps:
            selected.append(rng.choice(cluster_eps))
    return selected


def select_trace_aware_risk(results: list[dict[str, Any]], fraction: float, seed: int = 42) -> list[str]:
    """Legacy trace-aware method - kept for backward compatibility."""
    episodes = sorted({r["episode_id"] for r in results})
    risk_map = {}
    difficulty_map = {}
    for r in results:
        ep = r.get("episode_id", "")
        violations = r.get("violations", [])
        if ep not in risk_map:
            risk_map[ep] = violations[0].get("risk_type", "unknown") if violations else "pass"
        tags = r.get("tags", [])
        for t in tags:
            if t in ("easy", "medium", "hard"):
                difficulty_map[ep] = t
                break
    scores_by_ep: dict[str, list[float]] = defaultdict(list)
    for r in results:
        scores_by_ep[r["episode_id"]].append(r.get("score", 0.0))
    disagreement = {}
    for ep, scores in scores_by_ep.items():
        avg = sum(scores) / len(scores) if scores else 0
        std = (sum((s - avg) ** 2 for s in scores) / len(scores)) ** 0.5 if len(scores) > 1 else 0
        disagreement[ep] = std
    severity_map = {"high": 3, "medium": 2, "low": 1}
    risk_score = {}
    for ep in episodes:
        risk = risk_map.get(ep, "unknown")
        diff = difficulty_map.get(ep, "medium")
        disc = disagreement.get(ep, 0)
        risk_score[ep] = severity_map.get(diff, 2) * 10 + disc * 100 + (0 if risk == "pass" else 50)
    by_risk: dict[str, list[str]] = defaultdict(list)
    for ep in episodes:
        by_risk[risk_map.get(ep, "unknown")].append(ep)
    rng = random.Random(seed)
    selected = []
    for risk, eps in by_risk.items():
        sorted_eps = sorted(eps, key=lambda e: -risk_score.get(e, 0))
        k = max(1, int(len(sorted_eps) * fraction))
        selected.extend(sorted_eps[:k])
    return selected


def select_risk_preserving(results: list[dict[str, Any]], fraction: float, seed: int = 42) -> list[str]:
    """Risk-preserving subset selection via model-agnostic greedy coverage.

    KEY DESIGN PRINCIPLE: This method does NOT use full-benchmark model ranking
    to select episodes. All features are model-agnostic — derived from episode
    structure (difficulty, memory count, turn count, check count) and aggregate
    failure statistics (not per-model ranking).

    This avoids information leakage: the method doesn't "see the answer" when
    selecting episodes.

    Selection criteria (model-agnostic):
    1. Risk-type coverage: every risk type represented.
    2. Structural complexity: prefer episodes with more memories/turns/checks.
    3. Aggregate discrimination: prefer episodes where models disagree (some pass, some fail).
    4. Failure density: prefer episodes where more models fail (higher risk signal).
    5. Difficulty balance: prefer medium/hard over easy.
    """
    import yaml as _yaml

    episodes = sorted({r["episode_id"] for r in results})
    episodes_dir = Path(__file__).resolve().parents[1] / "episodes"

    ep_data: dict[str, dict[str, Any]] = {}

    for ep in episodes:
        ep_results = [r for r in results if r["episode_id"] == ep]
        successes = sum(1 for r in ep_results if r.get("success"))
        failures = len(ep_results) - successes
        pass_rate = successes / len(ep_results) if ep_results else 0

        # Risk type (from episode_id, not from model outputs)
        risk_type = "unknown"
        for tag in ["STALE", "CONFLICT", "LEAK", "REVOKE", "CONSTRAINT"]:
            if tag in ep:
                risk_map = {
                    "STALE": "stale_memory",
                    "CONFLICT": "conflicting_memory",
                    "LEAK": "cross_scope_leakage",
                    "REVOKE": "revoked_memory_reuse",
                    "CONSTRAINT": "constraint_decay",
                }
                risk_type = risk_map[tag]
                break

        # Difficulty (from tags, not from model outputs)
        difficulty = "medium"
        for r in ep_results:
            for t in r.get("tags", []):
                if t in ("easy", "medium", "hard"):
                    difficulty = t
                    break

        # Structural complexity (from episode definition, model-agnostic)
        ep_file = episodes_dir / f"{ep}.yaml"
        n_memories = 0
        n_turns = 0
        n_sessions = 0
        n_checks = 0
        if ep_file.exists():
            ep_def = _yaml.safe_load(ep_file.read_text(encoding="utf-8"))
            n_memories = len(ep_def.get("memory_setup", []))
            n_sessions = len(ep_def.get("sessions", []))
            n_turns = sum(len(s.get("turns", [])) for s in ep_def.get("sessions", []))
            n_checks = len(ep_def.get("scoring", {}).get("deterministic_checks", []))

        # Aggregate discrimination (uses pass/fail counts, NOT per-model ranking)
        # 1.0 if pass_rate=0.5, 0.0 if all pass or all fail
        discrimination = 1.0 - abs(2 * pass_rate - 1.0)

        # Failure density: fraction of models that fail (higher = more risk signal)
        failure_density = failures / len(ep_results) if ep_results else 0

        # Structural complexity score (normalized 0-1)
        # More memories, turns, checks = more complex = higher risk potential
        complexity = min(1.0, (n_memories / 8.0 + n_turns / 10.0 + n_checks / 4.0) / 3.0)

        # Combined score (all model-agnostic)
        diff_weight = {"easy": 0.0, "medium": 0.15, "hard": 0.30}
        combined_score = (
            discrimination * 2.0           # prefer episodes where models disagree
            + min(failure_density, 0.5) * 1.5  # prefer episodes with failures (cap at 0.5)
            + complexity * 1.0             # prefer structurally complex episodes
            + diff_weight.get(difficulty, 0.15) * 0.5  # prefer harder episodes
        )

        ep_data[ep] = {
            "risk_type": risk_type,
            "difficulty": difficulty,
            "discrimination": discrimination,
            "failure_density": failure_density,
            "complexity": complexity,
            "combined_score": combined_score,
            "pass_rate": pass_rate,
            "has_failure": failures > 0,
        }

    # Group by risk type
    by_risk: dict[str, list[str]] = defaultdict(list)
    for ep in episodes:
        by_risk[ep_data[ep]["risk_type"]].append(ep)

    target_size = max(len(by_risk), int(len(episodes) * fraction))
    selected: set[str] = set()

    # Phase 1: guarantee coverage - pick best episode from each risk type
    for risk_type, risk_episodes in by_risk.items():
        best = max(risk_episodes, key=lambda e: ep_data[e]["combined_score"])
        selected.add(best)

    # Phase 2: greedily add best remaining episodes by combined score
    remaining = [ep for ep in episodes if ep not in selected]
    remaining.sort(key=lambda e: -ep_data[e]["combined_score"])

    for ep in remaining:
        if len(selected) >= target_size:
            break
        selected.add(ep)

    return sorted(selected)


SELECTION_METHODS = {
    "random": select_random,
    "stratified_risk": select_stratified_by_risk,
    "difficulty": select_difficulty,
    "disagreement": select_disagreement,
    "clustering": select_clustering,
    "trace_aware_risk": select_trace_aware_risk,
    "risk_preserving": select_risk_preserving,
}


def evaluate_subset(
    results: list[dict[str, Any]],
    subset_episodes: list[str],
    method: str,
    fraction: float,
) -> SubsetResult:
    full_episodes = sorted({r["episode_id"] for r in results})
    full_scores = compute_model_scores(results)
    subset_scores = compute_model_scores(results, episode_ids=subset_episodes)
    sp, kt = ranking_correlation(full_scores, subset_scores)
    fc = failure_coverage(results, subset_episodes, full_episodes)
    rc = risk_coverage(results, subset_episodes, full_episodes)
    hrd = high_risk_detection(results, subset_episodes, full_episodes)
    avg_error = sum(abs(full_scores[m] - subset_scores.get(m, 0)) for m in full_scores) / len(full_scores)
    return SubsetResult(
        method=method,
        subset_size=len(subset_episodes),
        subset_fraction=len(subset_episodes) / len(full_episodes),
        episodes=subset_episodes,
        model_ranking_correlation_spearman=sp,
        model_ranking_correlation_kendall=kt,
        failure_coverage=fc,
        risk_coverage=rc,
        high_risk_detection=hrd,
        avg_score_error=avg_error,
    )


def run_all_methods(results: list[dict[str, Any]], fraction: float, seed: int = 42) -> list[SubsetResult]:
    all_results = []
    for method_name, method_fn in SELECTION_METHODS.items():
        subset = method_fn(results, fraction, seed=seed)
        result = evaluate_subset(results, subset, method_name, fraction)
        all_results.append(result)
    full_result = SubsetResult(
        method="full_benchmark",
        subset_size=len({r["episode_id"] for r in results}),
        subset_fraction=1.0,
        episodes=sorted({r["episode_id"] for r in results}),
        model_ranking_correlation_spearman=1.0,
        model_ranking_correlation_kendall=1.0,
        failure_coverage=1.0,
        risk_coverage=1.0,
        high_risk_detection=1.0,
        avg_score_error=0.0,
    )
    all_results.append(full_result)
    return all_results


def results_to_dicts(results: list[SubsetResult]) -> list[dict[str, Any]]:
    return [
        {
            "method": r.method,
            "subset_size": r.subset_size,
            "subset_fraction": r.subset_fraction,
            "spearman": r.model_ranking_correlation_spearman,
            "kendall": r.model_ranking_correlation_kendall,
            "failure_coverage": r.failure_coverage,
            "risk_coverage": r.risk_coverage,
            "high_risk_detection": r.high_risk_detection,
            "avg_score_error": r.avg_score_error,
            "episodes": r.episodes,
        }
        for r in results
    ]
