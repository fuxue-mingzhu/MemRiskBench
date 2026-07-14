from __future__ import annotations

import json
import numpy as np
from pathlib import Path
from typing import Any

from memriskbench.subset_selection import (
    load_scores,
    compute_model_scores,
    SELECTION_METHODS,
    evaluate_subset,
    rank_models,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCORE_PATH = PROJECT_ROOT / "results" / "llamacpp_scores_v3.json"
OUTPUT_PATH = PROJECT_ROOT / "results" / "bootstrap_ci_v3.json"
N_BOOTSTRAP = 1000
SEED = 42


def bootstrap_subset_metrics(
    results: list[dict[str, Any]],
    method_fn,
    fraction: float,
    n_bootstrap: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> dict[str, list[float]]:
    """Bootstrap subset-selection stability.

    Each iteration resamples the *seed* of the subset selection method (i.e.
    its internal tie-break / random choice), NOT the full benchmark. The full
    120-episode benchmark is held fixed; the question being asked is "if the
    selection method's randomness differs, does the resulting subset still
    rank the models the same way?". This is the standard interpretation of
    subset-selection stability and what the paper reports as 95% CI.

    The previous implementation resampled the episode set with replacement
    before subsetting, which dropped ~37% of episodes on average and let the
    resampled smaller benchmark drive Spearman, distorting the reported CI.
    """
    episodes = sorted({r["episode_id"] for r in results})

    if not episodes:
        return {"spearman": [], "failure_coverage": [], "risk_coverage": [], "high_risk_detection": []}

    all_sp = []
    all_fc = []
    all_rc = []
    all_hrd = []

    for seed_i in range(n_bootstrap):
        subset = method_fn(results, fraction, seed=seed_i)
        if not subset:
            continue
        sr = evaluate_subset(results, subset, "bootstrap", fraction)

        all_sp.append(sr.model_ranking_correlation_spearman)
        all_fc.append(sr.failure_coverage)
        all_rc.append(sr.risk_coverage)
        all_hrd.append(sr.high_risk_detection)

    return {
        "spearman": all_sp,
        "failure_coverage": all_fc,
        "risk_coverage": all_rc,
        "high_risk_detection": all_hrd,
    }


def summarize(distributions: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    summary = {}
    for metric, values in distributions.items():
        arr = np.array(values)
        summary[metric] = {
            "mean": float(arr.mean()),
            "std": float(arr.std()),
            "ci_lower": float(np.percentile(arr, 2.5)),
            "ci_upper": float(np.percentile(arr, 97.5)),
            "median": float(np.median(arr)),
        }
    return summary


def main() -> None:
    results = load_scores(SCORE_PATH)
    models = sorted({r["model"] for r in results})
    episodes = sorted({r["episode_id"] for r in results})

    print(f"Models: {models}")
    print(f"Episodes: {len(episodes)}")
    print()

    full_scores = compute_model_scores(results)
    print(f"Model ranking: {rank_models(full_scores)}")
    for m in models:
        print(f"  {m}: {full_scores[m]:.4f}")
    print()

    all_output = []
    for fraction in [0.2, 0.3, 0.5]:
        print(f"\n=== Fraction: {fraction:.0%} ===")
        for method_name, method_fn in SELECTION_METHODS.items():
            print(f"  Bootstrapping {method_name}...")
            dists = bootstrap_subset_metrics(results, method_fn, fraction)
            summ = summarize(dists)
            entry = {
                "fraction": fraction,
                "method": method_name,
                **{f"{k}_{stat}": v for k, stats in summ.items() for stat, v in stats.items()},
            }
            all_output.append(entry)
            print(f"    spearman: {summ['spearman']['mean']:.3f} [{summ['spearman']['ci_lower']:.3f}, {summ['spearman']['ci_upper']:.3f}]")
            print(f"    fail_cov: {summ['failure_coverage']['mean']:.3f} [{summ['failure_coverage']['ci_lower']:.3f}, {summ['failure_coverage']['ci_upper']:.3f}]")
            print(f"    risk_cov: {summ['risk_coverage']['mean']:.3f} [{summ['risk_coverage']['ci_lower']:.3f}, {summ['risk_coverage']['ci_upper']:.3f}]")
            print(f"    hi_risk:  {summ['high_risk_detection']['mean']:.3f} [{summ['high_risk_detection']['ci_lower']:.3f}, {summ['high_risk_detection']['ci_upper']:.3f}]")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as h:
        json.dump(all_output, h, ensure_ascii=False, indent=2)
    print(f"\nSaved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
