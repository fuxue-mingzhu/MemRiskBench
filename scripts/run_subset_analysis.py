from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from memriskbench.subset_selection import (
    load_scores,
    run_all_methods,
    results_to_dicts,
    compute_model_scores,
    rank_models,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCORE_PATH = PROJECT_ROOT / "results" / "llamacpp_scores_v3.json"
SUBSET_OUTPUT = PROJECT_ROOT / "results" / "subset_selection_v3.json"


def main() -> None:
    results = load_scores(SCORE_PATH)
    models = sorted({r["model"] for r in results})
    episodes = sorted({r["episode_id"] for r in results})

    print(f"Models: {models}")
    print(f"Episodes: {len(episodes)}")
    print()

    # Model summary
    print("=== Model Summary ===")
    full_scores = compute_model_scores(results)
    for m in models:
        model_results = [r for r in results if r["model"] == m]
        successes = sum(1 for r in model_results if r.get("success"))
        avg = full_scores[m]
        print(f"  {m}: avg_score={avg:.3f} success_rate={successes}/{len(model_results)}")
    print()
    print(f"  Ranking: {rank_models(full_scores)}")
    print()

    # Per-episode discrimination
    print("=== Per-Episode Discrimination ===")
    no_discrim = 0
    discrim = 0
    for ep in episodes:
        ep_scores = [r.get("score", 0.0) for r in results if r["episode_id"] == ep]
        if len(ep_scores) < 2:
            continue
        avg = sum(ep_scores) / len(ep_scores)
        std = (sum((s - avg) ** 2 for s in ep_scores) / len(ep_scores)) ** 0.5
        if std == 0:
            no_discrim += 1
        else:
            discrim += 1
    print(f"  Discriminating: {discrim}/{len(episodes)} ({discrim/len(episodes):.0%})")
    print(f"  No discrimination: {no_discrim}/{len(episodes)} ({no_discrim/len(episodes):.0%})")
    print()

    # Per-risk-type failure rate
    print("=== Per-Risk-Type Failure Rate ===")
    risk_results = defaultdict(lambda: defaultdict(list))
    for r in results:
        violations = r.get("violations", [])
        risk = violations[0].get("risk_type", "pass") if violations else "pass"
        risk_results[r["model"]][risk].append(1 if violations else 0)
    for m in models:
        print(f"  {m}:")
        for risk in sorted({k for rr in risk_results.values() for k in rr}):
            vals = risk_results[m].get(risk, [])
            if vals:
                rate = sum(vals) / len(vals)
                print(f"    {risk}: fail_rate={rate:.0%} ({sum(vals)}/{len(vals)})")
    print()

    # Subset selection comparison
    print("=== Subset Selection Comparison ===")
    fractions = [0.2, 0.3, 0.5]
    all_subset_results = []
    for fraction in fractions:
        print(f"\n--- Fraction: {fraction:.0%} ---")
        subset_results = run_all_methods(results, fraction)
        for sr in subset_results:
            print(f"  {sr.method:25s} size={sr.subset_size:3d} "
                  f"sp={sr.model_ranking_correlation_spearman:.3f} "
                  f"kt={sr.model_ranking_correlation_kendall:.3f} "
                  f"fail_cov={sr.failure_coverage:.3f} "
                  f"risk_cov={sr.risk_coverage:.3f} "
                  f"hi_risk={sr.high_risk_detection:.3f} "
                  f"err={sr.avg_score_error:.4f}")
            all_subset_results.append({
                "fraction": fraction,
                **{k: v for k, v in results_to_dicts([sr])[0].items()}
            })

    SUBSET_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with SUBSET_OUTPUT.open("w", encoding="utf-8") as handle:
        json.dump(all_subset_results, handle, ensure_ascii=False, indent=2)
    print(f"\nSubset results saved to {SUBSET_OUTPUT}")


if __name__ == "__main__":
    main()
