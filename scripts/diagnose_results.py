from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from scipy.stats import spearmanr, kendalltau


PROJECT_ROOT = Path(__file__).resolve().parents[1]
V3_SCORE_PATH = PROJECT_ROOT / "results" / "llamacpp_scores_v3.json"
LEGACY_SCORE_PATH = PROJECT_ROOT / "results" / "llamacpp_scores.json"
SCORE_PATH = V3_SCORE_PATH if V3_SCORE_PATH.exists() else LEGACY_SCORE_PATH


def main() -> None:
    print(f"Using scores: {SCORE_PATH.relative_to(PROJECT_ROOT)}")
    with SCORE_PATH.open("r", encoding="utf-8") as handle:
        results = json.load(handle)

    models = sorted({r["model"] for r in results})
    episodes = sorted({r["episode_id"] for r in results})

    print(f"models: {models}")
    print(f"episodes: {len(episodes)}")
    print()

    model_scores = defaultdict(list)
    model_success = defaultdict(int)
    model_total = defaultdict(int)
    for r in results:
        m = r["model"]
        model_scores[m].append(r.get("score", 0.0))
        model_total[m] += 1
        if r.get("success"):
            model_success[m] += 1

    print("=== Model Summary ===")
    for m in models:
        scores = model_scores[m]
        avg = sum(scores) / len(scores) if scores else 0
        sr = model_success[m] / model_total[m] if model_total[m] else 0
        print(f"  {m}: avg_score={avg:.3f} success_rate={sr:.2%} ({model_success[m]}/{model_total[m]})")
    print()

    print("=== Per-Episode Disagreement ===")
    print("(std across models = 0 means no discrimination)")
    no_discrim = []
    for ep in episodes:
        ep_scores = [r.get("score", 0.0) for r in results if r["episode_id"] == ep and r["model"] in models]
        if len(ep_scores) < 2:
            continue
        avg = sum(ep_scores) / len(ep_scores)
        std = (sum((s - avg) ** 2 for s in ep_scores) / len(ep_scores)) ** 0.5
        risk = "?"
        for r in results:
            if r["episode_id"] == ep:
                violations = r.get("violations", [])
                if violations:
                    risk = violations[0].get("risk_type", "?")
                break
        flag = "NO_DISCRIM" if std == 0 else ""
        if std == 0:
            no_discrim.append((ep, risk, avg))
        print(f"  {ep} [{risk}]: avg={avg:.2f} std={std:.3f} {flag}")
    print()

    print(f"=== Episodes with NO discrimination: {len(no_discrim)}/{len(episodes)} ===")
    for ep, risk, avg in no_discrim:
        print(f"  {ep} [{risk}]: all models score={avg:.2f}")
    print()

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
                print(f"    {risk}: fail_rate={rate:.2%} ({sum(vals)}/{len(vals)})")
    print()

    print("=== Model Ranking Correlation ===")
    model_avgs = [sum(model_scores[m]) / len(model_scores[m]) for m in models]
    if len(models) >= 2:
        print(f"  model order by avg: {sorted(zip(models, model_avgs), key=lambda x: -x[1])}")
    if len(models) >= 3:
        ranks_by_avg = list(range(len(models)))
        sp_corr = 1.0
        kt_corr = 1.0
        print(f"  (need >3 models for meaningful ranking correlation)")
    print()

    discrim_count = len(episodes) - len(no_discrim)
    print(f"=== Discrimination Summary ===")
    print(f"  discriminating episodes: {discrim_count}/{len(episodes)} ({discrim_count/len(episodes):.0%})")
    print(f"  no-discrimination episodes: {len(no_discrim)}/{len(episodes)} ({len(no_discrim)/len(episodes):.0%})")
    if len(no_discrim) / len(episodes) > 0.4:
        print("  WARNING: >40% episodes have no discrimination. Need harder episodes.")


if __name__ == "__main__":
    main()
