import json
import sys
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from memriskbench.subset_selection import (
    select_risk_preserving, select_trace_aware_risk, select_random,
    select_disagreement, select_difficulty,
    compute_model_scores, ranking_correlation,
    failure_coverage, risk_coverage, high_risk_detection
)

scores = json.loads(Path(r'D:\pycode\MemRiskBench\results\llamacpp_scores_v3.json').read_text(encoding='utf-8'))
episodes = sorted(set(r['episode_id'] for r in scores))
full_scores = compute_model_scores(scores)

print("Full model scores:")
for m, s in sorted(full_scores.items(), key=lambda x: -x[1]):
    print(f"  {m}: {s:.4f}")

# Test new risk_preserving vs old trace_aware vs baselines
methods = {
    'risk_preserving': select_risk_preserving,
    'trace_aware_old': select_trace_aware_risk,
    'random': select_random,
    'disagreement': select_disagreement,
    'difficulty': select_difficulty,
}

import numpy as np

for name, fn in methods.items():
    print(f"\n=== {name} at 20% across 10 seeds ===")
    sps, fcs, rcs, hrds = [], [], [], []
    for seed in range(10):
        subset = fn(scores, 0.2, seed=seed)
        subset_scores = compute_model_scores(scores, episode_ids=subset)
        sp, kt = ranking_correlation(full_scores, subset_scores)
        fc = failure_coverage(scores, subset, episodes)
        rc = risk_coverage(scores, subset, episodes)
        hrd = high_risk_detection(scores, subset, episodes)
        sps.append(sp)
        fcs.append(fc)
        rcs.append(rc)
        hrds.append(hrd)
        if seed < 3:
            print(f"  seed={seed}: size={len(subset)} sp={sp:.3f} kt={kt:.3f} fail_cov={fc:.3f} risk_cov={rc:.3f} hi_risk={hrd:.3f}")

    print(f"  MEAN: sp={np.mean(sps):.3f}+-{np.std(sps):.3f} fail_cov={np.mean(fcs):.3f}+-{np.std(fcs):.3f} risk_cov={np.mean(rcs):.3f}+-{np.std(rcs):.3f} hi_risk={np.mean(hrds):.3f}+-{np.std(hrds):.3f}")
