"""
Sensitivity analysis: pre-rescore vs post-rescore ranking comparison.
"""
import json
from pathlib import Path
from collections import defaultdict

RESULTS = Path('D:/pycode/MemRiskBench/results')
pre = json.load((RESULTS / 'llamacpp_scores_v3_pre_rescore.json').open())
post = json.load((RESULTS / 'llamacpp_scores_v3.json').open())

pre_by = {(r['episode_id'], r['model']): r['score'] for r in pre}
post_by = {(r['episode_id'], r['model']): r['score'] for r in post}

models = sorted(set(r['model'] for r in pre))
episodes = sorted(set(r['episode_id'] for r in pre))

def rank_models(scores_by, models, eps):
    totals = defaultdict(float)
    for m in models:
        for ep in eps:
            totals[m] += scores_by.get((ep, m), 0.0)
    return sorted(totals.keys(), key=lambda m: -totals[m])

def spearman(x, y):
    n = len(x)
    if n < 2: return 1.0
    def ranks(vals):
        indexed = sorted(enumerate(vals), key=lambda v: -v[1])
        r = [0.0] * len(vals)
        for rank, (idx, _) in enumerate(indexed):
            r[idx] = rank + 1
        return r
    rx, ry = ranks(x), ranks(y)
    d2 = sum((rx[i]-ry[i])**2 for i in range(n))
    return 1 - 6*d2/(n*(n*n-1))

pre_rank = rank_models(pre_by, models, episodes)
post_rank = rank_models(post_by, models, episodes)
pre_order = {m: i for i, m in enumerate(pre_rank)}
post_order = {m: i for i, m in enumerate(post_rank)}
keys = list(pre_order.keys())
spearman_val = spearman(
    [pre_order[m] for m in keys],
    [post_order[m] for m in keys]
)

print(f'Spearman correlation (pre vs post rescore): {spearman_val:.4f}')
print(f'\nPre-rescore ranking:')
for i, m in enumerate(pre_rank):
    total = sum(pre_by.get((ep, m), 0) for ep in episodes)
    print(f'  {i+1}. {m}: {total:.1f}')
print(f'\nPost-rescore ranking:')
for i, m in enumerate(post_rank):
    total = sum(post_by.get((ep, m), 0) for ep in episodes)
    print(f'  {i+1}. {m}: {total:.1f}')

changed_eps = set()
for (ep, m), ps in pre_by.items():
    pos = post_by.get((ep, m))
    if pos is not None and abs(ps - pos) > 1e-9:
        changed_eps.add(ep)

print(f'\nEpisodes with score changes: {len(changed_eps)}')
risk_changes = defaultdict(list)
for ep in changed_eps:
    sample = next(r for r in pre if r['episode_id'] == ep)
    risk = sample.get('risk_types', ['unknown'])[0] if sample.get('risk_types') else 'unknown'
    risk_changes[risk].append(ep)

print('Changes by risk type:')
for risk, eps in sorted(risk_changes.items()):
    print(f'  {risk}: {len(eps)} episodes')

# Per-model per-risk breakdown
model_risk_changes = defaultdict(lambda: defaultdict(int))
for ep in changed_eps:
    sample = next(r for r in pre if r['episode_id'] == ep)
    risk = sample.get('risk_types', ['unknown'])[0] if sample.get('risk_types') else 'unknown'
    for m in models:
        old_s = pre_by.get((ep, m), 0.0)
        new_s = post_by.get((ep, m), 0.0)
        if abs(old_s - new_s) > 1e-9:
            model_risk_changes[m][risk] += 1

print('\nPer-model per-risk changes:')
for m in models:
    for risk, cnt in sorted(model_risk_changes[m].items()):
        if cnt > 0:
            print(f'  {m} / {risk}: {cnt} episodes')

out = {
    'spearman_ranking_correlation': spearman_val,
    'pre_ranking': pre_rank,
    'post_ranking': post_rank,
    'changed_episodes': len(changed_eps),
    'changes_by_risk': {k: len(v) for k, v in risk_changes.items()},
    'per_model_risk_changes': {m: dict(v) for m, v in model_risk_changes.items()},
}
with open(RESULTS / 'sensitivity_analysis.json', 'w') as f:
    json.dump(out, f, indent=2, ensure_ascii=False)
print(f'\nSaved to {RESULTS / "sensitivity_analysis.json"}')
