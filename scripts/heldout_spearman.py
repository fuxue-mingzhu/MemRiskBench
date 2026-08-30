import json
from pathlib import Path
from collections import defaultdict

RESULTS = Path('D:/pycode/MemRiskBench/results')
data = json.load((RESULTS / 'llamacpp_scores_v3.json').open())
ho_data = json.load((RESULTS / 'heldout_analysis.json').open())

by_model = defaultdict(dict)
for r in data:
    by_model[r['model']][r['episode_id']] = r['score']

models = sorted(by_model.keys())
episodes = sorted(by_model[models[0]].keys())
selected = ho_data['selected_episodes']

ref_models = [m for m in models if m != 'qwen2.5-1.5b-instruct-q4']
holdout = 'qwen2.5-1.5b-instruct-q4'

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

# Full benchmark ranking (all 5 models)
full_totals = defaultdict(float)
for m in models:
    for ep in episodes:
        full_totals[m] += by_model[m].get(ep, 0.0)
full_rank = sorted(models, key=lambda m: -full_totals[m])

# Subset ranking (4 ref models only)
sub_totals = defaultdict(float)
for m in ref_models:
    for ep in selected:
        sub_totals[m] += by_model[m].get(ep, 0.0)
sub_rank = sorted(ref_models, key=lambda m: -sub_totals[m])

ho_subset_total = sum(by_model[holdout].get(ep, 0) for ep in selected)
ho_full_total = full_totals[holdout]

# Spearman on ref models only
ref_full_vals = [full_totals[m] for m in ref_models]
ref_sub_vals = [sub_totals[m] for m in ref_models]
spearman_ref = spearman(ref_sub_vals, ref_full_vals)

print(f'Full ranking (all 5): {full_rank}')
print(f'Subset ranking (4 ref models): {sub_rank}')
print(f'Spearman (ref models, subset vs full): {spearman_ref:.4f}')
print(f'\nHeld-out model ({holdout}):')
print(f'  Subset total: {ho_subset_total:.1f}, Full total: {ho_full_total:.1f}')
print(f'  Subset avg: {ho_subset_total/len(selected):.3f}, Full avg: {ho_full_total/len(episodes):.3f}')

# Also compute per-risk coverage of held-out in subset
risk_pass = defaultdict(lambda: {'pass': 0, 'total': 0})
for ep in selected:
    ep_data = next(r for r in data if r['episode_id'] == ep and r['model'] == holdout)
    for rt in ep_data.get('risk_types', []):
        risk_pass[rt]['total'] += 1
        if by_model[holdout].get(ep, 0) > 0.5:
            risk_pass[rt]['pass'] += 1

print('\nHeld-out per-risk pass rates in selected subset:')
for rt, c in sorted(risk_pass.items()):
    pct = c['pass'] / max(c['total'], 1) * 100
    print(f'  {rt}: {c["pass"]}/{c["total"]} ({pct:.0f}%)')

# Save updated results
ho_data['spearman_ref_models'] = round(spearman_ref, 4)
ho_data['holdout_subset_total'] = round(ho_subset_total, 1)
ho_data['holdout_full_total'] = round(ho_full_total, 1)
ho_data['ref_model_spearman'] = round(spearman_ref, 4)
with open(RESULTS / 'heldout_analysis.json', 'w') as f:
    json.dump(ho_data, f, indent=2, ensure_ascii=False)
print(f'\nUpdated saved to {RESULTS / "heldout_analysis.json"}')
