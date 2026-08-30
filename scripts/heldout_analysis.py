"""
Held-out model analysis for MemRiskBench review revision.
Hold out Qwen2.5-1.5B, use remaining 4 models to compute features
and select subset, then evaluate ranking preservation on held-out.
"""
import json
from pathlib import Path
from collections import defaultdict

RESULTS = Path('D:/pycode/MemRiskBench/results')
data = json.load((RESULTS / 'llamacpp_scores_v3.json').open())

by_model = defaultdict(dict)
for r in data:
    by_model[r['model']][r['episode_id']] = r['score']

models = sorted(by_model.keys())
HOLDOUT = 'qwen2.5-1.5b-instruct-q4'
REF_MODELS = [m for m in models if m != HOLDOUT]
episodes = sorted(by_model[HOLDOUT].keys())

print(f'Models: {models}')
print(f'Holdout: {HOLDOUT}')
print(f'Ref models ({len(REF_MODELS)}): {REF_MODELS}')
print(f'Episodes: {len(episodes)}')

# Build features per episode using ref models only
ep_features = {}
ep_risks = {}
for ep in episodes:
    ref_scores = [by_model[m].get(ep, 0.0) for m in REF_MODELS]
    spread = max(ref_scores) - min(ref_scores)
    mean_s = sum(ref_scores) / len(ref_scores)
    variance = sum((s - mean_s)**2 for s in ref_scores) / len(ref_scores)
    near_half = 1.0 if 0.3 <= spread <= 0.7 else 0.0
    fail_frac = sum(1 for s in ref_scores if s < 0.5) / len(ref_scores)
    high_sev = sum(1 for s in ref_scores if s == 0.0)
    ep_data = next(r for r in data if r['episode_id'] == ep and r['model'] == HOLDOUT)
    risk_types = set(ep_data.get('risk_types', []))
    # Trace features
    trace_path = RESULTS / 'llamacpp_traces_v3' / HOLDOUT / f'{ep}.json'
    tool_c = constraint_c = mem_c = traj = 0
    if trace_path.exists():
        try:
            trace = json.load(trace_path.open())
            for ev in trace.get('events', []):
                t = ev.get('type', '')
                if t == 'tool_call': tool_c += 1
                elif t == 'constraint_declared': constraint_c += 1
                elif t in ('memory_write', 'memory_update', 'memory_delete'): mem_c += 1
            traj = len(trace.get('events', []))
        except: pass
    tier_str = ep.split('-')[2] if len(ep.split('-')) > 2 else 'M'
    tier_map = {'E': 1, 'M': 2, 'H': 3}
    ep_features[ep] = {
        'tier': tier_map.get(tier_str, 2), 'distractor_count': 0,
        'trajectory_length': traj, 'pass_rate_spread': spread,
        'pass_rate_variance': variance, 'pass_rate_near_half': near_half,
        'fail_fraction': fail_frac, 'high_severity_fail_count': high_sev,
        'multi_risk_count': len(risk_types), 'tool_calls': tool_c,
        'constraint_decls': constraint_c, 'memory_events': mem_c,
    }
    ep_risks[ep] = risk_types

print(f'Built features for {len(ep_features)} episodes')

def rank_models(ep_list, ref_models):
    totals = defaultdict(float)
    for m in ref_models:
        for ep in ep_list:
            totals[m] += by_model[m].get(ep, 0.0)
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

ref_ranking = rank_models(episodes, REF_MODELS)
ref_rank_dict = {m: i for i, m in enumerate(ref_ranking)}
print(f'\nReference ranking (4 ref models):')
for i, m in enumerate(ref_ranking):
    total = sum(by_model[m].get(ep, 0) for ep in episodes)
    print(f'  {i+1}. {m}: {total:.1f}')

def compute_phi(subset):
    if not subset: return 0.0
    sub_totals = defaultdict(float)
    for m in REF_MODELS:
        for ep in subset:
            sub_totals[m] += by_model[m].get(ep, 0.0)
    sub_rank = sorted(sub_totals.keys(), key=lambda m: -sub_totals[m])
    sub_ranks = {m: i for i, m in enumerate(sub_rank)}
    all_keys = sorted(ref_rank_dict.keys())
    s_list = [sub_ranks.get(m, 999) for m in all_keys]
    r_list = [ref_rank_dict[m] for m in all_keys]
    rho = spearman(s_list, r_list)
    covered = set()
    for ep in subset:
        covered |= ep_risks.get(ep, set())
    all_risks = set()
    for ep in episodes:
        all_risks |= ep_risks.get(ep, set())
    cov = len(covered & all_risks) / max(len(all_risks), 1)
    bottom2_sub = set(sub_rank[-2:])
    bottom2_ref = set(list(ref_rank_dict.keys())[-2:])
    hr = len(bottom2_sub & bottom2_ref) / max(len(bottom2_ref), 1)
    return rho + cov + hr

# Greedy forward selection, k=24
k = 24
selected = []
remaining = list(episodes)
for step in range(k):
    best_ep, best_phi = None, -1
    for ep in remaining:
        phi = compute_phi(selected + [ep])
        if phi > best_phi:
            best_phi = phi
            best_ep = ep
    selected.append(best_ep)
    remaining.remove(best_ep)

print(f'\nSelected {len(selected)} episodes for held-out experiment')

# Evaluate on held-out model
ho_total = sum(by_model[HOLDOUT].get(ep, 0) for ep in selected)
ho_full = sum(by_model[HOLDOUT].get(ep, 0) for ep in episodes)
print(f'\nHeld-out model ({HOLDOUT}):')
print(f'  Subset avg score: {ho_total/k:.3f}')
print(f'  Full avg score: {ho_full/len(episodes):.3f}')
print(f'  Score ratio: {ho_total/ho_full:.1%}')

# Per-risk pass rates on held-out model
risk_pass = defaultdict(lambda: {'pass': 0, 'total': 0})
for ep in selected:
    for rt in ep_risks.get(ep, set()):
        risk_pass[rt]['total'] += 1
        if by_model[HOLDOUT].get(ep, 0) > 0.5:
            risk_pass[rt]['pass'] += 1

print('\nPer-risk pass rates (held-out, 20%% subset):')
for rt, c in sorted(risk_pass.items()):
    pct = c['pass'] / max(c['total'], 1) * 100
    print(f'  {rt}: {c["pass"]}/{c["total"]} ({pct:.0f}%)')

# Full benchmark ranking for comparison
all_totals = defaultdict(float)
for m in models:
    for ep in episodes:
        all_totals[m] += by_model[m].get(ep, 0.0)
all_rank = sorted(models, key=lambda m: -all_totals[m])
print(f'\nFull benchmark ranking (all 5 models):')
for i, m in enumerate(all_rank):
    print(f'  {i+1}. {m}: {all_totals[m]:.1f}')

# Save
result = {
    'holdout_model': HOLDOUT,
    'reference_models': REF_MODELS,
    'subset_size': k,
    'selected_episodes': selected,
    'holdout_subset_avg': round(ho_total / k, 3),
    'holdout_full_avg': round(ho_full / len(episodes), 3),
    'per_risk_pass_rates': {k: f"{v['pass']}/{v['total']}" for k, v in risk_pass.items()},
    'ref_model_ranking': ref_ranking,
    'full_model_ranking': all_rank,
}
with open(RESULTS / 'heldout_analysis.json', 'w') as f:
    json.dump(result, f, indent=2, ensure_ascii=False)
print(f'\nSaved to {RESULTS / "heldout_analysis.json"}')
