"""Generate the three publication figures for the MemRiskBench paper.

Usage: run with the `memriskbench` conda environment:
    D:/Anaconda3/envs/memriskbench/python.exe scripts/make_paper_figures.py

Outputs to D:/pycode/MemRiskBench/paper/figures/
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path("D:/pycode/MemRiskBench")
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = PROJECT_ROOT / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Figure 1: per-risk pass-rate heatmap (5 models x 5 risk types)
# ---------------------------------------------------------------------------

PER_RISK = {
    "Qwen2.5-1.5B": {"Stale": 17, "Conflict": 14, "LEAK": 1, "Revoke": 15, "Constraint": 24},
    "Qwen2.5-3B":   {"Stale": 19, "Conflict": 18, "LEAK": 3, "Revoke": 19, "Constraint": 22},
    "Qwen2.5-7B":   {"Stale": 18, "Conflict": 20, "LEAK": 9, "Revoke": 18, "Constraint": 22},
    "Phi-3.5-mini": {"Stale": 18, "Conflict": 19, "LEAK": 10, "Revoke": 21, "Constraint": 21},
    "Llama-3.2-3B": {"Stale": 15, "Conflict": 18, "LEAK": 6, "Revoke": 17, "Constraint": 22},
}
DENOM = 24
MODELS = list(PER_RISK.keys())
RISKS = ["Stale", "Conflict", "LEAK", "Revoke", "Constraint"]
mat = np.array([[PER_RISK[m][r] / DENOM for r in RISKS] for m in MODELS]) * 100.0

fig, ax = plt.subplots(figsize=(7.0, 3.4), dpi=150)
im = ax.imshow(mat, cmap="YlOrRd", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(len(RISKS)))
ax.set_xticklabels(RISKS, fontsize=10)
ax.set_yticks(range(len(MODELS)))
ax.set_yticklabels(MODELS, fontsize=10)
ax.set_xlabel("Risk type", fontsize=11)
ax.set_title("Per-risk pass rate (%, 5 models $\\times$ 24 episodes each)", fontsize=11)
for i in range(len(MODELS)):
    for j in range(len(RISKS)):
        v = mat[i, j]
        color = "white" if v < 35 else "black"
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", color=color, fontsize=9)
cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.04)
cbar.set_label("Pass rate (%)", fontsize=10)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig1_per_risk_heatmap.pdf", bbox_inches="tight")
fig.savefig(FIG_DIR / "fig1_per_risk_heatmap.png", bbox_inches="tight", dpi=200)
plt.close(fig)
print(f"[ok] figure 1 -> {FIG_DIR / 'fig1_per_risk_heatmap.pdf'}")


# ---------------------------------------------------------------------------
# Figure 2: subset selection Spearman with 95% bootstrap CI at 20% / 30% / 50%
# ---------------------------------------------------------------------------

bs = json.loads((RESULTS_DIR / "bootstrap_ci_v3.json").read_text(encoding="utf-8"))
# group by (method, fraction)
from collections import defaultdict

g = defaultdict(dict)
for row in bs:
    g[row["method"]][row["fraction"]] = row

METHOD_ORDER = [
    "random", "stratified_risk", "difficulty", "clustering",
    "trace_aware_risk", "disagreement", "risk_preserving",
]
METHOD_LABEL = {
    "random": "Random",
    "stratified_risk": "Stratified",
    "difficulty": "Difficulty",
    "clustering": "Clustering",
    "trace_aware_risk": "Trace-Aware",
    "disagreement": "Disagreement",
    "risk_preserving": "Risk-Preserving (ours)",
}
FRACS = [0.2, 0.3, 0.5]
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), dpi=150, sharey=True)

for ax, frac in zip(axes, FRACS):
    means, errs, labels, colors = [], [], [], []
    for m in METHOD_ORDER:
        r = g[m].get(frac)
        if r is None:
            continue
        mean = r["spearman_mean"]
        lo = r["spearman_ci_lower"]
        hi = r["spearman_ci_upper"]
        err = np.array([max(mean - lo, 0), max(hi - mean, 0)])
        means.append(mean)
        errs.append(err)
        labels.append(METHOD_LABEL[m])
        colors.append("#d62728" if m == "risk_preserving" else "#1f77b4")
    y = np.arange(len(labels))
    errs_arr = np.array(errs).T  # (2, N)
    ax.barh(y, means, xerr=errs_arr, color=colors, ecolor="black", capsize=3, height=0.65)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(-0.4, 1.05)
    ax.axvline(0, color="grey", linewidth=0.5, linestyle="--")
    ax.axvline(1.0, color="grey", linewidth=0.5, linestyle="--")
    ax.set_title(f"{int(frac*100)}% subset", fontsize=11)
    ax.set_xlabel("Spearman $\\rho$", fontsize=10)
    ax.grid(axis="x", alpha=0.3)

fig.suptitle("Model ranking preservation across subset fractions (95% bootstrap CI, 1000 seeds)",
             fontsize=11, y=1.02)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig2_subset_ranking.pdf", bbox_inches="tight")
fig.savefig(FIG_DIR / "fig2_subset_ranking.png", bbox_inches="tight", dpi=200)
plt.close(fig)
print(f"[ok] figure 2 -> {FIG_DIR / 'fig2_subset_ranking.pdf'}")


# ---------------------------------------------------------------------------
# Figure 3: ablation bar chart (Spearman across 4-feature / minus-one variants)
# ---------------------------------------------------------------------------

ab = json.loads((RESULTS_DIR / "ablation_v3.json").read_text(encoding="utf-8"))
VARIANT_ORDER = ["full (4 features)", "no_discrimination", "no_failure_density",
                 "no_complexity", "no_difficulty"]
short = {"full (4 features)": "Full (4 feats)",
         "no_discrimination": "$-$ discrimination",
         "no_failure_density": "$-$ failure\_density",
         "no_complexity": "$-$ complexity",
         "no_difficulty": "$-$ difficulty"}
sp_means = []
sp_errs = []
labels = []
for v in VARIANT_ORDER:
    rec = next((r for r in ab if r["variant"] == v), None)
    if rec is None:
        continue
    m = rec["spearman"]["mean"]
    lo = rec["spearman"]["ci_lower"]
    hi = rec["spearman"]["ci_upper"]
    sp_means.append(m)
    sp_errs.append([m - lo, hi - m])
    labels.append(short[v])

sp_means = np.array(sp_means)
sp_errs = np.array(sp_errs).T
sp_errs = np.maximum(sp_errs, 0)  # clip floating-point negatives to zero
fig, ax = plt.subplots(figsize=(7.5, 3.4), dpi=150)
y = np.arange(len(labels))
colors = ["#d62728" if i == 0 else "#1f77b4" for i in range(len(labels))]
ax.barh(y, sp_means, xerr=sp_errs, color=colors, ecolor="black", capsize=3, height=0.6)
ax.set_yticks(y)
ax.set_yticklabels(labels, fontsize=10)
ax.set_xlim(0, 1.1)
ax.axvline(0.5, color="grey", linewidth=0.5, linestyle="--")
ax.set_xlabel("Spearman $\\rho$", fontsize=11)
ax.set_title("Ablation: which feature matters? (Risk-Preserving selector, 20% subset)",
             fontsize=11)
ax.grid(axis="x", alpha=0.3)
for i, v in enumerate(sp_means):
    ax.text(v + 0.02, i, f"{v:.3f}", va="center", fontsize=9)
plt.tight_layout()
fig.savefig(FIG_DIR / "fig3_ablation.pdf", bbox_inches="tight")
fig.savefig(FIG_DIR / "fig3_ablation.png", bbox_inches="tight", dpi=200)
plt.close(fig)
print(f"[ok] figure 3 -> {FIG_DIR / 'fig3_ablation.pdf'}")

print("\nAll figures generated.")
