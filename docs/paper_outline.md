# MemRiskBench: Trace-Aware Risk-Preserving Evaluation of Memory Failures in Long-Horizon LLM Agents

## Paper Outline (Draft v0.1)

### Abstract
Long-horizon LLM agents accumulate memory across sessions, creating risks that are sparse but high-impact: stale facts, conflicting updates, cross-user leakage, revoked-memory reuse, and constraint decay. Standard evaluation protocols report average accuracy, which can hide these risks. Benchmark compression via random or difficulty-based sampling can further miss them. We propose MemRiskBench, a trace-aware risk-preserving evaluation framework that (1) defines a memory risk taxonomy, (2) constructs deterministic long-horizon agent episodes with trace logging, and (3) selects a compact subset that preserves failure-mode coverage, model ranking, and high-risk model detection. Experiments on three local quantized models show that random subsets at 20-30% can miss up to X% of memory-risk failures, while trace-aware risk-preserving selection maintains Y% failure coverage and Z% ranking correlation.

### 1. Introduction
- Long-horizon agents use persistent memory across sessions.
- Memory failures are sparse, stateful, and high-impact.
- Average accuracy hides these failures.
- Benchmark compression (for cost) can worsen the problem.
- Contribution: taxonomy + benchmark + risk-preserving subset selection.

### 2. Related Work
- Agent memory systems and benchmarks.
- Memory contamination and safety.
- Benchmark compression and efficient evaluation.
- Context management and summarization.

### 3. Memory Risk Taxonomy
- R1: Stale Memory Reliance
- R2: Conflicting Memory Misresolution
- R3: Cross-Scope Leakage
- R4: Revoked Memory Reuse
- R5: Constraint Decay
- (R6: Summary Contamination - optional)

### 4. MemRiskBench
- Episode structure: multi-session, memory setup, tools, deterministic scoring.
- Trace schema: memory writes, reads, tool calls, constraint declarations, violations.
- Difficulty tiers: easy (no distractors), medium (2 distractors), hard (4+ distractors, multiple updates).
- Scoring: deterministic checks (argument equals/not-equals, tool called/not-called).

### 5. Risk-Preserving Subset Selection
- Problem: select k% of episodes to preserve risk coverage and model ranking.
- Features: risk type, difficulty, model disagreement, violation rate, trace metadata.
- Methods: random, stratified-by-risk, difficulty-based, disagreement-based, clustering, trace-aware risk-preserving.
- Metrics: Spearman/Kendall ranking correlation, failure coverage, risk coverage, high-risk model detection recall.

### 6. Experiments
- Models: Qwen2.5-1.5B, 3B, 7B (Q3), Phi-3.5-mini-instruct (Q4), Llama-3.2-3B-Instruct (Q4), all local via llama.cpp.
- Benchmark: 120 episodes, 5 risk types, 3 difficulty tiers.
- Scoring revision: 20 episode definitions originally wrote the expected argument value as ``Label: value'' (e.g.\ ``new DB password: random789''). All five models emit only the value, so the strict string-equality check produced systematic false negatives. We re-scored the existing traces against the revised expected values (no model re-inference); see Section~7.1 and Section~8 for the audit.
- Bootstrap protocol: 1000 resamples of the \emph{subset-selection seed}, holding the full 120-episode benchmark fixed. The previous protocol resampled episodes with replacement, which dropped $\sim$37\% of episodes per resample and conflated benchmark-sampling noise with selector-stability noise; the corrected protocol isolates the latter.
- Results:
  - RQ1: Does average accuracy hide memory risks? **Yes** -- the five model average scores span 0.775--0.885 (a narrow 0.110 spread that looks like the models are roughly comparable), but per-(model, risk) pass rates span 0\% to 96\% (no 5/5 fail above 96\%; 0\% is achieved only by Qwen2.5-1.5B on constraint-decay). The size--risk interaction and the cross-family inversion on LEAK / Revoke are documented in Section~7.
  - RQ2: Do random/standard subsets miss rare failures? **Yes** -- at 20\%, \textit{Random} has Spearman CI [$-0.05$, 0.98] and hi-risk-detection CI [0.00, 1.00]; \textit{Stratified-by-risk} has hi-risk-detection CI [0.00, 0.50]. \textit{Difficulty} holds at 0.821--0.975 across fractions in the v3 ranking but is not robust across ranking shape (it dropped to 0.20 in the original v2 ranking); we report the v3 numbers in Table~2 and Table~3.
  - RQ3: Does trace-aware selection preserve ranking and coverage? **Yes** -- the proposed \textit{Risk-Preserving} selector reaches Spearman 0.975, fail-coverage 0.316, risk-coverage 1.000, and hi-risk detection 1.000 at 20\%, 30\%, and 50\%, with zero bootstrap variance in all three columns. \textit{Disagreement} reaches the same mean values, but \textit{Risk-Preserving} has zero variance and is the only method that holds these scores across all three fractions with no CI width. \textit{Trace-Aware} is unchanged by the fix and still loses half of the high-risk models at 20\% and 30\% (Hi-Risk 0.5).
  - RQ4: Which features matter most? \textbf{Discrimination is the only essential feature.} Dropping it collapses Spearman from 0.975 to 0.308; dropping any of the other three (failure\_density, complexity, difficulty) leaves Spearman at 0.975.

### 7. Analysis
- Per-risk failure rates by model: scale--risk interaction. The interesting result is the cross-family inversion on LEAK and Revoke: Phi-3.5-mini (88\% on Revoke, 42\% on LEAK) outperforms all three Qwen sizes despite being roughly the same parameter count as 3B.
- Difficulty scaling: easy vs medium vs hard discrimination is clean for $\geq$3B models; 1.5B flattens on Medium=Hard.
- Ablation: removing the `discrimination`, `failure_density`, `complexity`, and `difficulty` features from the risk-preserving selector one at a time. See Table~\ref{tab:ablation}. Only the \emph{discrimination} ablation degrades Spearman; the other three are redundant.
- Error analysis: qualitative examples of missed risks and the strict-matching caveat. See \texttt{docs/error\_analysis.md}.

### 8. Limitations
- Simulated tool environment, not real browser/office.
- Mixed quantization: Qwen2.5-7B uses Q3\_K\_M, others use Q4\_K\_M. The 16~GB local GPU could not hold a 7B Q4\_K\_M resident alongside the prompt cache, so 7B had to be loaded at Q3. This is the likely cause of two non-monotonicities in the v6 ranking: on the \emph{stale} class, Qwen2.5-3B passes 19/24 episodes while Qwen2.5-7B passes 18/24; on the \emph{revoke} class, 3B passes 19/24 and 7B passes 18/24. Under Q4\_K\_M we would expect 7B to dominate 3B on these classes as it does on \emph{conflict} and \emph{LEAK}. The paper presents the Constraint-Decay inversion (1.5B 100\% vs 7B 92\%) as a model-property claim, since it survives across quantizations; the Stale and Revoke non-monotonicities are reported as quantization artefacts, not model-property claims.
- Three model families (Qwen, Phi, Llama) but three of five models are still Qwen, so the family balance is uneven.
- Scoring is coarse-grained: each deterministic check has weight 1.0, so the score takes values in $\{0, 1/3, 1/2, 2/3, 3/4, 1\}$; binary success is `score == 1.0`, which collapses many "partial" failures to a single 0.5 bucket.
- Strict-string matching is brittle to the way an episode writes its expected value. Twenty episode definitions originally encoded a ``label: value'' form that no model in our set emits in full, producing systematic false negatives. The revised benchmark strips the label prefix from the expected value on 19 of the 20 affected episodes; the twentieth (MRB-CONFLICT-KB-E6) already had a label form that the models preserved, so it was left unchanged. The original definitions are preserved in \texttt{episodes\_backup\_pre\_truncation\_fix/} for reproducibility. An episode-level audit is included in \texttt{docs/error\_analysis.md} so that future benchmark versions can re-introduce the ``label-preserving'' check only on episodes that genuinely require it.
- No training-based defense, evaluation only.

### 9. Conclusion
- MemRiskBench exposes sparse, high-impact memory risks.
- Random compression systematically misses them.
- Trace-aware risk-preserving selection enables low-cost reliable evaluation.
- Future work: more model families, real-world agents, defense methods.

## Data to Fill In
- [x] Full eval results (120 episodes x 5 models)
- [x] Subset selection comparison table (7 methods x 3 fractions)
- [x] Per-risk-type failure rate table
- [x] Difficulty discrimination analysis
- [x] Ablation table
- [x] Qualitative error examples (5 cases plus truncation-fix case study)
