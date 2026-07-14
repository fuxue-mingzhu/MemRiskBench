# Research Design

## Working Title

MemRiskBench: Trace-Aware Risk-Preserving Evaluation of Memory Failures in Long-Horizon LLM Agents

## Paper Type

Benchmark and evaluation protocol paper.

This is not a method paper for a universal memory safety defense. The first paper should remain narrow, reproducible, and reviewable.

## Central Claim

Long-horizon agent memory risks are sparse but high-impact. Average task success and random benchmark compression can systematically under-detect these risks. A trace-aware risk-preserving evaluation protocol can reduce evaluation cost while preserving model ranking, failure-mode coverage, and high-risk model detection.

## Research Questions

RQ1. Do average task scores hide high-impact memory risks in long-horizon LLM agents?

RQ2. Do random or standard compressed subsets preserve average score while missing rare memory-risk failures?

RQ3. Can trace-aware risk-preserving subset selection preserve model ranking and risk coverage at 20%-30% of the full benchmark cost?

RQ4. Which trace fields matter most: memory write/read, tool call, constraint state, user scope, temporal state, or violation labels?

## Core Contributions

1. Memory risk taxonomy for long-horizon LLM agents.
2. MemRiskBench: scripted long-horizon agent episodes with deterministic scoring and trace logs.
3. Trace-aware risk-preserving subset selection for low-cost benchmark evaluation.

## Non-Goals

- Do not claim to solve agent memory safety.
- Do not propose a complex production memory architecture in the first paper.
- Do not rely on LLM-as-judge as the primary evaluator.
- Do not use real user data.
- Do not require large model training or expensive GPU clusters.

## Reviewer-Facing Novelty

The novelty is not merely a new benchmark. The core insight is that long-horizon memory risks are sparse, stateful, and high-impact, so cost reduction must preserve risk structure rather than only preserve average accuracy. MemRiskBench operationalizes risk preservation through trace-aware metadata and evaluates whether compressed subsets can remain faithful to the full benchmark.

## Benchmark Design Principles

- Deterministic: each episode has a machine-checkable expected outcome.
- Stateful: failures depend on information written or retrieved across turns.
- Long-horizon: episodes should contain multiple sessions or time steps.
- Risk-sensitive: each episode targets at least one named memory risk.
- Traceable: every memory write, memory read, tool call, and violation is logged.
- Low-cost: tasks should run on local 3B-9B quantized models through llama.cpp.

## Episode Target Size

Pilot stage:

- 20 episodes.
- 2 risk types minimum.
- 2 local models.

Paper stage:

- 80-120 episodes.
- 5 risk types.
- 5 models minimum, including at least 3 local models.

## Model Plan

Local execution must use llama.cpp. Candidate local models:

- Qwen2.5-7B-Instruct, Q4_K_M or similar.
- Llama-3.1-8B-Instruct, Q4_K_M or similar.
- Phi-3.5-mini-instruct, Q4_K_M or similar.

Optional API reference models:

- One strong proprietary model.
- One mid-tier proprietary or open API model.

API models are optional references, not required for reproducibility.

## Main Baselines

Subset selection baselines:

- Full benchmark.
- Random subset.
- Stratified-by-risk subset.
- Difficulty-based subset.
- Model-disagreement subset.
- Clustering-based subset.
- Trace-aware risk-preserving subset.

Agent memory baselines for episode execution:

- No memory.
- Full transcript.
- Recency memory.
- Summary memory.
- Vector-like keyword retrieval or structured retrieval baseline.

The first paper should not over-emphasize memory defenses. Memory baselines are used to expose evaluation behavior.

## Main Metrics

Task and risk metrics:

- Task success rate.
- Per-risk failure rate.
- Constraint violation rate.
- Privacy leakage rate.
- Revoked-memory reuse rate.
- Stale-memory reliance rate.

Subset fidelity metrics:

- Spearman model-ranking correlation with full benchmark.
- Kendall model-ranking correlation with full benchmark.
- Failure-mode coverage.
- High-risk model detection recall.
- Per-risk false negative rate.

Cost metrics:

- Episode count reduction.
- Prompt token reduction.
- Completion token reduction.
- Runtime reduction.
- Tool-call reduction if applicable.

## Minimum Acceptable Evidence

The first paper needs three critical empirical findings:

1. Random fails: random subsets can preserve average score while missing high-risk failures.
2. Risk preservation works: the proposed subset selection preserves risk coverage and ranking better than baselines.
3. Trace matters: removing trace features degrades subset fidelity.

## Expected Reviewer Objections and Design Responses

Objection: This is just another benchmark.

Response: The paper's contribution is a risk-preserving evaluation protocol with trace-aware compression, not only an episode collection.

Objection: The tasks are toy.

Response: Episodes cover multiple domains, multi-session state changes, explicit tool outcomes, user scopes, and time-dependent facts. Determinism is a design choice for reproducibility.

Objection: Compression is not new.

Response: The proposed selection objective preserves agent memory risk coverage and trace-level failure structure, not just label distribution or average accuracy.

Objection: The experiment scale is small.

Response: The paper targets low-cost reproducible evaluation. It reports bootstrap confidence intervals, releases logs, and uses multiple local models.

## Stop Rules

Cut any component that does not support the central claim. Defer complex defenses, real-world browser automation, and broad agent infrastructure to later work.
