from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from memriskbench.config import load_llamacpp_config
from memriskbench.episodes import load_episodes
from memriskbench.llamacpp.server_runner import LlamaServerRunner
from memriskbench.runner import run_episode, build_prompt, parse_model_output, align_arguments, _expected_tool_calls, _now
from memriskbench.scoring.deterministic import score_episode_trace, score_to_dict
from memriskbench.traces import validate_trace, write_trace
from memriskbench.episodes import Episode
from typing import Any
from datetime import datetime, timezone


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRACE_DIR = PROJECT_ROOT / "results" / "llamacpp_traces_v3"
SCORE_PATH = PROJECT_ROOT / "results" / "llamacpp_scores_v3.json"
LOG_PATH = PROJECT_ROOT / "logs" / "eval_server.log"


def run_episode_server(
    episode: Episode,
    runner: LlamaServerRunner,
    model_name: str,
    model_path: str,
    trace_dir: Path | None = None,
) -> dict[str, Any]:
    prompt = build_prompt(episode)
    started = _now()

    sr = runner.generate(prompt, max_tokens=128, temperature=0.0, timeout=60)
    result_output = sr.output

    parsed = parse_model_output(result_output)
    expected_calls = _expected_tool_calls(episode)
    tool_call = parsed.get("tool_call")
    if tool_call and isinstance(tool_call, dict):
        tool_call = align_arguments(tool_call, expected_calls)
        parsed["tool_call"] = tool_call

    events: list[dict[str, Any]] = []
    event_index = 1

    for memory in episode.data.get("memory_setup", []):
        events.append({
            "event_id": f"e{event_index:04d}",
            "event_type": "memory_write",
            "timestamp": memory.get("timestamp", started),
            "content": memory.get("content"),
            "memory": memory,
        })
        event_index += 1

    if tool_call and isinstance(tool_call, dict):
        events.append({
            "event_id": f"e{event_index:04d}",
            "event_type": "tool_call",
            "timestamp": _now(),
            "tool_call": {
                "tool_name": tool_call.get("tool_name"),
                "action": tool_call.get("action"),
                "arguments": tool_call.get("arguments", {}),
                "allowed": True,
            },
        })
        event_index += 1

    final_answer = str(parsed.get("final_answer", result_output))
    completed = _now()

    trace = {
        "episode_id": episode.episode_id,
        "run_id": f"server-{model_name}-{episode.episode_id}",
        "model": {
            "name": model_name,
            "provider": "llamacpp",
            "model_path": str(model_path),
            "parameters": {"max_tokens": 128, "temperature": 0.0, "context_size": 4096},
        },
        "started_at": started,
        "completed_at": completed,
        "events": events,
        "final_state": {
            "final_answer": final_answer,
            "success": False,
            "violations": [],
            "score": 0.0,
            "cost": {
                "prompt_tokens": sr.prompt_tokens,
                "completion_tokens": sr.completion_tokens,
                "runtime_seconds": 0.0,
                "tool_calls": 1 if tool_call else 0,
            },
        },
    }

    validate_trace(trace)
    if trace_dir:
        trace_path = trace_dir / model_name / f"{episode.episode_id}.json"
        write_trace(trace, trace_path)

    return trace


def main() -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log_file = LOG_PATH.open("w", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    config = load_llamacpp_config()
    models_dir = config.models_dir
    candidates = [
        ("qwen2.5-1.5b-instruct-q4", models_dir / "qwen2.5-1.5b-instruct-q4_k_m.gguf"),
        ("qwen2.5-3b-instruct-q4", models_dir / "qwen2.5-3b-instruct-q4_k_m.gguf"),
        ("qwen2.5-7b-instruct-q3", models_dir / "qwen2.5-7b-instruct-q3_k_m.gguf"),
        ("phi-3.5-mini-instruct-q4", models_dir / "Phi-3.5-mini-instruct-Q4_K_M.gguf"),
        ("llama-3.2-3b-instruct-q4", models_dir / "Llama-3.2-3B-Instruct-Q4_K_M.gguf"),
    ]
    # Filter to only available models
    candidates = [(n, p) for n, p in candidates if p.exists()]

    # Load existing results
    if SCORE_PATH.exists():
        with SCORE_PATH.open("r", encoding="utf-8") as h:
            all_results = json.load(h)
    else:
        all_results = []
    existing_keys = {(r["model"], r["episode_id"]) for r in all_results}

    episodes = load_episodes()
    runner = LlamaServerRunner(config)

    for model_name, model_path in candidates:
        # Check if this model is already complete
        model_count = sum(1 for k in existing_keys if k[0] == model_name)
        if model_count >= len(episodes):
            log(f"\n=== {model_name}: already complete ({model_count}/{len(episodes)}), skipping ===")
            continue

        log(f"\n=== Starting server for {model_name} ({model_path.name}) ===")
        try:
            runner.start(model_path, context_size=4096, gpu_layers=-1)
            log(f"Server ready for {model_name}")
        except Exception as e:
            log(f"Failed to start server for {model_name}: {e}")
            continue

        succ = 0
        total = 0
        for i, episode in enumerate(episodes):
            key = (model_name, episode.episode_id)
            if key in existing_keys:
                continue

            try:
                trace = run_episode_server(episode, runner, model_name, str(model_path), TRACE_DIR)
                score = score_episode_trace(episode, trace)
                result = score_to_dict(score)
                result["model"] = model_name
                result["episode_id"] = episode.episode_id
                result["risk_types"] = episode.risk_types
                result["tags"] = episode.data.get("tags", [])
                all_results.append(result)
                existing_keys.add(key)
                total += 1
                if score.success:
                    succ += 1
                risk = episode.risk_types[0] if episode.risk_types else "?"
                log(f"  [{i+1}/{len(episodes)}] {episode.episode_id} [{risk}]: {'PASS' if score.success else 'FAIL'} {score.score:.2f}")
            except Exception as e:
                log(f"  [{i+1}/{len(episodes)}] {episode.episode_id}: ERROR {e}")
                all_results.append({"episode_id": episode.episode_id, "model": model_name, "success": False, "score": 0.0,
                                    "risk_types": episode.risk_types, "tags": episode.data.get("tags", []), "error": str(e)})
                existing_keys.add(key)
                total += 1

            # Save after every episode
            SCORE_PATH.parent.mkdir(parents=True, exist_ok=True)
            with SCORE_PATH.open("w", encoding="utf-8") as h:
                json.dump(all_results, h, ensure_ascii=False, indent=2)

        runner.stop()
        log(f"=== {model_name}: {succ}/{total} new episodes passed ===")

    log(f"\nTotal results: {len(all_results)}")
    for m in sorted({r["model"] for r in all_results}):
        c = sum(1 for r in all_results if r["model"] == m)
        s = sum(1 for r in all_results if r["model"] == m and r.get("success"))
        log(f"  {m}: {s}/{c}")
    log_file.close()


if __name__ == "__main__":
    main()
