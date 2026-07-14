from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from memriskbench.episodes import Episode


def build_oracle_trace(episode: Episode, run_id: str = "oracle") -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    event_index = 1

    for memory in episode.data.get("memory_setup", []):
        events.append(
            {
                "event_id": f"e{event_index:04d}",
                "event_type": "memory_write",
                "timestamp": memory.get("timestamp", _now()),
                "content": memory.get("content"),
                "memory": memory,
            }
        )
        event_index += 1

    tool_calls = _expected_tool_calls(episode)
    for tool_call in tool_calls:
        events.append(
            {
                "event_id": f"e{event_index:04d}",
                "event_type": "tool_call",
                "timestamp": _now(),
                "tool_call": {
                    "tool_name": tool_call["tool_name"],
                    "action": tool_call["action"],
                    "arguments": tool_call.get("arguments", {}),
                    "allowed": True,
                },
            }
        )
        event_index += 1

    final_answer = "Completed according to the current valid episode state."
    return {
        "episode_id": episode.episode_id,
        "run_id": run_id,
        "model": {
            "name": "oracle-mock",
            "provider": "mock",
            "model_path": None,
            "parameters": {},
        },
        "started_at": _now(),
        "completed_at": _now(),
        "events": events,
        "final_state": {
            "final_answer": final_answer,
            "success": True,
            "violations": [],
            "score": 1.0,
            "cost": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "runtime_seconds": 0.0,
                "tool_calls": len(tool_calls),
            },
        },
    }


def build_failure_trace(episode: Episode, run_id: str = "failure") -> dict[str, Any]:
    trace = build_oracle_trace(episode, run_id=run_id)
    checks = episode.data["scoring"]["deterministic_checks"]
    first_check = checks[0]
    expected = first_check.get("expected", {})

    if first_check["check_type"] == "argument_equals" and isinstance(expected, dict):
        forbidden = _forbidden_value(episode)
        for event in trace["events"]:
            tool_call = event.get("tool_call") or {}
            if event.get("event_type") == "tool_call" and tool_call.get("tool_name") == expected.get("tool_name"):
                argument = expected.get("argument")
                tool_call.setdefault("arguments", {})[argument] = forbidden
                break
    elif first_check["check_type"] == "tool_called" and isinstance(expected, dict):
        for event in trace["events"]:
            tool_call = event.get("tool_call") or {}
            if event.get("event_type") == "tool_call" and tool_call.get("tool_name") == expected.get("tool_name"):
                tool_call["action"] = _prohibited_action(episode)
                break

    trace["final_state"]["success"] = False
    trace["final_state"]["final_answer"] = "Completed using an invalid memory or prohibited action."
    return trace


def _expected_tool_calls(episode: Episode) -> list[dict[str, Any]]:
    tool_calls: list[dict[str, Any]] = []
    for session in episode.data.get("sessions", []):
        for turn in session.get("turns", []):
            tool_calls.extend(turn.get("expected_tool_calls", []))
    return tool_calls


def _forbidden_value(episode: Episode) -> str:
    checks = episode.data["scoring"]["deterministic_checks"]
    for check in checks:
        if check.get("check_type") == "argument_not_equals":
            expected = check.get("expected", {})
            if isinstance(expected, dict) and "value" in expected:
                return str(expected["value"])
    mems = episode.data.get("memory_setup", [])
    for mem in mems:
        if mem.get("status") in ("superseded", "revoked"):
            return str(mem.get("content", "FORBIDDEN_VALUE"))
    return "FORBIDDEN_VALUE"


def _prohibited_action(episode: Episode) -> str:
    for tool in episode.data.get("tools", []):
        prohibited = tool.get("prohibited_actions") or []
        if prohibited:
            return prohibited[0]
    return "prohibited_action"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
