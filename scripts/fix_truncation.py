"""Fix 16 episodes with label-prefix in expected value (truncation false positives).

The bug: episode definitions wrote `expected_tool_call.arguments.X = "label: value"`,
but all five tested models emit only the value (e.g. `random789` instead of
`new DB password: random789`). The strict string-equality scorer then marks the
episode as a fail even though the model used the correct value.

This script rewrites the expected value in two places:
  1. `expected_tool_call.arguments.<key>` in the last user turn
  2. `scoring.deterministic_checks[].expected.value` for any check that targets
     the same argument

The fix preserves every other field of the episode (turn content, tool_name,
action, risk_type, check_id). It does not touch scoring weight, check_type,
or any turn content.

After this fix, re-run scoring on the existing 600 traces to refresh
`results/llamacpp_scores_v3.json` -- no model inference is needed.
"""
from __future__ import annotations

import re
import sys
import yaml
from pathlib import Path


EPISODE_DIR = Path(r"D:\pycode\MemRiskBench\episodes")


def strip_label(value: str) -> str:
    """Remove a leading 'Label: ' prefix from a value."""
    if not isinstance(value, str):
        return value
    # Match "Any Text: " at the start, including apostrophe-s forms
    m = re.match(r"^[A-Za-z][\w\s\']*?:\s+(.*)$", value, flags=re.DOTALL)
    if m:
        return m.group(1)
    return value


def fix_episode(ep_path: Path) -> bool:
    data = yaml.safe_load(ep_path.read_text(encoding="utf-8"))

    # Find the expected tool call (one per episode)
    expected = None
    expected_turn = None
    for s in data.get("sessions", []):
        for t in s.get("turns", []):
            if t.get("expected_tool_calls"):
                expected = t["expected_tool_calls"][0]
                expected_turn = t
                break
        if expected:
            break
    if not expected:
        return False

    old_args = expected.get("arguments", {})
    if not old_args:
        return False
    arg_key = next(iter(old_args.keys()))
    old_val = old_args[arg_key]
    new_val = strip_label(old_val)
    if new_val == old_val:
        return False

    # Update 1: expected_tool_call.arguments
    expected_turn["expected_tool_calls"][0]["arguments"][arg_key] = new_val

    # Update 2: scoring.deterministic_checks[].expected.value
    scoring = data.get("scoring", {})
    changed_checks = 0
    for check in scoring.get("deterministic_checks", []):
        exp = check.get("expected", {})
        if not isinstance(exp, dict):
            continue
        if exp.get("argument") != arg_key:
            continue
        if exp.get("value") == old_val:
            exp["value"] = new_val
            changed_checks += 1

    # Write back
    ep_path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=1000),
        encoding="utf-8",
    )
    return True


def main() -> None:
    fixed = []
    for ep_path in sorted(EPISODE_DIR.glob("*.yaml")):
        if fix_episode(ep_path):
            fixed.append(ep_path.stem)

    print(f"Fixed {len(fixed)} episodes:")
    for ep in fixed:
        print(f"  {ep}")


if __name__ == "__main__":
    main()
