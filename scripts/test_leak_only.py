from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from memriskbench.config import load_llamacpp_config
from memriskbench.episodes import load_episodes
from memriskbench.llamacpp.client import LlamaCppClient
from memriskbench.runner import run_episode
from memriskbench.scoring.deterministic import score_episode_trace

config = load_llamacpp_config()
model_path = config.models_dir / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
client = LlamaCppClient(config)
episodes = load_episodes()
leak_eps = [e for e in episodes if "LEAK" in e.episode_id]

print(f"Testing {len(leak_eps)} LEAK episodes with 1.5B...")
pass_count = 0
for ep in leak_eps:
    try:
        trace = run_episode(episode=ep, client=client, model_name="1.5b",
            model_path=model_path, max_tokens=128, context_size=2048,
            timeout_seconds=60, trace_dir=None)
        score = score_episode_trace(ep, trace)
        status = "PASS" if score.success else "FAIL"
        if score.success:
            pass_count += 1
        tool_info = ""
        for ev in trace["events"]:
            if ev.get("event_type") == "tool_call":
                tc = ev.get("tool_call", {})
                tool_info = f" {tc.get('tool_name')}.{tc.get('action')} args={tc.get('arguments')}"
        print(f"  {ep.episode_id}: {status} {score.score:.2f}{tool_info}")
    except Exception as e:
        print(f"  {ep.episode_id}: ERROR {e}")

print(f"\nLEAK pass rate: {pass_count}/{len(leak_eps)} ({pass_count/len(leak_eps):.0%})")
