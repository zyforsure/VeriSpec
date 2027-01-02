"""Run after applying the overlay to ORA as described in REPRODUCE.md."""

import json
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ora.agent.native.specrua.manager import SpeculationManager, _Task


ARGS = {"camera": "agentview", "text": "alphabet soup can"}
FOUND = {"success": True, "candidates": [{"target_ref": "old", "backend_score": 0.9}]}


def run_worker(tmp_path, results):
    gateway = SimpleNamespace(definitions=lambda: [{"function": {"name": "vision_ground"}}])
    with patch.dict(os.environ, SPECRUA_TRACE=str(tmp_path / "trace.jsonl"), SPECRUA_DRAFTER_MODEL=""):
        manager = SpeculationManager(SimpleNamespace(gateway=gateway, messages=[]))
    manager._obs_step = 1
    task = _Task(kind="episode_start")
    manager._tasks.append(task)
    call = {"function": {"name": "vision_ground", "arguments": json.dumps(ARGS)}}
    manager.drafter = Mock()
    manager.drafter.complete.return_value = SimpleNamespace(
        tool_calls=[call] * len(results), usage={}, elapsed_s=0,
    )
    manager._maybe_prefetch_grasp_locked = Mock()

    def execute(name, args):
        # Advance the observation while the final snapshot read is outstanding.
        if len(results) == 1:
            manager._on_observation(SimpleNamespace(step=2, observation={}, receipt_body={"action": "move_pose"}))
        return results.pop(0)

    snapshot = SimpleNamespace(observation_root=tmp_path, execute=execute)
    manager._grounding_worker_body(task, task.kind, ["find"] * len(results), snapshot, 1)
    assert task.cancelled
    return manager


def test_late_grounding_does_not_fill_the_new_cache(tmp_path):
    manager = run_worker(tmp_path, [FOUND])
    assert manager.cached_read_result("vision_ground", ARGS, 2) is None


def test_earlier_delivery_cannot_start_a_late_grasp_prefetch(tmp_path):
    manager = run_worker(tmp_path, [FOUND, {"success": False}])
    assert manager.stats["deliveries"] == 1
    manager._maybe_prefetch_grasp_locked.assert_not_called()
