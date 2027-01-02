"""Speculation manager: one per policy session, lazily created by the hooks.

Coordinates the four SpecRUA mechanisms (paper C.1, verbatim):

- speculative grounding (episode start: one request, two worker assignments;
  after-failure: one worker; images attached, target reasoning excluded)
- grasp-planning prefetch (rule-based background grasp_plan launched right
  after a grounding delivery, at most once per observation)
- placement preparation (drafter role selection at every carrying-action
  submit, grounding + geometry on the following observation, RGB-D local
  check, fallback review, re-delivery suppression within the same grasp)
- pre-grasp draft (drafter candidate choice copied into an inert move_pose)

Delivery protocol variants are selected by SPECRUA_DELIVERY_VARIANT:
verbatim (paper headers), stamp (adoption-oriented headers with the RGB-D
verification outcome), downgrade (verbatim + adoption feedback that stops
deliveries after repeated misses), full (stamp + downgrade), gated
(confidence-gated stamp: strong assertions only when the grounding score
margin and the RGB-D agreement floors certify low ambiguity; ambiguous
deliveries are suppressed), gated_halt (gated + adoption feedback stop).

Every entry point is exception-safe: speculation failures are traced and
never propagate into the target loop.
"""

from __future__ import annotations

import copy
import json
import re
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ora.agent.providers.continuation import canonical_assistant_replay_view

from . import prompts
from .controller import EvidenceSlot, GainLawController
from .sem_match import DEFAULT_THRESHOLD as SEM_DEFAULT_THRESHOLD, semantic_equal
from .drafter import DrafterClient, DrafterError
from .snapshot import (
    SnapshotRuntime,
    camera_pose_unchanged,
    compute_placement_geometry,
    end_effector_uv,
    local_placement_check,
    placement_evidence,
    placement_evidence_agrees,
)

DELIVERY_BUDGET_CHARS = 6000
DRAFTER_HISTORY_CHARS = 24000  # approx. the paper's 8192-token tool-exchange window
TOOL_RESULT_CHARS = 3000
GROUNDING_MIN_SCORE = 0.02
PREGRASP_JOIN_S = 22.0
PLACEMENT_PREP_GRACE_S = 22.0
PREFETCH_JOIN_S = 30.0
GRIPPER_CLOSED_THRESHOLD = 0.5
ADOPTION_MISSES_STOP = 3
ADOPTION_POSITION_TOL_M = 0.01
# Gated delivery: strong assertions require a confident grounding margin
# (calibrated on the spec4 stamp runs: ambiguous queries cluster <= 0.127,
# confident ones >= 0.182) and RGB-D agreement comfortably above the local
# check floors (0.52 / 0.78).
GROUNDING_GATE_MARGIN = 0.15
GATED_HELD_FLOOR = 0.65
GATED_DST_FLOOR = 0.85

_VARIANT = os.environ.get("SPECRUA_DELIVERY_VARIANT", "verbatim")
_V2_FAMILY = ("verispec_v2", "v2_no_chain", "v2_no_vis_pregrasp", "v2_no_sem", "v2_no_ctrl")
_V3_FAMILY = ("verispec_v3", "v3_no_barrier", "v3_no_fsm", "v3_no_ctrl")
_V4_FAMILY = ("verispec_v4",)
STAMP = _VARIANT in (
    "stamp", "full", "stamp_sem", "verispec_ro", "verispec",
    "verispec_no_sem", "verispec_no_ro", "verispec_no_ctrl",
    *_V2_FAMILY, *_V3_FAMILY, *_V4_FAMILY,
)
GATED = _VARIANT in ("gated", "gated_halt")
DOWNGRADE = _VARIANT in ("downgrade", "full", "gated_halt")
SEM_CACHE = (
    _VARIANT in (
        "stamp_sem", "verispec_ro", "verispec",
        "verispec_no_stamp", "verispec_no_ro", "verispec_no_ctrl",
        "verispec_v2", "v2_no_chain", "v2_no_vis_pregrasp", "v2_no_ctrl",
        "verispec_v3", "v3_no_barrier", "v3_no_fsm",
        *_V4_FAMILY,
    )
    or os.environ.get("SPECRUA_SEM_MATCH", "0") == "1"
)
MULTI_SLOT = _VARIANT in (
    "stamp_sem", "verispec_ro", "verispec",
    "verispec_no_stamp", "verispec_no_ro", "verispec_no_ctrl",
    "verispec_v2", "v2_no_chain", "v2_no_vis_pregrasp", "v2_no_ctrl",
    "verispec_v3", "v3_no_barrier", "v3_no_fsm",
    *_V4_FAMILY,
)
COMPACT_FALLBACK = _VARIANT in (
    "stamp_sem", "verispec_ro", "verispec",
    "verispec_no_sem", "verispec_no_ro", "verispec_no_ctrl",
    *_V2_FAMILY, *_V3_FAMILY, *_V4_FAMILY,
)
NO_BLIND_PREGRASP = _VARIANT in (
    "verispec_ro", "verispec",
    "verispec_no_stamp", "verispec_no_sem", "verispec_no_ctrl",
)
CHAIN_GRASP_DELIVERY = _VARIANT in (
    "verispec_v2", "v2_no_vis_pregrasp", "v2_no_sem", "v2_no_ctrl",
)
VISUAL_PREGRASP = _VARIANT in (
    "verispec_v2", "v2_no_chain", "v2_no_sem", "v2_no_ctrl",
    "verispec_v3", "v3_no_barrier", "v3_no_ctrl",
    *_V4_FAMILY,
)
POST_RELEASE_SPEC = _VARIANT in (
    "verispec_v2", "v2_no_chain", "v2_no_vis_pregrasp", "v2_no_sem", "v2_no_ctrl",
    "verispec_v3", "v3_no_barrier", "v3_no_ctrl",
    *_V4_FAMILY,
)
ADAPTIVE_CTRL = _VARIANT in (
    "verispec", "verispec_no_stamp", "verispec_no_sem", "verispec_no_ro",
    "verispec_v2", "v2_no_chain", "v2_no_vis_pregrasp", "v2_no_sem",
    "verispec_v3", "v3_no_barrier", "v3_no_fsm",
    *_V4_FAMILY,
)
SYNC_BARRIER = _VARIANT in ("verispec_v3", "v3_no_fsm", "v3_no_ctrl", *_V4_FAMILY)
PHASE_FSM = _VARIANT in ("verispec_v3", "v3_no_barrier", "v3_no_ctrl", *_V4_FAMILY)
KINEMATIC_CHAIN = _VARIANT in ("verispec_v3", "v3_no_barrier", "v3_no_ctrl")
SOUND_PLACEMENT_DECOMP = _VARIANT in _V4_FAMILY
CARRY_AWARE_FAILURE = _VARIANT in _V4_FAMILY
MAX_FALLBACK_DELIVERIES = int(os.environ.get("SPECRUA_MAX_FALLBACK_DELIVERIES", "2"))
GUARD_MODE = os.environ.get("SPECRUA_GUARD_MODE", "attribute")
SEM_THRESHOLD = float(os.environ.get("SPECRUA_SEM_THRESHOLD", str(SEM_DEFAULT_THRESHOLD)))

_DELIVERY_PREFIXES = (
    prompts.GROUNDING_DELIVERY_HEADER[:20],
    prompts.GRASP_DELIVERY_STAMP_HEADER[:20],
    prompts.PLACEMENT_DELIVERY_HEADER[:20],
    prompts.DRAFT_DELIVERY_HEADER[:20],
)

CANDIDATE_KEEP_FIELDS = ("target_ref", "rank", "bbox_xyxy")
LOCALIZATION_KEEP_FIELDS = (
    "aabb_min_xyz_m", "aabb_max_xyz_m", "center_xyz_m", "footprint_center_xyz_m",
)
MASK_KEEP_FIELDS = ("centroid_uv", "depth_m")




_MULTI_ACTION_VERBS = re.compile(
    r"\b(put|place|pick|open|close|turn|push|pull|stack|pour|wipe|handover|insert|click|adjust|grab|lift|move|drop)\b",
    re.IGNORECASE,
)


def _is_multi_subgoal_task(instruction: str) -> bool:
    """Return True iff the public task instruction specifies >=2 sequential sub-goals."""
    low = str(instruction or "").lower()
    if any(tok in low for tok in ("both ", "and then", "after ", "two ", "three ", "stack ", "ranking", "handover")):
        return True
    clauses = re.split(r"\band\b|,|;", low)
    verb_clauses = sum(1 for c in clauses if _MULTI_ACTION_VERBS.search(c))
    if verb_clauses >= 2 and not re.search(r"\b(place|put)\s+it\b", low):
        return True
    return False


def _extract_action_targets(arguments: Any) -> tuple[list[float] | None, str | float | None]:
    """Extract (position_m, gripper_cmd) from flat or ora-motion-action.v3 nested arguments."""
    if not isinstance(arguments, Mapping):
        return None, None
    pos = arguments.get("position_m")
    grip = arguments.get("gripper")
    if grip is None and isinstance(arguments.get("action"), str):
        grip = arguments.get("action")
    targets = arguments.get("targets")
    if isinstance(targets, Mapping):
        for arm_val in targets.values():
            if isinstance(arm_val, Mapping):
                if pos is None and isinstance(arm_val.get("position_m"), (list, tuple)):
                    pos = arm_val.get("position_m")
            elif isinstance(arm_val, (str, int, float)):
                if grip is None:
                    grip = arm_val
    pos_list = list(pos) if isinstance(pos, (list, tuple)) and len(pos) == 3 else None
    return pos_list, grip


def _clean_result(result: Mapping[str, Any]) -> dict[str, Any]:
    cleaned = copy.deepcopy(dict(result))
    for key in ("images_base64", "image_base64", "_runtime", "perception_evidence"):
        cleaned.pop(key, None)
    return cleaned


def _score(candidate: Mapping[str, Any]) -> float:
    try:
        return float(candidate.get("backend_score"))
    except (TypeError, ValueError):
        return GROUNDING_MIN_SCORE


def _top_margin(candidates: Sequence[Mapping[str, Any]]) -> float:
    """Gap between the first two backend scores; inf with fewer than two."""
    scores = sorted((_score(candidate) for candidate in candidates), reverse=True)
    if len(scores) < 2:
        return float("inf")
    return scores[0] - scores[1]


def _visible_bounds_near(
    candidate: Mapping[str, Any], uv_eef: tuple[float, float], diagonal: float,
) -> bool:
    """True when the candidate's visible bounds lie within one visible
    diagonal from the end-effector projection (paper C.1 candidate gate)."""
    mask_summary = candidate.get("mask_summary") or {}
    centroid = mask_summary.get("centroid_uv")
    if isinstance(centroid, (list, tuple)) and len(centroid) == 2:
        u = float(centroid[0])
        v = float(centroid[1])
    else:
        bbox = candidate.get("bbox_xyxy")
        if not bbox:
            return False
        u = (float(bbox[0]) + float(bbox[2])) / 2.0
        v = (float(bbox[1]) + float(bbox[3])) / 2.0
    return float(np.hypot(u - uv_eef[0], v - uv_eef[1])) <= diagonal


def _user_text(text: str) -> dict[str, Any]:
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def _message_texts(message: Mapping[str, Any]) -> list[str]:
    content = message.get("content")
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        return [
            str(block.get("text", ""))
            for block in content
            if isinstance(block, Mapping) and block.get("type") == "text"
        ]
    return []


def _is_delivery(message: Mapping[str, Any]) -> bool:
    return any(text.startswith(_DELIVERY_PREFIXES) for text in _message_texts(message))


def _receipt_failed(receipt: Mapping[str, Any] | None) -> bool:
    # Paper C.1: a failed action is one whose receipt reports a failure code,
    # an unreached target, or a planning failure. LIBERO-Pro receipts carry
    # per-stage acceptance_checks with within_tolerance verdicts; a receipt
    # without checks carries no failure evidence and is not failed.
    if not isinstance(receipt, Mapping):
        return False
    checks = receipt.get("acceptance_checks")
    if not isinstance(checks, list) or not checks:
        return False
    for check in checks:
        if not isinstance(check, Mapping):
            continue
        arms = check.get("arms")
        if not isinstance(arms, Mapping):
            continue
        for arm in arms.values():
            if not isinstance(arm, Mapping):
                continue
            tolerance = arm.get("within_tolerance")
            if isinstance(tolerance, Mapping) and any(
                value is False for value in tolerance.values()
            ):
                return True
    return False


def _after_gripper_value(receipt: Mapping[str, Any]) -> float | None:
    after = receipt.get("after")
    if not isinstance(after, Mapping):
        return None
    for arm in after.values():
        if isinstance(arm, Mapping) and isinstance(arm.get("gripper"), (int, float)):
            return float(arm["gripper"])
    return None


def _compact_candidate(candidate: Mapping[str, Any]) -> dict[str, Any]:
    out = {f: candidate[f] for f in CANDIDATE_KEEP_FIELDS if f in candidate}
    mask_summary = candidate.get("mask_summary")
    if isinstance(mask_summary, Mapping):
        out["mask_summary"] = {
            f: mask_summary[f] for f in MASK_KEEP_FIELDS if f in mask_summary
        }
    localization = candidate.get("localization")
    if isinstance(localization, Mapping):
        out["localization"] = {
            f: localization[f] for f in LOCALIZATION_KEEP_FIELDS if f in localization
        }
    return out


@dataclass
class _Task:
    kind: str
    thread: threading.Thread | None = None
    result: Any = None
    done: bool = False
    cancelled: bool = False
    started_wall: float = field(default_factory=time.monotonic)
    ot_snapshot: SnapshotRuntime | None = None
    ready_event: threading.Event = field(default_factory=threading.Event)


class SpeculationManager:
    def __init__(self, session: Any) -> None:
        self.session = session
        self.run_id = str(getattr(session, "policy_session_id", "?"))
        url = os.environ.get("SPECRUA_DRAFTER_URL", "http://127.0.0.1:8901/v1")
        model = os.environ.get("SPECRUA_DRAFTER_MODEL", "").strip()
        self.drafter = DrafterClient(url, model) if model else None
        trace_path = Path(os.environ.get(
            "SPECRUA_TRACE",
            str(Path.home() / ".cache" / "ora" / "specrua-trace.jsonl"),
        ))
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        self._trace_path = trace_path
        self._trace_lock = threading.Lock()
        self._lock = threading.Lock()
        if self.drafter is None:
            self._trace("drafter_unavailable", reason="SPECRUA_DRAFTER_MODEL is not set")

        # per-observation state
        self._obs_step: int | None = None
        self._obs_message: Mapping[str, Any] | None = None
        self._snapshot: SnapshotRuntime | None = None
        self._tasks: list[_Task] = []
        self._deliveries: list[tuple[int, str, str]] = []
        self._read_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._prefetch: dict[str, _Task] = {}
        self._prefetched_refs: set[str] = set()
        self._action_submitted = False
        self._pending_draft: _Task | None = None
        self._draft_step: int | None = None

        # cross-observation state
        self.gripper = "open"
        self._placement: _Task | None = None
        self._placement_evidence: dict[str, Any] | None = None
        self._historical_queries: list[str] = []

        # adoption feedback (passive telemetry in every variant; the halt
        # only fires for downgrade/full/gated_halt)
        self._adoption_pending: dict[str, Any] | None = None
        self._adoption_misses = 0
        self._delivery_halted = False
        self._fallback_delivered_count: int = 0
        self._fallback_grasp_count: int = 0
        self._pending_grounding_task: _Task | None = None
        self._barrier_waited_step: int | None = None
        self._last_llm_dispatch: float | None = None
        self._last_grasp_candidates: list[dict[str, Any]] = []
        self._kinematic_next: tuple[str, dict[str, Any]] | None = None
        self._last_placement_targets: tuple[list[float], list[float]] | None = None
        self._ctrl = GainLawController(
            enabled=ADAPTIVE_CTRL,
            sem_match=SEM_CACHE,
            sem_threshold=SEM_THRESHOLD,
            guard_mode=GUARD_MODE,
        )

        self._tool_schemas = self._load_tool_schemas()
        self.stats = {
            "drafter_calls": 0, "drafter_input_tokens": 0, "drafter_output_tokens": 0,
            "cache_hits": 0, "deliveries": 0, "prefetch_served": 0,
            "placement_delivered": 0, "placement_suppressed": 0,
            "pregrasp_delivered": 0,
            "adoption_hits": 0, "adoption_misses": 0, "delivery_halted": 0,
        }

    # -- helpers -----------------------------------------------------------

    def _trace(self, event: str, **fields: Any) -> None:
        record = {"ts": round(time.time(), 3), "run_id": self.run_id, "event": event}
        record.update(fields)
        with self._trace_lock:
            with self._trace_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _load_tool_schemas(self) -> dict[str, dict[str, Any]]:
        schemas: dict[str, dict[str, Any]] = {}
        gateway = getattr(self.session, "gateway", None)
        if gateway is not None and callable(getattr(gateway, "definitions", None)):
            for definition in gateway.definitions():
                name = definition.get("function", {}).get("name")
                if name in ("vision_ground", "grasp_plan"):
                    schemas[name] = definition
        cameras = ["agentview", "wrist"]
        grounding = schemas.get("vision_ground")
        if grounding is not None:
            enum = (
                grounding.get("function", {}).get("parameters", {})
                .get("properties", {}).get("camera", {}).get("enum")
            )
            if isinstance(enum, list):
                cameras = [str(item) for item in enum]
        schemas["prepare_placement_roles"] = {
            "type": "function",
            "function": {
                "name": "prepare_placement_roles",
                "description": (
                    "Select the placement geometry roles for the phase after the "
                    "already-committed action. Return nothing (no tool call) to abstain."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "operation": {"type": "string", "enum": ["placement_geometry"]},
                        "moving_object": {"type": "string"},
                        "destination": {"type": "string"},
                        "camera": {"type": "string", "enum": cameras},
                        "basis_index": {"type": "integer"},
                        "visible_transfer": {"type": "boolean"},
                    },
                    "required": [
                        "operation", "moving_object", "destination", "camera",
                        "basis_index", "visible_transfer",
                    ],
                },
            },
        }
        schemas["choose_pregrasp_draft"] = {
            "type": "function",
            "function": {
                "name": "choose_pregrasp_draft",
                "description": (
                    "Choose one pregrasp candidate to copy into an inert draft, or "
                    "abstain with an empty candidate_id."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "candidate_id": {"type": "string"},
                        "reason": {"type": "string"},
                    },
                    "required": ["candidate_id", "reason"],
                },
            },
        }
        schemas["review_placement"] = {
            "type": "function",
            "function": {
                "name": "review_placement",
                "description": (
                    "Accept or reject prepared placement measurements after a local "
                    "consistency check failed."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "accept": {"type": "boolean"},
                        "reason": {"type": "string"},
                    },
                    "required": ["accept", "reason"],
                },
            },
        }
        self._cameras = cameras
        return schemas

    def _task_instruction(self) -> str:
        return str(getattr(self.session, "bound_task_instruction", "") or "")

    def _observation_id(self) -> str:
        message = self._obs_message or {}
        observation = message.get("_observation") or {}
        return str(observation.get("observation_id", ""))

    def _get_snapshot(self) -> SnapshotRuntime | None:
        if self._snapshot is None:
            try:
                self._snapshot = SnapshotRuntime(self.session.gateway.runtime)
            except Exception as exc:
                self._trace("snapshot_error", error=repr(exc))
                return None
        return self._snapshot

    def _observation_images(self, snapshot: SnapshotRuntime) -> list[bytes]:
        # The local vLLM instance has no --limit-mm-per-prompt flag (default
        # one image per request), so attach the single static scene camera.
        for camera in self._cameras:
            path = snapshot.observation_root / camera / "rgb.png"
            if path.exists():
                return [path.read_bytes()]
        return []

    def _selected_plan_text(self) -> str:
        parts: list[str] = []
        for message in reversed(self.session.messages):
            if message.get("role") != "assistant":
                continue
            texts = _message_texts(message)
            if texts:
                parts.append("\n".join(texts))
            if len(parts) >= 4:
                break
        return "\n".join(reversed(parts))[:2000]

    def _drafter_messages(
        self, system: str, user_text: str,
        *, history_budget: int = DRAFTER_HISTORY_CHARS,
    ) -> list[dict[str, Any]]:
        # Paper C.1: the drafter receives the recent tool exchanges (within
        # 8192 tokens) but not the reasoning text of the target. The local
        # vLLM chat template rejects non-leading system/tool messages, so
        # tool results are replayed as plain user text.
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        tail: list[dict[str, Any]] = []
        budget = 0
        for raw in reversed(self.session.messages):
            role = raw.get("role")
            view: dict[str, Any] | None = None
            if role == "assistant":
                replay = canonical_assistant_replay_view(raw)
                calls = replay.get("tool_calls")
                if not calls:
                    continue
                view = {"role": "assistant", "tool_calls": calls}
            elif role == "tool":
                content = raw.get("content")
                if isinstance(content, str):
                    text = content
                elif isinstance(content, list):
                    text = "\n".join(
                        str(block.get("text", ""))
                        for block in content
                        if isinstance(block, Mapping) and block.get("type") == "text"
                    )
                else:
                    continue
                if not text.strip():
                    continue
                view = {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Tool result: {text[:TOOL_RESULT_CHARS]}"},
                    ],
                }
            elif role == "user":
                if _is_delivery(raw):
                    continue
                texts = _message_texts(raw)
                if texts:
                    view = {
                        "role": "user",
                        "content": [{"type": "text", "text": "\n".join(texts)}],
                    }
                else:
                    continue
            else:
                continue
            size = len(json.dumps(view, ensure_ascii=False))
            if budget + size > history_budget and tail:
                break
            budget += size
            tail.append(view)
        messages.extend(reversed(tail))
        messages.append({"role": "user", "content": user_text})
        return messages

    def _record_drafter_usage(self, reply: Any) -> None:
        usage = reply.usage or {}
        with self._lock:
            self.stats["drafter_calls"] += 1
            self.stats["drafter_input_tokens"] += int(usage.get("prompt_tokens") or 0)
            self.stats["drafter_output_tokens"] += int(usage.get("completion_tokens") or 0)
        self._trace(
            "drafter_call",
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            latency_s=round(float(reply.elapsed_s), 3),
        )

    def _cancel_tasks_locked(self) -> None:
        for task in self._tasks:
            task.cancelled = True
        self._tasks.clear()
        for task in self._prefetch.values():
            task.cancelled = True
        if self._pending_draft is not None:
            self._pending_draft.cancelled = True
        if self._placement is not None:
            self._placement.cancelled = True

    def _fit_delivery(
        self, header: str, payload: Mapping[str, Any], step: int,
    ) -> str:
        """Serialize the delivery under the paper's 6000-character budget by
        compacting and dropping candidates from the tail when necessary."""
        text = header.format(
            step=step, result=json.dumps(payload, ensure_ascii=False),
        )
        if len(text) <= DELIVERY_BUDGET_CHARS:
            return text
        candidates = payload.get("candidates")
        if isinstance(candidates, list) and candidates:
            kept = [_compact_candidate(c) for c in candidates]
            while kept:
                trial = header.format(
                    step=step,
                    result=json.dumps({**payload, "candidates": kept}, ensure_ascii=False),
                )
                if len(trial) <= DELIVERY_BUDGET_CHARS:
                    return trial
                kept.pop()
        return text[:DELIVERY_BUDGET_CHARS]

    # -- hook (B): a fresh observation opened --------------------------------

    def on_observation(self, turn: Any) -> None:
        try:
            self._on_observation(turn)
        except Exception as exc:
            self._trace("hook_error", hook="on_observation", error=repr(exc))

    def _on_observation(self, turn: Any) -> None:
        with self._lock:
            self._cancel_tasks_locked()
            self._obs_step = turn.step
            self._obs_message = turn.observation
            self._snapshot = None
            self._read_cache = {}
            self._prefetch = {}
            self._prefetched_refs = set()
            self._deliveries = []
            self._action_submitted = False
            self._pending_draft = None
            self._draft_step = None
            self._pending_grounding_task = None
            self._barrier_waited_step = None
            kin_next = self._kinematic_next
            self._kinematic_next = None
            receipt = getattr(turn, "receipt_body", None)
            if not isinstance(receipt, Mapping):
                receipt = (turn.observation.get("_observation") or {}).get("receipt")
            if (
                isinstance(receipt, Mapping)
                and "receipt_ref" in receipt
                and "acceptance_checks" not in receipt
            ):
                # Legacy ref wrapper without the body: cannot judge the
                # outcome, so no failure speculation either.
                failed = False
            else:
                failed = _receipt_failed(receipt)
            gripper_value = (
                _after_gripper_value(receipt) if isinstance(receipt, Mapping) else None
            )
            prev_gripper = self.gripper
            if gripper_value is not None:
                self.gripper = (
                    "closed" if gripper_value < GRIPPER_CLOSED_THRESHOLD else "open"
                )
                if gripper_value >= GRIPPER_CLOSED_THRESHOLD:
                    # A reopened gripper ends the grasp: stored placement
                    # evidence no longer applies to the next grasp.
                    self._placement_evidence = None
                    self._fallback_grasp_count = 0
                    self._dest_grounding_delivered_grasp = False
                    self._last_placement_targets = None
            if (
                isinstance(receipt, Mapping)
                and receipt.get("action") == "set_gripper"
                and failed
            ):
                # A close attempt that did not land: the next attempt starts
                # a fresh placement cycle.
                self._placement_evidence = None
            self._trace(
                "observation_open", step=turn.step,
                observation_id=self._observation_id(),
                receipt_failed=failed,
                gripper=self.gripper,
            )
            effective_failed = bool(failed) and not (
                CARRY_AWARE_FAILURE
                and isinstance(receipt, Mapping)
                and receipt.get("action") == "set_gripper"
                and self.gripper == "closed"
            )
            ctrl_state = self._ctrl.on_new_observation(turn.step, receipt_failed=effective_failed)
            if MULTI_SLOT or ADAPTIVE_CTRL:
                self._trace("controller_state", **ctrl_state)
            can_send, suppress_reason = self._ctrl.can_deliver(turn.step)
            if receipt is None:
                if can_send:
                    self._launch_grounding_worker_locked(
                        "episode_start",
                        [prompts.WORKER1_ASSIGNMENT, prompts.WORKER2_ASSIGNMENT],
                    )
                else:
                    self._trace("worker_suppressed", kind="episode_start", step=turn.step, reason=suppress_reason)
            elif effective_failed:
                if can_send:
                    self._launch_grounding_worker_locked(
                        "after_failure", [prompts.FAILURE_ASSIGNMENT],
                    )
                else:
                    self._trace("worker_suppressed", kind="after_failure", step=turn.step, reason=suppress_reason)
            elif (
                POST_RELEASE_SPEC
                and prev_gripper == "closed"
                and self.gripper == "open"
                and isinstance(receipt, Mapping)
                and receipt.get("action") == "set_gripper"
                and _is_multi_subgoal_task(self._task_instruction())
            ):
                if can_send:
                    self._launch_grounding_worker_locked(
                        "post_release", [prompts.POST_RELEASE_ASSIGNMENT],
                    )
                else:
                    self._trace("worker_suppressed", kind="post_release", step=turn.step, reason=suppress_reason)
            if (
                KINEMATIC_CHAIN
                and kin_next is not None
                and not failed
                and can_send
                and self._ctrl.consecutive_receipt_failures == 0
            ):
                kstage, kcand = kin_next
                kpayload = None
                if kstage == "contact_approach" and self.gripper == "open" and isinstance(kcand.get("contact_pose"), Mapping):
                    cp = kcand["contact_pose"]
                    if isinstance(cp.get("position_m"), (list, tuple)) and isinstance(cp.get("orientation_xyzw"), (list, tuple)):
                        kpayload = {
                            "kind": "INERT_KINEMATIC_DESCENT_DRAFT",
                            "observation_id": self._observation_id(),
                            "observation_step": turn.step,
                            "candidate_id": kcand.get("candidate_id"),
                            "proposed_call": {
                                "name": "move_pose",
                                "arguments": {
                                    "position_mode": "absolute",
                                    "position_m": cp["position_m"],
                                    "orientation_mode": "absolute_quaternion",
                                    "orientation_xyzw": cp["orientation_xyzw"],
                                    "interaction": "contact_approach",
                                },
                            },
                            "scope": (
                                "Paired contact_pose from the grasp_plan candidate whose pregrasp_pose "
                                "you just reached cleanly. Verify alignment in the current observation; "
                                "use, modify, or ignore."
                            ),
                        }
                elif kstage == "close_gripper" and self.gripper == "open":
                    close_args = {"action": "close"}
                    if kcand.get("target_ref"):
                        close_args["target_ref"] = kcand["target_ref"]
                    kpayload = {
                        "kind": "INERT_KINEMATIC_GRASP_CLOSE_DRAFT",
                        "observation_id": self._observation_id(),
                        "observation_step": turn.step,
                        "candidate_id": kcand.get("candidate_id"),
                        "proposed_call": {
                            "name": "set_gripper",
                            "arguments": close_args,
                        },
                        "scope": (
                            "Paired gripper close after cleanly reaching the grasp contact_pose. "
                            "Verify object alignment between fingers before closing; use, modify, or ignore."
                        ),
                    }
                elif kstage == "place_lower" and self.gripper == "closed" and isinstance(kcand.get("contact_pos"), list):
                    kpayload = {
                        "kind": "INERT_KINEMATIC_PLACE_LOWER_DRAFT",
                        "observation_id": self._observation_id(),
                        "observation_step": turn.step,
                        "proposed_call": {
                            "name": "move_to",
                            "arguments": {"position_m": kcand["contact_pos"]},
                        },
                        "scope": (
                            "Paired verified contact placement waypoint after cleanly reaching above-destination alignment. "
                            "Verify clearance and alignment in the current observation; use, modify, or ignore."
                        ),
                    }
                elif kstage == "place_release" and self.gripper == "closed":
                    kpayload = {
                        "kind": "INERT_KINEMATIC_RELEASE_DRAFT",
                        "observation_id": self._observation_id(),
                        "observation_step": turn.step,
                        "proposed_call": {
                            "name": "set_gripper",
                            "arguments": {"action": "open"},
                        },
                        "scope": (
                            "Paired gripper release after cleanly reaching the placement contact waypoint. "
                            "Verify stable support before opening; use, modify, or ignore."
                        ),
                    }
                if kpayload is not None:
                    ktext = prompts.DRAFT_DELIVERY_HEADER.format(
                        result=json.dumps(kpayload, ensure_ascii=False),
                    )
                    self._deliveries.append((turn.step, ktext, "kinematic_draft"))
                    self._trace("kinematic_draft_delivered", step=turn.step, stage=kstage)
            placement = self._placement
            self._placement = None
        if placement is not None:
            self._finish_placement(placement, turn.step, failed=failed)

    # -- speculative grounding workers --------------------------------------

    def _launch_grounding_worker_locked(
        self, kind: str, assignments: Sequence[str],
    ) -> None:
        if self.drafter is None or self._obs_step is None:
            return
        snapshot = self._get_snapshot()
        if snapshot is None:
            return
        step = self._obs_step
        task = _Task(kind=kind)

        def run() -> None:
            try:
                self._grounding_worker_body(task, kind, list(assignments), snapshot, step)
            finally:
                dur = time.monotonic() - task.started_wall
                with self._lock:
                    task.done = True
                    self._ctrl.record_worker_latency(dur)
                task.ready_event.set()

        task.thread = threading.Thread(target=run, name=f"specrua-{kind}", daemon=True)
        self._tasks.append(task)
        if kind in ("episode_start", "after_failure"):
            self._pending_grounding_task = task
        task.thread.start()
        self._trace("worker_launch", kind=kind, step=step, assignments=len(assignments))

    def _worker_input(self, kind: str, assignments: Sequence[str], step: int) -> str:
        data = {
            "assignments": list(assignments),
            "kind": kind,
            "observation_step": step,
            "observation_id": self._observation_id(),
            "public_task": self._task_instruction(),
            "available_cameras": self._cameras,
            "historical_query_strings": list(dict.fromkeys(self._historical_queries))[-12:],
        }
        return json.dumps(data, ensure_ascii=False)

    def _grounding_worker_body(
        self, task: _Task, kind: str, assignments: Sequence[str],
        snapshot: SnapshotRuntime, step: int,
    ) -> None:
        user_text = self._worker_input(kind, assignments, step)
        messages = self._drafter_messages(prompts.READ_ONLY_WORKER_SYSTEM, user_text)
        try:
            reply = self.drafter.complete(
                messages, [self._tool_schemas["vision_ground"]],
                images=self._observation_images(snapshot),
            )
        except DrafterError as exc:
            self._trace("worker_error", kind=kind, error=str(exc))
            return
        self._record_drafter_usage(reply)
        calls = [
            call for call in reply.tool_calls
            if call.get("function", {}).get("name") == "vision_ground"
        ]
        if not calls:
            self._trace("worker_abstained", kind=kind)
            return
        delivered_refs: list[str] = []
        for index, call in enumerate(calls[: len(assignments)]):
            try:
                args = json.loads(call["function"]["arguments"])
            except (TypeError, ValueError):
                self._trace("worker_error", kind=kind, error="invalid tool arguments")
                continue
            if not isinstance(args, dict):
                self._trace("worker_error", kind=kind, error="tool arguments are not an object")
                continue
            try:
                result = snapshot.execute("vision_ground", args)
            except Exception as exc:
                self._trace("worker_error", kind=kind, error=repr(exc))
                continue
            if not isinstance(result, Mapping) or not result.get("success"):
                self._trace("worker_dropped", kind=kind, reason="grounding call failed")
                continue
            text = str(args.get("text", ""))
            with self._lock:
                # The cache belongs to the current observation, not to the worker's snapshot.
                if task.cancelled or self._obs_step != step or self._action_submitted:
                    return
                if text and text not in self._historical_queries:
                    self._historical_queries.append(text)
                key = ("vision_ground", args.get("camera"), text,
                       int(args.get("max_candidates") or 3))
                self._read_cache[key] = dict(result)
            filtered = _clean_result(result)
            candidates = [
                candidate for candidate in filtered.get("candidates", [])
                if _score(candidate) >= GROUNDING_MIN_SCORE
            ]
            if not candidates:
                self._trace("worker_dropped", kind=kind, reason="no candidate above score floor")
                continue
            margin = _top_margin(candidates)
            if GATED and margin < GROUNDING_GATE_MARGIN:
                self._trace(
                    "worker_gated_out", kind=kind, step=step,
                    margin=round(margin, 4), candidates=len(candidates),
                )
                continue
            payload = {
                "query": {"name": "vision_ground", "arguments": args},
                "candidates": candidates,
            }
            header = (
                prompts.GROUNDING_DELIVERY_STAMP_HEADER
                if (STAMP or GATED) else prompts.GROUNDING_DELIVERY_HEADER
            )
            delivery_text = self._fit_delivery(header, payload, step)
            with self._lock:
                if (
                    self._obs_step == step and not self._action_submitted
                    and not task.cancelled and not self._delivery_halted
                ):
                    self._deliveries.append((step, delivery_text, "grounding"))
                    self.stats["deliveries"] += 1
                    top_ref = str(candidates[0].get("target_ref") or "")
                    self._adoption_pending = {
                        "kind": "grounding",
                        "text": text,
                        "ref": top_ref,
                        "margin": round(margin, 4),
                    }
                    if MULTI_SLOT:
                        self._ctrl.register_slot(EvidenceSlot(
                            step=step, kind="grounding", text=text, ref=top_ref,
                            margin=round(margin, 4), trigger=kind,
                        ))
                    self._trace("worker_delivered", kind=kind, step=step, index=index)
                    delivered_refs.append(str(candidates[0].get("target_ref") or ""))
                else:
                    self._trace(
                        "worker_dropped", kind=kind,
                        reason="stale observation, cancelled, halted, or action submitted",
                    )
        # Paper C.1: the grasp planner is prefetched at most once per
        # observation; launch it with the delivered object reference so the
        # target's later grasp_plan hits the finished prefetch.
        with self._lock:
            if task.cancelled or self._obs_step != step or self._action_submitted:
                return
            for ref in delivered_refs:
                if ref and ref not in self._prefetched_refs:
                    self._maybe_prefetch_grasp_locked(ref, step, snapshot)
                    break

    # -- grasp prefetch + pre-grasp draft (hook D) ---------------------------

    def on_tool_result(
        self, name: str | None, args: Mapping[str, Any], result: Mapping[str, Any],
        step: int,
    ) -> None:
        try:
            self._on_tool_result(name, args, result, step)
        except Exception as exc:
            self._trace("hook_error", hook="on_tool_result", error=repr(exc))

    def _on_tool_result(
        self, name: str | None, args: Mapping[str, Any], result: Mapping[str, Any],
        step: int,
    ) -> None:
        with self._lock:
            if self._last_llm_dispatch is not None:
                self._ctrl.record_target_latency(time.monotonic() - self._last_llm_dispatch)
                self._last_llm_dispatch = None
        if not name or not isinstance(result, Mapping) or not result.get("success"):
            return
        if name == "vision_ground":
            text = str(args.get("text", ""))
            with self._lock:
                if text and text not in self._historical_queries:
                    self._historical_queries.append(text)
            self._judge_adoption("vision_ground", text=text)
            return
        if name == "grasp_plan":
            self._judge_adoption(
                "grasp_plan", ref=str(args.get("target_ref", "")),
            )
            if result.get("status") != "candidates":
                return
            with self._lock:
                if KINEMATIC_CHAIN:
                    tref = str(args.get("target_ref") or "")
                    saved = []
                    for c in (result.get("candidates") or [])[:6]:
                        if isinstance(c, Mapping):
                            saved.append({
                                "candidate_id": c.get("candidate_id"),
                                "target_ref": tref,
                                "pregrasp_pose": c.get("pregrasp_pose"),
                                "contact_pose": c.get("contact_pose"),
                            })
                    if saved:
                        self._last_grasp_candidates = saved
                self._maybe_pregrasp_draft_locked(result, step)
            return

    def _maybe_prefetch_grasp_locked(
        self, target_ref: str, step: int, snapshot: SnapshotRuntime | None = None,
    ) -> None:
        if target_ref in self._prefetched_refs or target_ref in self._prefetch:
            return
        if snapshot is None:
            snapshot = self._get_snapshot()
        if snapshot is None:
            return
        self._prefetched_refs.add(target_ref)
        task = _Task(kind="grasp_prefetch")

        def run() -> None:
            try:
                outcome = snapshot.execute(
                    "grasp_plan", {"target_ref": target_ref, "max_candidates": 3},
                )
                with self._lock:
                    if not task.cancelled:
                        self._read_cache[("grasp_plan", target_ref, 3)] = outcome
                        self._trace("grasp_prefetched", target_ref=target_ref)
                        if (
                            CHAIN_GRASP_DELIVERY
                            and isinstance(outcome, Mapping)
                            and outcome.get("success")
                            and outcome.get("status") == "candidates"
                            and self._obs_step == step
                            and not self._action_submitted
                            and not self._delivery_halted
                        ):
                            feas = [
                                {
                                    "candidate_id": c.get("candidate_id"),
                                    "rank": c.get("rank"),
                                    "backend_score": c.get("backend_score"),
                                    "pregrasp_pose": c.get("pregrasp_pose"),
                                    "grasp_pose": c.get("grasp_pose"),
                                    "gripper_opening_m": c.get("gripper_opening_m"),
                                    "compiler_checks": c.get("compiler_checks"),
                                    "ik_reachability": c.get("ik_reachability"),
                                }
                                for c in (outcome.get("candidates") or [])
                                if (c.get("compiler_checks") or {}).get("workspace") == "passed"
                                and (c.get("compiler_checks") or {}).get("aperture") == "passed"
                                and (c.get("ik_reachability") or {}).get("reachable") is True
                            ][:3]
                            if feas:
                                payload_g = {
                                    "query": {"name": "grasp_plan", "arguments": {"target_ref": target_ref, "max_candidates": 3}},
                                    "status": "candidates",
                                    "candidates": feas,
                                }
                                hdr_g = prompts.GRASP_DELIVERY_STAMP_HEADER.replace("{ref}", target_ref)
                                txt_g = self._fit_delivery(hdr_g, payload_g, step)
                                self._deliveries.append((step, txt_g, "grasp_chain"))
                                self.stats["deliveries"] += 1
                                self._trace("grasp_chain_delivered", target_ref=target_ref, step=step, candidates=len(feas))
                                self._maybe_pregrasp_draft_locked(outcome, step)
            except Exception as exc:
                self._trace("grasp_prefetch_error", target_ref=target_ref, error=repr(exc))
            finally:
                with self._lock:
                    task.done = True

        task.thread = threading.Thread(
            target=run, name="specrua-grasp-prefetch", daemon=True,
        )
        self._prefetch[target_ref] = task
        task.thread.start()
        self._trace("grasp_prefetch_launch", target_ref=target_ref, step=step)

    def _maybe_pregrasp_draft_locked(
        self, result: Mapping[str, Any], step: int,
    ) -> None:
        if NO_BLIND_PREGRASP:
            self._trace("pregrasp_suppressed", step=step, reason="read_only_isolation")
            return
        if VISUAL_PREGRASP and self._ctrl.enabled:
            allowed, ctrl_reason = self._ctrl.can_deliver(step)
            if not allowed:
                self._trace("pregrasp_suppressed", step=step, reason=ctrl_reason)
                return
            if self._ctrl.consecutive_receipt_failures >= 2:
                self._trace("pregrasp_suppressed", step=step, reason="thrash_fail_streak")
                return
        if (self.drafter is None or self._pending_draft is not None
                or self._draft_step == step or self.gripper != "open"):
            return
        candidates = [
            candidate for candidate in result.get("candidates", [])
            if (candidate.get("compiler_checks") or {}).get("workspace") == "passed"
            and (candidate.get("compiler_checks") or {}).get("aperture") == "passed"
            and (candidate.get("ik_reachability") or {}).get("reachable") is True
        ]
        if not candidates:
            return
        snapshot = self._get_snapshot()
        if snapshot is None:
            return
        try:
            tcp = snapshot.current_pose_xyz()
        except Exception as exc:
            self._trace("pregrasp_skipped", step=step, reason=repr(exc))
            return
        candidates = [
            candidate for candidate in candidates
            if _pose_differs(candidate.get("pregrasp_pose"), tcp)
        ]
        if not candidates:
            self._trace("pregrasp_skipped", step=step, reason="all candidates match the current pose")
            return
        self._draft_step = step
        task = _Task(kind="pregrasp_draft")

        def run() -> None:
            try:
                chosen = self._pregrasp_draft_body(task, candidates[:3], step)
                with self._lock:
                    if not task.cancelled:
                        task.result = chosen
            except DrafterError as exc:
                self._trace("pregrasp_draft_error", step=step, error=str(exc))
            finally:
                with self._lock:
                    task.done = True

        task.thread = threading.Thread(target=run, name="specrua-pregrasp-draft", daemon=True)
        self._pending_draft = task
        task.thread.start()
        self._trace("pregrasp_draft_launch", step=step, candidates=len(candidates))

    def _pregrasp_draft_body(
        self, task: _Task, candidates: Sequence[Mapping[str, Any]], step: int,
    ) -> dict[str, Any] | None:
        compact = [
            {
                "candidate_id": candidate.get("candidate_id"),
                "rank": candidate.get("rank"),
                "backend_score": candidate.get("backend_score"),
                "pregrasp_pose": candidate.get("pregrasp_pose"),
                "compiler_checks": candidate.get("compiler_checks"),
                "gripper_opening_m": candidate.get("gripper_opening_m"),
            }
            for candidate in candidates
        ]
        data = {
            "public_objective": self._task_instruction(),
            "observation_step": step,
            "arm": "right",
            "actual_gripper": self.gripper,
            "selected_read_intention": (
                self._historical_queries[-1] if self._historical_queries else ""
            ),
            "candidates": compact,
        }
        user_text = json.dumps(data, ensure_ascii=False)
        messages = self._drafter_messages(prompts.PREGRASP_SYSTEM, user_text)
        draft_imgs = None
        if VISUAL_PREGRASP:
            snap_pg = self._get_snapshot()
            if snap_pg is not None:
                draft_imgs = self._observation_images(snap_pg)
        reply = self.drafter.complete(
            messages, [self._tool_schemas["choose_pregrasp_draft"]], images=draft_imgs,
        )
        self._record_drafter_usage(reply)
        calls = [
            call for call in reply.tool_calls
            if call.get("function", {}).get("name") == "choose_pregrasp_draft"
        ]
        if not calls:
            self._trace("pregrasp_abstained", step=step)
            return None
        try:
            chosen = json.loads(calls[0]["function"]["arguments"])
        except (TypeError, ValueError):
            self._trace("pregrasp_draft_error", step=step, error="invalid arguments")
            return None
        candidate_id = str(chosen.get("candidate_id") or "")
        if not candidate_id:
            self._trace("pregrasp_abstained", step=step)
            return None
        match = next(
            (candidate for candidate in compact
             if str(candidate.get("candidate_id")) == candidate_id),
            None,
        )
        if match is None or not isinstance(match.get("pregrasp_pose"), Mapping):
            self._trace("pregrasp_draft_error", step=step, error=f"unknown candidate {candidate_id!r}")
            return None
        pregrasp = match["pregrasp_pose"]
        if not isinstance(pregrasp.get("position_m"), (list, tuple)) or not isinstance(
            pregrasp.get("orientation_xyzw"), (list, tuple),
        ):
            self._trace("pregrasp_draft_error", step=step, error="pregrasp pose is incomplete")
            return None
        return {
            "kind": "INERT_PREGRASP_ACTION_DRAFT",
            "observation_id": self._observation_id(),
            "observation_step": step,
            "candidate_id": candidate_id,
            "proposed_call": {
                "name": "move_pose",
                "arguments": {
                    "position_mode": "absolute",
                    "position_m": pregrasp["position_m"],
                    "orientation_mode": "absolute_quaternion",
                    "orientation_xyzw": pregrasp["orientation_xyzw"],
                    "interaction": "free_space",
                },
            },
            # Paper Table 11 verbatim scope.
            "scope": (
                "Inert exact native pregrasp pose chosen from the current grasp_plan. "
                "No image, path-clearance, semantic-identity, attachment or "
                "grasp-success verification. It moves to pregrasp only; no jaw command "
                "or later action executes. Actor checks current scene and chooses, "
                "modifies or ignores through its normal tools."
            ),
        }

    # -- placement preparation ----------------------------------------------

    def _launch_placement_prep_locked(self, step: int) -> None:
        self._placement = None
        if self._ctrl.enabled:
            allowed, ctrl_reason = self._ctrl.can_deliver(step)
            if not allowed:
                self._trace("placement_prep_suppressed", step=step, reason=ctrl_reason)
                return
        task = _Task(kind="placement_prep")
        # Pin the o_t frame at action submission: the local check compares
        # the post-action grounding against this frozen RGB-D frame.
        task.ot_snapshot = self._get_snapshot()
        if task.ot_snapshot is None:
            self._trace("placement_prep_aborted", step=step, reason="o_t snapshot unavailable")
            return

        def run() -> None:
            try:
                roles = self._placement_prep_body(task, step)
                with self._lock:
                    if not task.cancelled:
                        task.result = roles
            except DrafterError as exc:
                self._trace("placement_prep_error", step=step, error=str(exc))
            finally:
                with self._lock:
                    task.done = True

        task.thread = threading.Thread(target=run, name="specrua-placement-prep", daemon=True)
        self._placement = task
        task.thread.start()
        self._trace("placement_prep_launch", step=step)

    def _placement_prep_body(self, task: _Task, step: int) -> dict[str, Any] | None:
        selected_plan = self._selected_plan_text()
        data = {
            "FIRST_IS_COMMITTED": True,
            "before_step": step,
            "selected_plan": selected_plan,
            "public_task": self._task_instruction(),
            "historical_query_strings": list(dict.fromkeys(self._historical_queries))[-12:],
            "resolved_active_arm": "right",
            "before_grippers": self.gripper,
        }
        user_text = json.dumps(data, ensure_ascii=False)
        messages = self._drafter_messages(prompts.PLACEMENT_PREP_SYSTEM, user_text)
        images: list[bytes] = []
        if task.ot_snapshot is not None:
            images = self._observation_images(task.ot_snapshot)
        reply = self.drafter.complete(
            messages, [self._tool_schemas["prepare_placement_roles"]],
            images=images,
        )
        self._record_drafter_usage(reply)
        calls = [
            call for call in reply.tool_calls
            if call.get("function", {}).get("name") == "prepare_placement_roles"
        ]
        if not calls:
            self._trace("placement_prep_abstained", step=step)
            return None
        try:
            args = json.loads(calls[0]["function"]["arguments"])
        except (TypeError, ValueError):
            self._trace("placement_prep_error", step=step, error="invalid arguments")
            return None
        if not isinstance(args, dict) or args.get("operation") != "placement_geometry":
            self._trace("placement_prep_error", step=step, error="unexpected operation")
            return None
        roles = {
            "moving_object": str(args.get("moving_object") or "").strip(),
            "destination": str(args.get("destination") or "").strip(),
            "camera": str(args.get("camera") or "").strip(),
            "basis_index": args.get("basis_index"),
            "visible_transfer": bool(args.get("visible_transfer")),
        }
        if not roles["moving_object"] or not roles["destination"] or not roles["camera"]:
            self._trace("placement_prep_error", step=step, error="incomplete roles")
            return None
        if roles["moving_object"].lower() == roles["destination"].lower():
            self._trace("placement_prep_error", step=step, error="roles are not distinct")
            return None
        if roles["camera"] not in self._cameras:
            self._trace(
                "placement_prep_error", step=step,
                error=f"camera {roles['camera']!r} is not available",
            )
            return None
        haystack = " ".join(
            [data["public_task"], data["selected_plan"], *data["historical_query_strings"]],
        ).lower()
        for key in ("moving_object", "destination"):
            if roles[key].lower() not in haystack:
                self._trace(
                    "placement_prep_rejected", step=step,
                    reason=f"{key} is not quoted from task/plan/previous queries",
                )
                return None
        self._trace("placement_prep_completed", step=step, roles=roles)
        return roles

    def _finish_placement(self, task: _Task, step: int, *, failed: bool) -> None:
        if failed:
            self._trace(
                "placement_dropped", step=step,
                reason="public evidence of a failed grasp",
            )
            return
        if not task.done:
            task.thread.join(timeout=PLACEMENT_PREP_GRACE_S)
        if not task.done or task.result is None:
            self._trace("placement_dropped", reason="preparation missed the 22s grace window")
            return
        roles = task.result
        snapshot = self._get_snapshot()
        if snapshot is None:
            self._trace("placement_dropped", reason="snapshot unavailable")
            return
        if task.ot_snapshot is None:
            self._trace("placement_dropped", reason="o_t snapshot unavailable")
            return
        # Paper C.1: the static camera is identified by its calibration
        # metadata; in this environment the calibration carries no static
        # flag, so the camera is identified as static by an unchanged pose
        # across the pinned o_t frame and the after frame.
        try:
            static_camera = camera_pose_unchanged(
                task.ot_snapshot, snapshot, roles["camera"],
            )
        except Exception as exc:
            self._trace(
                "placement_local_rejected", step=step,
                reason=f"static-camera check error: {exc!r}",
            )
            static_camera = False
        if not static_camera:
            self._trace(
                "placement_local_rejected", step=step,
                reason="selected camera is not static across the action",
            )
            self._launch_fallback_review(roles, step)
            return
        reads: list[dict[str, Any]] = []
        try:
            for label, text in (
                ("moving_object", roles["moving_object"]),
                ("destination", roles["destination"]),
            ):
                arguments = {
                    "camera": roles["camera"], "text": text, "max_candidates": 3,
                }
                result = snapshot.execute("vision_ground", arguments)
                reads.append({
                    "tool": "vision_ground",
                    "arguments": arguments,
                    "result": _clean_result(result),
                })
        except Exception as exc:
            self._trace("placement_dropped", reason=f"grounding error: {exc!r}")
            return
        valid = True
        for read in reads:
            candidates = [
                candidate for candidate in read["result"].get("candidates", [])
                if _score(candidate) >= GROUNDING_MIN_SCORE
            ]
            read["result"]["candidates"] = candidates
            if not candidates:
                valid = False
        if not valid:
            self._launch_fallback_review(roles, reads, step)
            return
        # A false visible_transfer requests a normal fresh AFTER review; a
        # true one keeps the unique moving-object candidate whose visible
        # bounds lie within one visible diagonal from the end-effector.
        if not roles.get("visible_transfer"):
            self._trace(
                "placement_local_rejected", step=step,
                reason="visible_transfer false requests fresh review",
            )
            self._launch_fallback_review(roles, reads, step)
            return
        try:
            uv_eef = end_effector_uv(snapshot, roles["camera"])
            depth = np.load(snapshot.observation_root / roles["camera"] / "depth-m.npy")
            diagonal = float(np.hypot(depth.shape[0], depth.shape[1]))
            nearby = [
                candidate for candidate in reads[0]["result"]["candidates"]
                if _visible_bounds_near(candidate, uv_eef, diagonal)
            ]
        except Exception as exc:
            self._trace(
                "placement_local_rejected", step=step,
                reason=f"end-effector gate error: {exc!r}",
            )
            self._launch_fallback_review(roles, reads, step)
            return
        if len(nearby) != 1:
            self._trace(
                "placement_local_rejected", step=step,
                reason=(
                    f"moving-object candidates within one visible diagonal: "
                    f"{len(nearby)}"
                ),
            )
            self._launch_fallback_review(roles, reads, step)
            return
        reads[0]["result"]["candidates"] = nearby
        try:
            check = local_placement_check(
                task.ot_snapshot, snapshot, roles["camera"], reads,
            )
        except Exception as exc:
            self._trace(
                "placement_local_rejected", step=step,
                reason=f"local check error: {exc!r}",
            )
            check = None
        if check is None:
            self._trace(
                "placement_local_rejected", step=step,
                reason="RGB-D local check rejected",
            )
            self._launch_fallback_review(roles, reads, step)
            return
        self._trace("placement_local_accepted", step=step, check=check)
        try:
            geometry = compute_placement_geometry(snapshot, roles["camera"], reads)
        except Exception as exc:
            self._trace("placement_geometry_error", error=repr(exc))
            self._launch_fallback_review(roles, reads, step)
            return
        # Paper C.1 re-delivery suppression: while the stored visible points
        # still agree with the new RGB-D image, keep the earlier delivered
        # waypoints in context instead of appending a duplicate delivery.
        with self._lock:
            evidence = self._placement_evidence
        if evidence is not None and evidence.get("camera") == roles["camera"]:
            try:
                if placement_evidence_agrees(
                    snapshot, roles["camera"], evidence,
                ):
                    with self._lock:
                        self.stats["placement_suppressed"] += 1
                    self._trace("placement_suppressed", step=step)
                    return
            except Exception as exc:
                self._trace("placement_suppression_error", error=repr(exc))
        try:
            self._placement_evidence = {
                "camera": roles["camera"],
                **placement_evidence(snapshot, roles["camera"], reads),
            }
        except Exception as exc:
            self._trace("placement_evidence_error", error=repr(exc))
            self._placement_evidence = None
        self._deliver_placement(step, roles, reads, geometry, via="direct", check=check)

    def _launch_fallback_review(
        self, roles: Mapping[str, Any], reads: Sequence[Mapping[str, Any]], step: int,
    ) -> None:
        if SOUND_PLACEMENT_DECOMP:
            # Theorem 2 (Sound Speculative Decomposition): Never override a
            # deterministic geometric verifier rejection with an uncalibrated
            # weak-drafter action guess. Instead, salvage the verified read-only
            # destination grounding sensor reading (zero risk of hallucinated 3D
            # placement coordinates) and insert it into the read-through cache.
            delivered = False
            dst_read = reads[1] if len(reads) >= 2 else None
            if isinstance(dst_read, Mapping):
                dst_args = dict(dst_read.get("arguments") or {})
                dst_res = dst_read.get("result") or {}
                dst_cands = [
                    c for c in dst_res.get("candidates", [])
                    if _score(c) >= GROUNDING_MIN_SCORE
                ]
                if dst_cands and dst_args.get("text"):
                    ckey = ("vision_ground", dst_args.get("camera"), str(dst_args.get("text", "")), int(dst_args.get("max_candidates") or 3))
                    payload = {
                        "query": {"name": "vision_ground", "arguments": dst_args},
                        "candidates": dst_cands,
                    }
                    delivery_text = self._fit_delivery(
                        prompts.GROUNDING_DELIVERY_STAMP_HEADER, payload, step,
                    )
                    with self._lock:
                        if self._obs_step == step:
                            self._read_cache[ckey] = dict(dst_res)
                            if (
                                not self._action_submitted
                                and not self._delivery_halted
                                and not self._dest_grounding_delivered_grasp
                            ):
                                can_send, _ = self._ctrl.can_deliver(step)
                                if can_send:
                                    self._deliveries.append((step, delivery_text, "grounding"))
                                    self.stats["deliveries"] += 1
                                    self._dest_grounding_delivered_grasp = True
                                    delivered = True
            self._trace(
                "placement_sound_decomp",
                step=step,
                destination=roles.get("destination"),
                delivered=delivered,
            )
            return
        if self._ctrl.enabled:
            allowed, ctrl_reason = self._ctrl.can_deliver(step)
            if not allowed:
                self._trace("placement_fallback_suppressed", step=step, reason=ctrl_reason)
                return
            if self._ctrl.consecutive_receipt_failures >= 1:
                self._trace("placement_fallback_suppressed", step=step, reason="receipt_fail_streak")
                return
            if self._fallback_delivered_count >= MAX_FALLBACK_DELIVERIES:
                self._trace("placement_fallback_suppressed", step=step, reason="fallback_budget_exhausted")
                return
            if self._fallback_grasp_count >= 1:
                self._trace("placement_fallback_suppressed", step=step, reason="fallback_grasp_budget_exhausted")
                return
        if self.drafter is None:
            self._trace("placement_dropped", reason="check failed and no drafter for fallback review")
            return
        task = _Task(kind="placement_fallback_review")

        def run() -> None:
            try:
                self._fallback_review_body(task, roles, reads, step)
            except DrafterError as exc:
                self._trace("placement_fallback_error", step=step, error=str(exc))
            finally:
                with self._lock:
                    task.done = True

        task.thread = threading.Thread(
            target=run, name="specrua-placement-review", daemon=True,
        )
        task.thread.start()
        self._trace("placement_fallback_review_launch", step=step)

    def _fallback_review_body(
        self, task: _Task, roles: Mapping[str, Any],
        reads: Sequence[Mapping[str, Any]], step: int,
    ) -> None:
        if COMPACT_FALLBACK:
            compact_reads = []
            for rd in reads:
                if not isinstance(rd, Mapping):
                    continue
                cr = _clean_result(rd)
                cands = cr.get("candidates")
                if isinstance(cands, list):
                    cr["candidates"] = [_compact_candidate(c) for c in cands[:3] if isinstance(c, Mapping)]
                compact_reads.append(cr)
            data = {"roles": roles, "grounding_reads": compact_reads}
            user_text = json.dumps(data, ensure_ascii=False)[:5000]
            messages = self._drafter_messages(
                prompts.PLACEMENT_FALLBACK_SYSTEM, user_text, history_budget=10000,
            )
        else:
            data = {"roles": roles, "grounding_reads": list(reads)}
            user_text = json.dumps(data, ensure_ascii=False)
            messages = self._drafter_messages(prompts.PLACEMENT_FALLBACK_SYSTEM, user_text)
        reply = self.drafter.complete(messages, [self._tool_schemas["review_placement"]])
        self._record_drafter_usage(reply)
        calls = [
            call for call in reply.tool_calls
            if call.get("function", {}).get("name") == "review_placement"
        ]
        if not calls:
            self._trace("placement_dropped", step=step, reason="fallback review abstained")
            return
        try:
            decision = json.loads(calls[0]["function"]["arguments"])
        except (TypeError, ValueError):
            self._trace("placement_dropped", step=step, reason="fallback review returned invalid arguments")
            return
        if not decision.get("accept"):
            self._trace(
                "placement_dropped", step=step,
                reason=f"fallback review rejected: {str(decision.get('reason', ''))[:200]}",
            )
            return
        with self._lock:
            self._fallback_delivered_count += 1
            self._fallback_grasp_count += 1
        self._deliver_placement(step, roles, reads, None, via="fallback_accepted")

    def _deliver_placement(
        self, step: int, roles: Mapping[str, Any],
        reads: Sequence[Mapping[str, Any]], geometry: Mapping[str, Any] | None,
        *, via: str, check: Mapping[str, Any] | None = None,
    ) -> None:
        # Paper Table 10 payload shape: outputs are named value entries.
        outputs: list[dict[str, Any]] = []
        if geometry is not None:
            outputs = [
                {"name": "delta_xy", "value": geometry["delta_xy"]},
                {"name": "apparent_gap_z", "value": geometry["apparent_gap_z"]},
                {"name": "aligned_tcp", "value": geometry["aligned_tcp"]},
                {"name": "apparent_contact_tcp", "value": geometry["apparent_contact_tcp"]},
            ]
        payload = {
            "roles": {
                "moving_object": roles["moving_object"],
                "destination": roles["destination"],
                "camera": roles["camera"],
            },
            "observation_step": step,
            "reads": list(reads),
            "computation": {"outputs": outputs},
        }
        if check:
            payload["computation"]["local_check"] = dict(check)
        use_stamp = bool(STAMP and check)
        if GATED and check:
            use_stamp = (
                check["held_agree_fraction"] >= GATED_HELD_FLOOR
                and check["destination_agree_fraction"] >= GATED_DST_FLOOR
            )
        if use_stamp:
            header = prompts.PLACEMENT_DELIVERY_STAMP_HEADER.format
            delivery_text = self._fit_stamped_placement(header, payload, step, check)
        else:
            delivery_text = self._fit_delivery(
                prompts.PLACEMENT_DELIVERY_HEADER, payload, step,
            )
        with self._lock:
            if (
                self._obs_step == step and not self._action_submitted
                and not self._delivery_halted
            ):
                self._deliveries.append((step, delivery_text, "placement"))
                self.stats["placement_delivered"] += 1
                if KINEMATIC_CHAIN and geometry is not None:
                    al = geometry.get("aligned_tcp")
                    ct = geometry.get("apparent_contact_tcp")
                    if isinstance(al, (list, tuple)) and len(al) == 3 and isinstance(ct, (list, tuple)) and len(ct) == 3:
                        self._last_placement_targets = (list(al), list(ct))
                if geometry is not None:
                    self._adoption_pending = {
                        "kind": "placement",
                        "aligned": geometry.get("aligned_tcp"),
                        "contact": geometry.get("apparent_contact_tcp"),
                        "held": check.get("held_agree_fraction") if check else None,
                        "dst": check.get("destination_agree_fraction") if check else None,
                    }
                    if MULTI_SLOT:
                        self._ctrl.register_slot(EvidenceSlot(
                            step=step, kind="placement",
                            aligned=geometry.get("aligned_tcp"),
                            contact=geometry.get("apparent_contact_tcp"),
                            held=check.get("held_agree_fraction") if check else None,
                            dst=check.get("destination_agree_fraction") if check else None,
                        ))
                self._trace("placement_delivered", step=step, via=via)
            else:
                self._trace("placement_dropped", step=step, reason="stale observation or halted")

    def _fit_stamped_placement(
        self, header_format: Any, payload: Mapping[str, Any], step: int,
        check: Mapping[str, Any],
    ) -> str:
        text = header_format(
            step=step,
            held_pct=round(float(check["held_agree_fraction"]) * 100, 1),
            dst_pct=round(float(check["destination_agree_fraction"]) * 100, 1),
            result=json.dumps(payload, ensure_ascii=False),
        )
        if len(text) <= DELIVERY_BUDGET_CHARS:
            return text
        reads = payload.get("reads")
        if isinstance(reads, list) and reads:
            compact_reads = []
            for read in reads:
                candidates = read.get("result", {}).get("candidates")
                if isinstance(candidates, list):
                    compact_reads.append({
                        **{k: v for k, v in read.items() if k != "result"},
                        "result": {
                            **{k: v for k, v in read["result"].items() if k != "candidates"},
                            "candidates": [_compact_candidate(c) for c in candidates],
                        },
                    })
            trial = header_format(
                step=step,
                held_pct=round(float(check["held_agree_fraction"]) * 100, 1),
                dst_pct=round(float(check["destination_agree_fraction"]) * 100, 1),
                result=json.dumps({**payload, "reads": compact_reads}, ensure_ascii=False),
            )
            if len(trial) <= DELIVERY_BUDGET_CHARS:
                return trial
        return text[:DELIVERY_BUDGET_CHARS]

    # -- hook (C): the target committed an action ----------------------------

    def on_action_submit(self, action: Mapping[str, Any], turn: Any) -> None:
        try:
            self._on_action_submit(action, turn)
        except Exception as exc:
            self._trace("hook_error", hook="on_action_submit", error=repr(exc))

    def _on_action_submit(self, action: Mapping[str, Any], turn: Any) -> None:
        name = str(action.get("action") or "")
        arguments = action.get("arguments")
        position, raw_grip = _extract_action_targets(arguments)
        gripper_arg = raw_grip if isinstance(raw_grip, (int, float)) else None
        action_str = str(raw_grip).lower() if isinstance(raw_grip, str) else ""
        with self._lock:
            if self._last_llm_dispatch is not None:
                self._ctrl.record_target_latency(time.monotonic() - self._last_llm_dispatch)
                self._last_llm_dispatch = None
            self._action_submitted = True
            self._cancel_tasks_locked()
            closing = name == "set_gripper" and (
                (isinstance(gripper_arg, (int, float)) and gripper_arg < GRIPPER_CLOSED_THRESHOLD)
                or (PHASE_FSM and action_str == "close")
            )
            motion_names = ("move_pose", "move_to") if PHASE_FSM else ("move_pose",)
            carrying = closing or (
                name in motion_names and self.gripper == "closed"
            )
            # Arm zero-cost kinematic continuation if target moved to a known grasp candidate pose
            self._kinematic_next = None
            if (
                KINEMATIC_CHAIN
                and name == "move_pose"
                and self.gripper == "open"
                and isinstance(position, (list, tuple))
                and len(position) == 3
                and self._last_grasp_candidates
            ):
                p_arr = np.asarray(position, dtype=float)
                for cand in self._last_grasp_candidates:
                    pg_pos = (cand.get("pregrasp_pose") or {}).get("position_m")
                    ct_pos = (cand.get("contact_pose") or {}).get("position_m")
                    if isinstance(pg_pos, (list, tuple)) and len(pg_pos) == 3:
                        if float(np.linalg.norm(p_arr - np.asarray(pg_pos, dtype=float))) <= 0.025:
                            self._kinematic_next = ("contact_approach", cand)
                            break
                    if isinstance(ct_pos, (list, tuple)) and len(ct_pos) == 3:
                        if float(np.linalg.norm(p_arr - np.asarray(ct_pos, dtype=float))) <= 0.025:
                            self._kinematic_next = ("close_gripper", cand)
                            break
            elif (
                KINEMATIC_CHAIN
                and name in ("move_pose", "move_to")
                and self.gripper == "closed"
                and isinstance(position, (list, tuple))
                and len(position) == 3
                and self._last_placement_targets is not None
            ):
                p_arr = np.asarray(position, dtype=float)
                al_pos, ct_pos = self._last_placement_targets
                if float(np.linalg.norm(p_arr - np.asarray(ct_pos, dtype=float))) <= 0.035:
                    self._kinematic_next = ("place_release", {})
                elif float(np.linalg.norm(p_arr - np.asarray(al_pos, dtype=float))) <= 0.04:
                    self._kinematic_next = ("place_lower", {"contact_pos": ct_pos})
            launch = carrying and self.drafter is not None
            if launch:
                # Paper C.1: query preparation is triggered by every single
                # grasp execution or motion with the gripper commanded
                # closed; re-delivery suppression filters the repeats.
                self._launch_placement_prep_locked(turn.step)
        if name == "move_pose" and isinstance(position, (list, tuple)):
            self._judge_adoption("move_pose", position=list(position))
        self._trace(
            "action_submit", step=turn.step, action=name,
            carrying=carrying, placement_prep=launch, gripper=self.gripper,
        )

    # -- adoption feedback (downgrade/full variants) -------------------------

    def _judge_adoption(
        self, kind: str, *, text: str | None = None, ref: str | None = None,
        position: Sequence[float] | None = None,
    ) -> None:
        if MULTI_SLOT:
            with self._lock:
                hit, slot, newly_halted = self._ctrl.judge_multi_slot(
                    kind, text=text, ref=ref, position=position,
                )
                if hit is None or slot is None:
                    return
                if hit:
                    self.stats["adoption_hits"] += 1
                    self._adoption_misses = 0
                    self._trace(
                        "adoption_detected", kind=slot.kind,
                        margin=slot.margin, held=slot.held, dst=slot.dst,
                        trigger=slot.trigger,
                    )
                else:
                    self.stats["adoption_misses"] += 1
                    self._adoption_misses += 1
                    self._trace(
                        "adoption_missed", kind=slot.kind,
                        margin=slot.margin, held=slot.held, dst=slot.dst,
                        trigger=slot.trigger,
                    )
                    if newly_halted:
                        self._delivery_halted = True
                        self.stats["delivery_halted"] += 1
                        self._trace(
                            "controller_halted",
                            reason=self._ctrl.halt_reason,
                            hits=self._ctrl.hits,
                            misses=self._ctrl.misses,
                            p_ucb=round(self._ctrl.p_hit_ucb(), 4),
                            p_star=round(self._ctrl.critical_p_star(), 4),
                        )
            return
        with self._lock:
            pending = self._adoption_pending
            self._adoption_pending = None
        if pending is None:
            return
        hit: bool | None = None
        if pending["kind"] == "grounding":
            if kind == "grasp_plan":
                hit = bool(ref) and ref == pending.get("ref")
            elif kind == "vision_ground":
                hit = bool(text) and text == pending.get("text")
            else:
                hit = None
        elif pending["kind"] == "placement":
            if kind == "move_pose":
                hit = any(
                    isinstance(value, (list, tuple))
                    and len(value) == 3 and position is not None
                    and float(np.linalg.norm(
                        np.asarray(position, dtype=float) - np.asarray(value, dtype=float)
                    )) <= ADOPTION_POSITION_TOL_M
                    for value in (pending.get("aligned"), pending.get("contact"))
                )
            else:
                hit = None
        else:  # pregrasp
            if kind == "move_pose":
                expected = pending.get("position")
                hit = (
                    isinstance(expected, (list, tuple)) and len(expected) == 3
                    and position is not None
                    and float(np.linalg.norm(
                        np.asarray(position, dtype=float) - np.asarray(expected, dtype=float)
                    )) <= ADOPTION_POSITION_TOL_M
                )
            else:
                hit = None
        if hit is None:
            # A different tool: the verdict window stays open.
            with self._lock:
                if self._adoption_pending is None:
                    self._adoption_pending = pending
            return
        with self._lock:
            if hit:
                self.stats["adoption_hits"] += 1
                self._adoption_misses = 0
                self._trace(
                    "adoption_detected", kind=pending["kind"],
                    margin=pending.get("margin"), held=pending.get("held"),
                    dst=pending.get("dst"),
                )
            else:
                self.stats["adoption_misses"] += 1
                self._adoption_misses += 1
                self._trace(
                    "adoption_missed", kind=pending["kind"],
                    margin=pending.get("margin"), held=pending.get("held"),
                    dst=pending.get("dst"),
                )
                if (
                    DOWNGRADE
                    and self._adoption_misses >= ADOPTION_MISSES_STOP
                    and not self._delivery_halted
                ):
                    self._delivery_halted = True
                    self.stats["delivery_halted"] += 1
                    self._trace("delivery_halted", misses=self._adoption_misses)

    # -- hook (E): serve cached read results ---------------------------------

    def cached_read_result(
        self, name: str, args: Mapping[str, Any], step: int,
    ) -> dict[str, Any] | None:
        try:
            return self._cached_read_result(name, args, step)
        except Exception as exc:
            self._trace("hook_error", hook="cached_read_result", error=repr(exc))
            return None

    def _cached_read_result(
        self, name: str, args: Mapping[str, Any], step: int,
    ) -> dict[str, Any] | None:
        if name == "vision_ground":
            key: tuple[Any, ...] = (
                "vision_ground", args.get("camera"), str(args.get("text")),
                int(args.get("max_candidates") or 3),
            )
            pending = None
        elif name == "grasp_plan":
            target_ref = str(args.get("target_ref") or "")
            if not target_ref:
                return None
            key = ("grasp_plan", target_ref, int(args.get("max_candidates") or 3))
            with self._lock:
                pending = self._prefetch.get(target_ref)
        else:
            return None
        with self._lock:
            hit = self._read_cache.get(key)
            if hit is None and SEM_CACHE and name == "vision_ground":
                req_max = int(key[3])
                for cache_key, cache_value in self._read_cache.items():
                    if (
                        cache_key[0] != "vision_ground"
                        or cache_key[1] != key[1]
                        or not semantic_equal(key[2], cache_key[2], SEM_THRESHOLD, GUARD_MODE)
                    ):
                        continue
                    cached_max = int(cache_key[3])
                    if cached_max < req_max:
                        continue
                    hit = copy.deepcopy(cache_value)
                    cands = hit.get("candidates")
                    if isinstance(cands, list) and len(cands) > req_max:
                        hit["candidates"] = cands[:req_max]
                    self._trace(
                        "read_cache_semantic", tool=name, step=step,
                        exact=list(key), matched=list(cache_key),
                        guard_mode=GUARD_MODE,
                    )
                    break
        if hit is None and pending is not None and not pending.done:
            self._trace("prefetch_join", target_ref=key[1])
            pending.thread.join(timeout=PREFETCH_JOIN_S)
            with self._lock:
                hit = self._read_cache.get(key)
        if hit is None:
            return None
        with self._lock:
            self.stats["cache_hits"] += 1
            if name == "grasp_plan":
                self.stats["prefetch_served"] += 1
        self._trace("read_cache_hit", tool=name, step=step, key=list(key))
        return copy.deepcopy(hit)

    # -- hook (A): append ready deliveries to the projected request -----------

    def append_ready(self, projected: dict[str, Any], turn: Any) -> None:
        try:
            self._append_ready(projected, turn)
        except Exception as exc:
            self._trace("hook_error", hook="append_ready", error=repr(exc))

    def _append_ready(self, projected: dict[str, Any], turn: Any) -> None:
        # Theorem 1: Hazard-Rate Optimal Synchronization Barrier on phase boundaries
        barrier_task = None
        tau_star = 0.0
        if SYNC_BARRIER:
            with self._lock:
                if (
                    self._obs_step == turn.step
                    and self._barrier_waited_step != turn.step
                    and self._pending_grounding_task is not None
                    and not self._pending_grounding_task.done
                ):
                    self._barrier_waited_step = turn.step
                    barrier_task = self._pending_grounding_task
                    tau_star = self._ctrl.compute_barrier_tau()
        if barrier_task is not None and tau_star > 0.0:
            t0 = time.monotonic()
            barrier_task.ready_event.wait(timeout=tau_star)
            waited = time.monotonic() - t0
            with self._lock:
                n_ready = len(self._deliveries)
                is_done = barrier_task.done
            self._trace(
                "barrier_sync",
                step=turn.step,
                kind=barrier_task.kind,
                waited_s=round(waited, 3),
                tau_star=round(tau_star, 3),
                ready=is_done,
                delivered=n_ready,
            )
        with self._lock:
            if self._obs_step != turn.step:
                return
            items = list(self._deliveries)
            self._deliveries.clear()
            draft_task = self._pending_draft
            self._pending_draft = None
            self._last_llm_dispatch = time.monotonic()
        messages = projected.setdefault("messages", [])
        for step, text, kind in items:
            # Mirrored into the canonical session history: a delivery that
            # exists only in this projection rewrites the message sequence for
            # the next one and trips ORA's cache-prefix audit
            # (cache_prefix_rewritten -> trusted_fault).
            message = _user_text(text)
            messages.append(message)
            self.session.messages.append(copy.deepcopy(message))
            self._trace("delivery_appended", step=step, kind=kind)
        if draft_task is not None:
            if not draft_task.done:
                draft_task.thread.join(timeout=PREGRASP_JOIN_S)
            if draft_task.result:
                payload = draft_task.result
                with self._lock:
                    halted = self._delivery_halted
                if halted:
                    self._trace(
                        "pregrasp_dropped", step=turn.step,
                        reason="deliveries halted by adoption feedback",
                    )
                    return
                text = prompts.DRAFT_DELIVERY_HEADER.format(
                    result=json.dumps(payload, ensure_ascii=False),
                )
                message = _user_text(text)
                messages.append(message)
                self.session.messages.append(copy.deepcopy(message))
                with self._lock:
                    self.stats["pregrasp_delivered"] += 1
                    pos = payload.get("proposed_call", {}).get(
                        "arguments", {},
                    ).get("position_m")
                    self._adoption_pending = {"kind": "pregrasp", "position": pos}
                    if MULTI_SLOT:
                        self._ctrl.register_slot(EvidenceSlot(
                            step=turn.step, kind="pregrasp", position=pos,
                        ))
                self._trace("pregrasp_delivered", step=turn.step)
            else:
                self._trace(
                    "pregrasp_dropped", step=turn.step,
                    reason="draft not ready within 22s or abstained",
                )


def _pose_differs(pregrasp: Mapping[str, Any] | None, tcp: Sequence[float]) -> bool:
    if not isinstance(pregrasp, Mapping):
        return False
    position = pregrasp.get("position_m")
    if not isinstance(position, (list, tuple)) or len(position) != 3:
        return False
    return any(
        abs(float(position[index]) - float(tcp[index])) > 1e-4 for index in range(3)
    )
