"""Anytime-valid gain-law delivery controller and multi-slot evidence registry.

Implements the online control law derived from the non-rollback speculative
gain law:
    E[gain] = P(hit) * c_saved - (1 - P(hit)) * c_perturb * A - c_deliver

Key components:
  1. Multi-slot per-observation evidence registry (eliminates single-slot
     overwrite and race-class bookkeeping misses).
  2. Anytime-valid upper confidence bound (Hoeffding-Ville bound) on P(hit):
     halts delivery only when even the optimistic UCB cannot clear the
     critical hit-rate threshold p*(A_hat), bounding Type-I false-halt
     probability <= delta on beneficial episodes.
  3. Amplification-aware physical thrashing cooldown: detects consecutive
     physical receipt failures following speculative deliveries and pauses
     delivery for a bounded cooldown window instead of permanently halting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from .sem_match import DEFAULT_THRESHOLD, semantic_equal


@dataclass
class EvidenceSlot:
    step: int
    kind: str  # "grounding" | "placement" | "pregrasp"
    text: str | None = None
    ref: str | None = None
    aligned: Sequence[float] | None = None
    contact: Sequence[float] | None = None
    position: Sequence[float] | None = None
    margin: float | None = None
    held: float | None = None
    dst: float | None = None
    trigger: str | None = None
    judged: bool = False


class GainLawController:
    """Multi-slot evidence registry + anytime-valid gain-law controller."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        sem_match: bool = False,
        sem_threshold: float = DEFAULT_THRESHOLD,
        guard_mode: str = "attribute",
        delta: float = 0.05,
        min_samples: int = 5,
        base_cost_ratio: float = 0.45,
        thrash_failures: int = 3,
        cooldown_steps: int = 2,
        position_tol_m: float = 0.015,
    ) -> None:
        self.enabled = enabled
        self.sem_match = sem_match
        self.sem_threshold = sem_threshold
        self.guard_mode = guard_mode
        self.delta = delta
        self.min_samples = min_samples
        # r0 = (c_perturb * A_base + c_deliver) / (c_saved + c_perturb * A_base)
        # Critical hit rate p*(A) = r_eff / (1 + r_eff) when c_deliver << c_saved
        self.base_cost_ratio = base_cost_ratio
        self.thrash_failures = thrash_failures
        self.cooldown_steps = cooldown_steps
        self.position_tol_m = position_tol_m

        self.slots: list[EvidenceSlot] = []
        self.hits: int = 0
        self.misses: int = 0
        self.consecutive_receipt_failures: int = 0
        self.total_receipt_failures: int = 0
        self.cooldown_until_step: int = -1
        self.halted: bool = False
        self.halt_reason: str | None = None
        # Online observations for Theorem 1 (Hazard-Rate Optimal Barrier)
        self.worker_latencies: list[float] = []
        self.target_latencies: list[float] = []
        self.barrier_default_s: float = 2.5
        self.barrier_max_s: float = 2.8

    def on_new_observation(self, step: int, *, receipt_failed: bool) -> dict[str, Any]:
        """Reset per-step slots and update physical-amplification state."""
        # Keep slots only for the active observation (same-step validity)
        self.slots = [s for s in self.slots if s.step == step]
        if receipt_failed:
            self.consecutive_receipt_failures += 1
            self.total_receipt_failures += 1
            if (
                self.enabled
                and self.consecutive_receipt_failures >= self.thrash_failures
            ):
                self.cooldown_until_step = max(
                    self.cooldown_until_step, step + self.cooldown_steps,
                )
        else:
            self.consecutive_receipt_failures = 0
        return {
            "step": step,
            "consecutive_failures": self.consecutive_receipt_failures,
            "cooldown_until": self.cooldown_until_step,
            "halted": self.halted,
            "p_ucb": round(self.p_hit_ucb(), 4),
            "p_star": round(self.critical_p_star(), 4),
        }

    def register_slot(self, slot: EvidenceSlot) -> None:
        self.slots.append(slot)

    def can_deliver(self, step: int) -> tuple[bool, str | None]:
        if not self.enabled:
            return True, None
        if self.halted:
            return False, self.halt_reason or "gain_law_halted"
        if step <= self.cooldown_until_step:
            return False, f"thrash_cooldown(until={self.cooldown_until_step})"
        return True, None

    def p_hit_ucb(self) -> float:
        """Anytime-valid Hoeffding-Ville upper confidence bound on P(hit)."""
        n = self.hits + self.misses
        if n == 0:
            return 1.0
        p_hat = self.hits / n
        # Union bound over n >= 1 with sum 1/(n*(n+1)) = 1 -> delta_n = delta / (n*(n+1))
        radius = math.sqrt(math.log(2.0 * n * (n + 1) / self.delta) / (2.0 * n))
        return min(1.0, p_hat + radius)

    def critical_p_star(self) -> float:
        """Amplification-adjusted critical hit-rate threshold p*(A_hat)."""
        # Empirical amplification scales mildly with consecutive physical failures
        a_scale = 1.0 + 0.5 * min(self.consecutive_receipt_failures, 4)
        r = self.base_cost_ratio * a_scale
        return r / (1.0 + r)

    def _slot_matches(
        self,
        slot: EvidenceSlot,
        tool_kind: str,
        *,
        text: str | None = None,
        ref: str | None = None,
        position: Sequence[float] | None = None,
    ) -> bool | None:
        if slot.kind == "grounding":
            if tool_kind == "grasp_plan":
                return bool(ref) and ref == slot.ref
            if tool_kind == "vision_ground":
                if not text:
                    return False
                if text == slot.text:
                    return True
                if self.sem_match and semantic_equal(
                    text, slot.text, self.sem_threshold, self.guard_mode,
                ):
                    return True
                return False
            return None
        if slot.kind == "placement":
            if tool_kind != "move_pose" or position is None:
                return None
            return any(
                isinstance(val, (list, tuple))
                and len(val) == 3
                and float(np.linalg.norm(
                    np.asarray(position, dtype=float) - np.asarray(val, dtype=float)
                )) <= self.position_tol_m
                for val in (slot.aligned, slot.contact)
            )
        if slot.kind == "pregrasp":
            if tool_kind != "move_pose" or position is None:
                return None
            exp = slot.position
            return (
                isinstance(exp, (list, tuple))
                and len(exp) == 3
                and float(np.linalg.norm(
                    np.asarray(position, dtype=float) - np.asarray(exp, dtype=float)
                )) <= self.position_tol_m
            )
        return None

    def judge_multi_slot(
        self,
        tool_kind: str,
        *,
        text: str | None = None,
        ref: str | None = None,
        position: Sequence[float] | None = None,
    ) -> tuple[bool | None, EvidenceSlot | None, bool]:
        """Judge an incoming tool call against all unjudged slots at current step.

        Returns (hit, matched_slot, newly_halted):
          - hit is True if ANY eligible unjudged slot matches (marks that slot judged);
          - hit is False if eligible unjudged slots exist and NONE match (marks oldest
            eligible slot judged as a miss);
          - hit is None if no unjudged slot is applicable to tool_kind.
        """
        eligible = [
            s for s in self.slots
            if not s.judged and self._slot_matches(
                s, tool_kind, text=text, ref=ref, position=position,
            ) is not None
        ]
        if not eligible:
            return None, None, False
        for s in eligible:
            if self._slot_matches(s, tool_kind, text=text, ref=ref, position=position):
                s.judged = True
                self.hits += 1
                return True, s, False
        # No eligible slot matched: record one miss against the oldest eligible slot
        oldest = eligible[0]
        oldest.judged = True
        self.misses += 1
        newly_halted = False
        n = self.hits + self.misses
        if (
            self.enabled
            and not self.halted
            and n >= self.min_samples
            and self.p_hit_ucb() < self.critical_p_star()
        ):
            self.halted = True
            self.halt_reason = (
                f"anytime_ucb_below_pstar(n={n},hits={self.hits},"
                f"ucb={self.p_hit_ucb():.3f}<p*={self.critical_p_star():.3f})"
            )
            newly_halted = True
        return False, oldest, newly_halted

    def record_worker_latency(self, dur_s: float) -> None:
        if 0.05 <= dur_s <= 30.0:
            self.worker_latencies.append(float(dur_s))
            if len(self.worker_latencies) > 40:
                self.worker_latencies = self.worker_latencies[-40:]

    def record_target_latency(self, dur_s: float) -> None:
        if 0.2 <= dur_s <= 120.0:
            self.target_latencies.append(float(dur_s))
            if len(self.target_latencies) > 40:
                self.target_latencies = self.target_latencies[-40:]

    def compute_barrier_tau(self) -> float:
        """Online hazard-rate optimal barrier tau* (Theorem 1).

        Maximizes E[Delta L(tau)] = p * F_{T_d}(tau) * Delta_llm - E[min(T_d, tau)].
        For light-tailed T_d, equilibrium h(tau*) = 1 / (p * Delta_llm) corresponds
        to survival probability 1 - F(tau*) ~ E[T_d] / (p * Delta_llm), yielding
        quantile q* = 1 - E[T_d] / (p * Delta_llm). If expected benefit p * Delta_llm
        does not exceed E[T_d], returns 0.0 (zero wait).
        """
        if self.enabled and self.halted:
            return 0.0
        if len(self.worker_latencies) < 3 or len(self.target_latencies) < 2:
            return self.barrier_default_s
        mean_td = float(np.mean(self.worker_latencies))
        mean_llm = float(np.mean(self.target_latencies))
        n = self.hits + self.misses
        # Optimistic empirical adoption rate (prior p0 = 0.65 with strength 3)
        p_eff = (self.hits + 1.95) / (n + 3.0)
        if p_eff * mean_llm <= mean_td:
            return 0.0
        q_star = 1.0 - (mean_td / max(p_eff * mean_llm, 1e-6))
        q_star = max(0.50, min(0.95, q_star))
        tau = float(np.quantile(self.worker_latencies, q_star))
        return max(0.5, min(self.barrier_max_s, tau))
