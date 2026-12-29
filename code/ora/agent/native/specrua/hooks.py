"""Env-guarded hook entry points for the native tool loop.

Every call is a no-op unless ``SPECRUA_ENABLE=1``, and every failure is
traced without propagating: speculation can never break the target loop.
"""

from __future__ import annotations

import os
from typing import Any, Mapping


def _manager(session: Any) -> Any:
    if os.environ.get("SPECRUA_ENABLE") != "1":
        return None
    manager = getattr(session, "_specrua_manager", None)
    if manager is None:
        from .manager import SpeculationManager

        session._specrua_manager = SpeculationManager(session)
    return session._specrua_manager


def on_observation(session: Any, turn: Any) -> None:
    manager = _manager(session)
    if manager is not None:
        manager.on_observation(turn)


def append_ready(session: Any, projected: dict[str, Any], turn: Any) -> None:
    manager = _manager(session)
    if manager is not None:
        manager.append_ready(projected, turn)


def on_tool_result(
    session: Any, name: str | None, args: Mapping[str, Any],
    result: Mapping[str, Any], step: int,
) -> None:
    manager = _manager(session)
    if manager is not None:
        manager.on_tool_result(name, args, result, step)


def cached_read_result(
    session: Any, name: str, args: Mapping[str, Any], step: int,
) -> dict[str, Any] | None:
    manager = _manager(session)
    if manager is None:
        return None
    return manager.cached_read_result(name, args, step)


def on_action_submit(session: Any, action: Mapping[str, Any], turn: Any) -> None:
    manager = _manager(session)
    if manager is not None:
        manager.on_action_submit(action, turn)
