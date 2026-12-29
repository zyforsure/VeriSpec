"""Isolated read-only runtime pinned to a snapshot of one observation.

The live runtime's control root is copied into a temp tree along with the
current observation directory; the ``current-observation.json`` pointer is
rewritten to the copy. All tool artifacts (segmentation indices, overlays,
event log) then land inside the temp tree, so background reads cannot
mutate the live run's evidence.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from ora.agent.native.gateway import NativeToolGateway
from ora.agent.tools.runtime.core import ManipulationToolRuntime


class SnapshotRuntime:
    """One frozen observation, executed through a fresh runtime + gateway."""

    def __init__(self, source_runtime: Any) -> None:
        self._lock = threading.Lock()
        self._executed: dict[tuple[str, str], dict[str, Any]] = {}
        self.tmp = Path(tempfile.mkdtemp(prefix="specrua-snapshot-"))
        try:
            parent = source_runtime.control_root.parent
            pointer_path = source_runtime.control_root / "current-observation.json"
            pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
            source_root = Path(pointer["source_root"]).resolve()
            if not source_root.is_relative_to(parent):
                raise RuntimeError("observation root escapes the control parent")
            relative = source_root.relative_to(parent)
            copied_root = self.tmp / relative
            copied_root.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source_root, copied_root, symlinks=False)
            control = self.tmp / "control"
            shutil.copytree(source_runtime.control_root, control, symlinks=False)
            pointer["source_root"] = str(copied_root)
            pointer["observation_manifest"] = str(copied_root / "observation.json")
            (control / "current-observation.json").write_text(
                json.dumps(pointer, indent=2, sort_keys=True) + "\n", encoding="utf-8",
            )
        except Exception:
            shutil.rmtree(self.tmp, ignore_errors=True)
            raise

        # The live runtime is a RecoverableArtifactToolRuntime wrapper under
        # lossless context retention; it accepts only base/run_root/event_path,
        # so unwrap to the ManipulationToolRuntime that actually carries the
        # constructor fields the snapshot needs.
        base = getattr(source_runtime, "base", source_runtime)
        runtime_type = type(base)
        kwargs: dict[str, Any] = dict(
            control_root=control,
            manual_path=base.manual_path,
            event_path=self.tmp / "events.jsonl",
            workspace_bounds_m=dict(base.workspace_bounds_m),
            # The full surface is registered (mutation tools are required by
            # the runtime's admission), but speculation code only ever calls
            # vision_ground / grasp_plan on this instance.
            allowed_tools=None,
            state_root=base.state_root,
            tool_surface_profile=base.tool_surface_profile,
            tool_surface_overrides=base.tool_surface_overrides,
            controlled_end_effector=base.controlled_end_effector,
            motion_probe_callback=base.motion_probe_callback,
            align_plan_callback=base.align_plan_callback,
        )
        if runtime_type is ManipulationToolRuntime:
            kwargs["prerequisite_binding"] = base.prerequisite_binding
        self.runtime = runtime_type(**kwargs)
        self.gateway = NativeToolGateway(runtime=self.runtime)
        self.control = control
        self.observation_root = copied_root

    def execute(self, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        with self._lock:
            # Paper C.1: identical queries on the same observation are
            # executed only once; later callers reuse the recorded result.
            key = (name, json.dumps(arguments, sort_keys=True, ensure_ascii=False))
            cached = self._executed.get(key)
            if cached is not None:
                return dict(cached)
            result = dict(self.gateway.execute(name, dict(arguments)))
            self._executed[key] = result
            return result

    def rgb_bytes(self, camera: str) -> bytes:
        return (self.observation_root / camera / "rgb.png").read_bytes()

    def current_pose_xyz(self) -> list[float]:
        _control, _root, _observation, pose, _gripper = self.runtime._current_grip_state()
        return [float(item) for item in pose[:3]]

    def observation_id(self) -> str:
        return str(json.loads(
            (self.control / "current-observation.json").read_text(encoding="utf-8"),
        ).get("observation_id", ""))

    def close(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)


def _xyzw_matrix(pose_xyz_xyzw: Sequence[float]) -> np.ndarray:
    """4x4 world pose from a [x, y, z, qx, qy, qz, qw] vector."""
    x, y, z, qx, qy, qz, qw = (float(item) for item in pose_xyz_xyzw)
    matrix = np.eye(4, dtype=np.float64)
    matrix[0, 0] = 1.0 - 2.0 * (qy * qy + qz * qz)
    matrix[0, 1] = 2.0 * (qx * qy - qz * qw)
    matrix[0, 2] = 2.0 * (qx * qz + qy * qw)
    matrix[1, 0] = 2.0 * (qx * qy + qz * qw)
    matrix[1, 1] = 1.0 - 2.0 * (qx * qx + qz * qz)
    matrix[1, 2] = 2.0 * (qy * qz - qx * qw)
    matrix[2, 0] = 2.0 * (qx * qz - qy * qw)
    matrix[2, 1] = 2.0 * (qy * qz + qx * qw)
    matrix[2, 2] = 1.0 - 2.0 * (qx * qx + qy * qy)
    matrix[:3, 3] = (x, y, z)
    return matrix


def _current_pose_matrix(snapshot: SnapshotRuntime) -> np.ndarray:
    proprio = json.loads(
        (snapshot.observation_root / "proprioception.json").read_text(encoding="utf-8"),
    )
    return _xyzw_matrix(proprio["end_effectors"]["right"]["pose_xyz_xyzw"])


def _camera_intrinsics(
    snapshot: SnapshotRuntime, camera: str,
) -> tuple[np.ndarray, np.ndarray]:
    calibration = json.loads(
        (snapshot.observation_root / camera / "calibration.json").read_text(encoding="utf-8"),
    )
    return (
        np.asarray(calibration["intrinsic_cv"], dtype=np.float64),
        np.asarray(calibration["cam2world_cv"], dtype=np.float64),
    )


def _visible_points(
    candidate: Mapping[str, Any], depth: np.ndarray, intrinsic: np.ndarray,
    cam2world: np.ndarray, pad_m: float = 0.01,
) -> np.ndarray:
    """World-frame points of the candidate's visible surface.

    ORA grounding exposes no pixel mask, so the visible surface is
    approximated by the bbox pixels whose depth lies within the mask depth
    range (mask_summary.depth_m) padded by pad_m (documented deviation).
    """
    bbox = candidate.get("bbox_xyxy")
    if not bbox:
        raise ValueError("candidate lacks bbox_xyxy")
    x0 = max(int(bbox[0]), 0)
    y0 = max(int(bbox[1]), 0)
    x1 = min(int(bbox[2]), depth.shape[1] - 1)
    y1 = min(int(bbox[3]), depth.shape[0] - 1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("candidate bbox outside the depth image")
    depth_range = (candidate.get("mask_summary") or {}).get("depth_m") or {}
    if "min" not in depth_range or "max" not in depth_range:
        raise ValueError("candidate lacks mask depth range")
    d_min = float(depth_range["min"]) - pad_m
    d_max = float(depth_range["max"]) + pad_m
    region = depth[y0:y1 + 1, x0:x1 + 1]
    valid = np.isfinite(region) & (region > 0.0) & (region >= d_min) & (region <= d_max)
    ys, xs = np.nonzero(valid)
    if xs.size < 20:
        raise ValueError(f"too few visible points ({xs.size})")
    z = region[ys, xs].astype(np.float64)
    uv = np.stack([xs + x0 + 0.5, ys + y0 + 0.5, np.ones(xs.size)], axis=1)
    points_cam = (np.linalg.inv(intrinsic) @ (uv * z[:, None]).T).T
    return (cam2world[:3, :3] @ points_cam.T).T + cam2world[:3, 3]


def _agree_fraction(
    points_world: np.ndarray, depth: np.ndarray, intrinsic: np.ndarray,
    cam2world: np.ndarray, tolerance_m: float,
) -> float:
    """Fraction of world points whose projection agrees with the depth image."""
    cam_from_world = np.linalg.inv(cam2world)
    points_cam = (cam_from_world[:3, :3] @ points_world.T).T + cam_from_world[:3, 3]
    z = points_cam[:, 2]
    projected = (intrinsic @ points_cam.T).T
    u = projected[:, 0] / projected[:, 2]
    v = projected[:, 1] / projected[:, 2]
    ui = np.round(u).astype(int)
    vi = np.round(v).astype(int)
    inside = (ui >= 0) & (ui < depth.shape[1]) & (vi >= 0) & (vi < depth.shape[0]) & (z > 0.0)
    if not inside.any():
        return 0.0
    observed = depth[vi[inside], ui[inside]]
    comparable = np.isfinite(observed) & (observed > 0.0)
    if not comparable.any():
        return 0.0
    agree = comparable & (np.abs(z[inside] - observed) <= tolerance_m)
    return float(agree.sum() / comparable.sum())


def end_effector_uv(snapshot: SnapshotRuntime, camera: str) -> tuple[float, float]:
    """End-effector position projected into the camera image (pixels)."""
    intrinsic, cam2world = _camera_intrinsics(snapshot, camera)
    tcp = np.asarray(snapshot.current_pose_xyz(), dtype=np.float64)
    point_cam = np.linalg.inv(cam2world) @ np.asarray([*tcp, 1.0], dtype=np.float64)
    projected = intrinsic @ point_cam[:3]
    return float(projected[0] / projected[2]), float(projected[1] / projected[2])


def compute_placement_geometry(
    snapshot: SnapshotRuntime, camera: str, reads: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """dxy/gz displacement computed from the visible bounds (paper Eq. 1).

    p_obj/p_dst use the footprint centers on the support when available
    (falling back to the AABB centers); g_z = z_min^obj - z_max^dst from the
    visible AABB bounds of the grounding frame.
    """
    del camera
    measured: list[tuple[np.ndarray, float, float]] = []
    for read in reads:
        candidates = read["result"].get("candidates") or []
        if not candidates:
            raise ValueError("grounding read has no candidate for placement geometry")
        localization = candidates[0].get("localization") or {}
        center = (
            localization.get("footprint_center_xyz_m")
            or localization.get("center_xyz_m")
        )
        if not center:
            raise ValueError("grounding candidate lacks a world center")
        if "aabb_min_xyz_m" not in localization or "aabb_max_xyz_m" not in localization:
            raise ValueError("grounding candidate lacks visible z bounds")
        measured.append((
            np.asarray(center, dtype=np.float64),
            float(localization["aabb_min_xyz_m"][2]),
            float(localization["aabb_max_xyz_m"][2]),
        ))
    (p_obj, z_min_obj, _), (p_dst, _, z_max_dst) = measured
    delta_xy = (p_dst - p_obj)[:2]
    gap_z = z_min_obj - z_max_dst
    tcp = np.asarray(snapshot.current_pose_xyz(), dtype=np.float64)
    aligned_tcp = tcp + np.asarray([delta_xy[0], delta_xy[1], 0.0])
    apparent_contact_tcp = tcp + np.asarray([delta_xy[0], delta_xy[1], -gap_z])
    return {
        # Paper Eq. 1: d_xy = (p_dst - p_obj) * [1, 1, 0]; the published
        # outputs carry a three-component delta_xy.
        "delta_xy": [round(float(delta_xy[0]), 4), round(float(delta_xy[1]), 4), 0.0],
        "apparent_gap_z": round(float(gap_z), 4),
        "aligned_tcp": [round(float(item), 4) for item in aligned_tcp],
        "apparent_contact_tcp": [round(float(item), 4) for item in apparent_contact_tcp],
    }


def camera_pose_unchanged(
    snapshot_ot: SnapshotRuntime, snapshot_ot1: SnapshotRuntime, camera: str,
) -> bool:
    """True when the camera pose is identical across the two snapshots.

    Paper C.1 identifies the static camera by its calibration metadata; this
    environment's calibration.json carries no static flag, so the camera is
    identified as static by an unchanged pose across the pinned o_t frame and
    the after frame.
    """
    _, cam2world_ot = _camera_intrinsics(snapshot_ot, camera)
    _, cam2world_ot1 = _camera_intrinsics(snapshot_ot1, camera)
    rotation_error = np.linalg.norm(
        cam2world_ot[:3, :3] @ cam2world_ot1[:3, :3].T - np.eye(3)
    )
    translation_error = np.linalg.norm(cam2world_ot[:3, 3] - cam2world_ot1[:3, 3])
    return rotation_error <= 1e-3 and translation_error <= 2e-3


def local_placement_check(
    snapshot_ot: SnapshotRuntime, snapshot_ot1: SnapshotRuntime, camera: str,
    reads: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Paper C.1 local check against the pinned o_t frame.

    Requires the camera pose to be unchanged; then verifies that >=52% of the
    held object's visible points, transformed with the end-effector poses,
    agree with the o_t depth image within 1.8 cm, and >=78% of the
    destination points within 1.2 cm. Returns the check report when accepted,
    None when rejected (the caller falls back to the drafter review).
    """
    intrinsic_ot, cam2world_ot = _camera_intrinsics(snapshot_ot, camera)
    intrinsic_ot1, cam2world_ot1 = _camera_intrinsics(snapshot_ot1, camera)
    rotation_error = np.linalg.norm(
        cam2world_ot[:3, :3] @ cam2world_ot1[:3, :3].T - np.eye(3)
    )
    translation_error = np.linalg.norm(cam2world_ot[:3, 3] - cam2world_ot1[:3, 3])
    if rotation_error > 1e-3 or translation_error > 2e-3:
        return None
    depth_ot = np.load(snapshot_ot.observation_root / camera / "depth-m.npy")
    depth_ot1 = np.load(snapshot_ot1.observation_root / camera / "depth-m.npy")
    pose_ot = _current_pose_matrix(snapshot_ot)
    pose_ot1 = _current_pose_matrix(snapshot_ot1)
    transform = pose_ot @ np.linalg.inv(pose_ot1)
    held = reads[0]["result"]["candidates"][0]
    destination = reads[1]["result"]["candidates"][0]
    held_points_ot1 = _visible_points(held, depth_ot1, intrinsic_ot1, cam2world_ot1)
    destination_points_ot1 = _visible_points(
        destination, depth_ot1, intrinsic_ot1, cam2world_ot1,
    )
    held_hom = np.vstack([held_points_ot1.T, np.ones(len(held_points_ot1))])
    held_points_ot = (transform @ held_hom).T[:, :3]
    report = {
        "camera_pose_unchanged": True,
        "n_held_points": int(len(held_points_ot1)),
        "n_destination_points": int(len(destination_points_ot1)),
        "held_agree_fraction": round(_agree_fraction(
            held_points_ot, depth_ot, intrinsic_ot, cam2world_ot, 0.018,
        ), 4),
        "destination_agree_fraction": round(_agree_fraction(
            destination_points_ot1, depth_ot, intrinsic_ot, cam2world_ot, 0.012,
        ), 4),
    }
    if (
        report["held_agree_fraction"] >= 0.52
        and report["destination_agree_fraction"] >= 0.78
    ):
        return report
    return None


def placement_evidence(
    snapshot: SnapshotRuntime, camera: str, reads: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Visible points of the held object in the end-effector frame and of the
    destination in the world frame (paper C.1 re-delivery suppression)."""
    intrinsic, cam2world = _camera_intrinsics(snapshot, camera)
    depth = np.load(snapshot.observation_root / camera / "depth-m.npy")
    held = reads[0]["result"]["candidates"][0]
    destination = reads[1]["result"]["candidates"][0]
    held_world = _visible_points(held, depth, intrinsic, cam2world)
    dst_world = _visible_points(destination, depth, intrinsic, cam2world)
    pose = _current_pose_matrix(snapshot)
    held_hom = np.vstack([held_world.T, np.ones(len(held_world))])
    held_eef = (np.linalg.inv(pose) @ held_hom).T[:, :3]
    return {
        "held_pts_eef": held_eef,
        "dst_pts_world": dst_world,
    }


def placement_evidence_agrees(
    snapshot: SnapshotRuntime, camera: str, evidence: Mapping[str, Any],
) -> bool:
    """True while the stored placement evidence still agrees with the new
    RGB-D image (paper C.1: suppress re-delivery within the same grasp)."""
    intrinsic, cam2world = _camera_intrinsics(snapshot, camera)
    depth = np.load(snapshot.observation_root / camera / "depth-m.npy")
    held_eef = np.asarray(evidence["held_pts_eef"], dtype=np.float64)
    pose_now = _current_pose_matrix(snapshot)
    held_hom = np.vstack([held_eef.T, np.ones(len(held_eef))])
    held_world = (pose_now @ held_hom).T[:, :3]
    held_ok = (
        _agree_fraction(held_world, depth, intrinsic, cam2world, 0.018) >= 0.52
    )
    dst_ok = (
        _agree_fraction(
            np.asarray(evidence["dst_pts_world"], dtype=np.float64),
            depth, intrinsic, cam2world, 0.012,
        )
        >= 0.78
    )
    return held_ok and dst_ok
