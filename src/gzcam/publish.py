"""Place native Gazebo 3D markers and publish ROS 2 points, 2D goals, and initial poses."""

from __future__ import annotations

import json
import math
import os
import subprocess
from typing import Any

from gzcam.session import build_gz_cmd

COLOR_MAP: dict[str, tuple[float, float, float]] = {
    "red": (0.95, 0.20, 0.20),
    "green": (0.18, 0.85, 0.30),
    "blue": (0.20, 0.50, 0.98),
    "yellow": (0.98, 0.85, 0.15),
    "cyan": (0.15, 0.88, 0.92),
    "magenta": (0.92, 0.25, 0.85),
    "orange": (0.98, 0.55, 0.12),
    "white": (0.96, 0.96, 0.96),
}


def parse_color(value: str) -> tuple[float, float, float]:
    """Parse a named color or 'r,g,b' float triplet into (r, g, b) in [0, 1]."""
    key = value.strip().lower()
    if key in COLOR_MAP:
        return COLOR_MAP[key]
    parts = [p.strip() for p in key.split(",")]
    if len(parts) == 3:
        rgb = tuple(max(0.0, min(1.0, float(p))) for p in parts)
        return (rgb[0], rgb[1], rgb[2])
    raise ValueError(
        f"gzcam: invalid color '{value}'. Use one of {', '.join(COLOR_MAP)} or 'r,g,b'."
    )


def yaw_deg_to_quat(yaw_deg: float) -> tuple[float, float]:
    """Convert planar yaw in degrees to quaternion (z, w)."""
    half = math.radians(yaw_deg) * 0.5
    return (math.sin(half), math.cos(half))


def build_gz_marker_req(
    x: float,
    y: float,
    z: float,
    *,
    marker_id: int = 0,
    ns: str = "gzcam",
    scale: float = 0.25,
    color: str = "red",
    label: str | None = None,
    clear: bool = False,
) -> str:
    """Build a gz.msgs.Marker protobuf text request for Gazebo's `/marker` service."""
    if clear:
        return f'ns: "{ns}", id: {int(marker_id)}, action: DELETE_ALL'

    r, g, b = parse_color(color)
    if label:
        safe_label = str(label).replace('"', '\\"')
        return (
            f'ns: "{ns}", id: {int(marker_id)}, action: ADD_MODIFY, type: TEXT, '
            f'text: "{safe_label}", '
            f"pose: {{position: {{x: {x:.4f}, y: {y:.4f}, z: {z:.4f}}}}}, "
            f"scale: {{x: {scale:.3f}, y: {scale:.3f}, z: {scale:.3f}}}, "
            f"material: {{ambient: {{r: {r:.3f}, g: {g:.3f}, b: {b:.3f}, a: 1.0}}, "
            f"diffuse: {{r: {r:.3f}, g: {g:.3f}, b: {b:.3f}, a: 1.0}}}}"
        )
    return (
        f'ns: "{ns}", id: {int(marker_id)}, action: ADD_MODIFY, type: SPHERE, '
        f"pose: {{position: {{x: {x:.4f}, y: {y:.4f}, z: {z:.4f}}}}}, "
        f"scale: {{x: {scale:.3f}, y: {scale:.3f}, z: {scale:.3f}}}, "
        f"material: {{ambient: {{r: {r:.3f}, g: {g:.3f}, b: {b:.3f}, a: 0.95}}, "
        f"diffuse: {{r: {r:.3f}, g: {g:.3f}, b: {b:.3f}, a: 0.95}}}}"
    )


def send_gz_marker(
    state: dict[str, Any],
    req: str,
    *,
    launcher_override: list[str] | None = None,
) -> bool:
    """Send a gz.msgs.Marker request to Gazebo's `/marker` service."""
    launcher = launcher_override if launcher_override is not None else state.get("launcher") or []
    cmd = build_gz_cmd(
        launcher,
        "service",
        "-s",
        "/marker",
        "--reqtype",
        "gz.msgs.Marker",
        "--reptype",
        "gz.msgs.Empty",
        "--timeout",
        "3000",
        "--req",
        req,
    )
    env = os.environ.copy()
    if state.get("partition"):
        env["GZ_PARTITION"] = str(state["partition"])
    proc = subprocess.run(
        cmd,
        env=env,
        cwd=state.get("cwd") or None,
        capture_output=True,
        text=True,
        check=False,
        timeout=8.0,
    )
    return proc.returncode == 0


def build_point_msg(x: float, y: float, z: float, frame: str) -> dict[str, Any]:
    return {
        "header": {"frame_id": frame},
        "point": {"x": float(x), "y": float(y), "z": float(z)},
    }


def build_goal_msg(x: float, y: float, z: float, yaw_deg: float, frame: str) -> dict[str, Any]:
    qz, qw = yaw_deg_to_quat(yaw_deg)
    return {
        "header": {"frame_id": frame},
        "pose": {
            "position": {"x": float(x), "y": float(y), "z": float(z)},
            "orientation": {"x": 0.0, "y": 0.0, "z": round(qz, 6), "w": round(qw, 6)},
        },
    }


def build_initial_pose_msg(x: float, y: float, yaw_deg: float, frame: str) -> dict[str, Any]:
    qz, qw = yaw_deg_to_quat(yaw_deg)
    cov = [0.0] * 36
    cov[0] = 0.25
    cov[7] = 0.25
    cov[35] = 0.0685
    return {
        "header": {"frame_id": frame},
        "pose": {
            "pose": {
                "position": {"x": float(x), "y": float(y), "z": 0.0},
                "orientation": {"x": 0.0, "y": 0.0, "z": round(qz, 6), "w": round(qw, 6)},
            },
            "covariance": cov,
        },
    }


def ros2_topic_pub(
    topic: str,
    msg_type: str,
    payload: dict[str, Any],
    *,
    launcher: list[str] | None = None,
    cwd: str | None = None,
    timeout: float = 10.0,
) -> list[str]:
    """Publish a ROS 2 message via `ros2 topic pub --once` (JSON is valid YAML 1.2)."""
    msg_str = json.dumps(payload, separators=(", ", ": "))
    cmd = [*(launcher or []), "ros2", "topic", "pub", "--once", topic, msg_type, msg_str]
    proc = subprocess.run(
        cmd,
        cwd=cwd or None,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"gzcam: `ros2 topic pub` failed ({proc.returncode}): {err}")
    return cmd


def publish_marker(
    state: dict[str, Any],
    x: float,
    y: float,
    z: float = 0.0,
    *,
    marker_id: int = 0,
    scale: float = 0.25,
    color: str = "red",
    label: str | None = None,
    clear: bool = False,
    launcher_override: list[str] | None = None,
) -> dict[str, Any]:
    """Place a native 3D marker (sphere + optional label) or clear all gzcam markers in Gazebo."""
    if clear:
        req = build_gz_marker_req(0.0, 0.0, 0.0, marker_id=marker_id, clear=True)
        ok = send_gz_marker(state, req, launcher_override=launcher_override)
        return {"service": "/marker", "action": "DELETE_ALL", "ok": ok}

    sphere_req = build_gz_marker_req(
        x, y, z, marker_id=marker_id, scale=scale, color=color
    )
    ok = send_gz_marker(state, sphere_req, launcher_override=launcher_override)
    if label:
        txt_req = build_gz_marker_req(
            x,
            y,
            z + scale * 1.1,
            marker_id=marker_id + 1000,
            scale=scale,
            color=color,
            label=label,
        )
        send_gz_marker(state, txt_req, launcher_override=launcher_override)
    return {
        "service": "/marker",
        "id": marker_id,
        "point": [x, y, z],
        "color": color,
        "label": label,
        "ok": ok,
    }


def publish_point(
    state: dict[str, Any],
    x: float,
    y: float,
    z: float = 0.0,
    *,
    frame: str = "map",
    topic: str = "/clicked_point",
    show_marker: bool = False,
    marker_id: int = 0,
    color: str = "red",
    scale: float = 0.25,
    label: str | None = None,
    launcher_override: list[str] | None = None,
) -> dict[str, Any]:
    """Publish a ROS 2 PointStamped on `topic` and optionally drop a visible Gazebo 3D marker."""
    launcher = launcher_override if launcher_override is not None else state.get("launcher") or []
    ros2_topic_pub(
        topic,
        "geometry_msgs/msg/PointStamped",
        build_point_msg(x, y, z, frame),
        launcher=launcher or None,
        cwd=state.get("cwd"),
    )
    res: dict[str, Any] = {
        "topic": topic,
        "type": "geometry_msgs/msg/PointStamped",
        "frame": frame,
        "point": [x, y, z],
    }
    if show_marker or label:
        mk = publish_marker(
            state,
            x,
            y,
            z,
            marker_id=marker_id,
            scale=scale,
            color=color,
            label=label,
            launcher_override=launcher_override,
        )
        res["gazebo_marker"] = mk
    return res


def publish_goal(
    state: dict[str, Any],
    x: float,
    y: float,
    *,
    z: float = 0.0,
    yaw_deg: float = 0.0,
    frame: str = "map",
    topic: str = "/goal_pose",
    show_marker: bool = False,
    color: str = "green",
    launcher_override: list[str] | None = None,
) -> dict[str, Any]:
    """Publish a 2D Goal Pose (PoseStamped) on `topic` and optionally mark it in Gazebo."""
    launcher = launcher_override if launcher_override is not None else state.get("launcher") or []
    ros2_topic_pub(
        topic,
        "geometry_msgs/msg/PoseStamped",
        build_goal_msg(x, y, z, yaw_deg, frame),
        launcher=launcher or None,
        cwd=state.get("cwd"),
    )
    res: dict[str, Any] = {
        "topic": topic,
        "type": "geometry_msgs/msg/PoseStamped",
        "frame": frame,
        "pose": [x, y, z, yaw_deg],
    }
    if show_marker:
        res["gazebo_marker"] = publish_marker(
            state, x, y, z + 0.15, marker_id=900, color=color, label="GOAL", launcher_override=launcher_override
        )
    return res


def publish_initial_pose(
    state: dict[str, Any],
    x: float,
    y: float,
    *,
    yaw_deg: float = 0.0,
    frame: str = "map",
    topic: str = "/initialpose",
    show_marker: bool = False,
    color: str = "cyan",
    launcher_override: list[str] | None = None,
) -> dict[str, Any]:
    """Publish a 2D Pose Estimate (PoseWithCovarianceStamped) on `topic`."""
    launcher = launcher_override if launcher_override is not None else state.get("launcher") or []
    ros2_topic_pub(
        topic,
        "geometry_msgs/msg/PoseWithCovarianceStamped",
        build_initial_pose_msg(x, y, yaw_deg, frame),
        launcher=launcher or None,
        cwd=state.get("cwd"),
    )
    res: dict[str, Any] = {
        "topic": topic,
        "type": "geometry_msgs/msg/PoseWithCovarianceStamped",
        "frame": frame,
        "pose": [x, y, yaw_deg],
    }
    if show_marker:
        res["gazebo_marker"] = publish_marker(
            state, x, y, 0.15, marker_id=901, color=color, label="INIT", launcher_override=launcher_override
        )
    return res
