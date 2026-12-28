"""Live simulation watcher: anomaly detection, auto-capture, and runtime recovery."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from gzcam.config import GzcamConfig, get_shot_dir, sanitize_name
from gzcam.geometry import Pose6
from gzcam.session import (
    capture,
    control_world,
    get_live_entity_pose6,
    move_camera,
    set_entity_pose,
)


@dataclass
class WatchConfig:
    interval: float = 1.0
    duration: float = 30.0
    max_tilt_deg: float = 60.0
    min_z: float = -0.5
    max_jump: float = 5.0
    stall_seconds: float = 0.0
    stall_eps: float = 0.05
    auto_pause: bool = False
    auto_reset: bool = False
    stop_on_issue: bool = False
    capture_shots: bool = True
    dist: float = 2.8
    yaw: float = 35.0
    elev: float = 22.0
    zoff: float = 0.55


@dataclass
class WatchEvent:
    elapsed_s: float
    kind: str
    message: str
    pose: list[float | None]
    screenshot: str | None = None
    action_taken: str | None = None


@dataclass
class WatchReport:
    entity: str
    duration_s: float
    samples: int
    events: list[WatchEvent] = field(default_factory=list)
    report_path: str | None = None

    @property
    def clean(self) -> bool:
        return len(self.events) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity": self.entity,
            "duration_s": round(self.duration_s, 2),
            "samples": self.samples,
            "clean": self.clean,
            "event_count": len(self.events),
            "report_path": self.report_path,
            "events": [asdict(e) for e in self.events],
        }


def detect_anomalies(
    pose: Pose6,
    prev_pose: Pose6 | None,
    *,
    max_tilt_deg: float = 60.0,
    min_z: float = -0.5,
    max_jump: float = 5.0,
    dt: float | None = None,
) -> list[tuple[str, str]]:
    """Inspect a 6-DOF pose sample and return a list of (kind, message) anomalies."""
    anomalies: list[tuple[str, str]] = []
    if any(not math.isfinite(v) for v in pose):
        anomalies.append(("EXPLOSION", f"Non-finite pose detected: {pose}"))
        return anomalies

    x, y, z, roll, pitch, _ = pose

    if prev_pose is not None and all(math.isfinite(v) for v in prev_pose[:3]):
        jump_limit = max_jump * dt if (dt is not None and dt > 1.0) else max_jump
        jump = math.sqrt(
            (x - prev_pose[0]) ** 2 + (y - prev_pose[1]) ** 2 + (z - prev_pose[2]) ** 2
        )
        if jump > jump_limit:
            anomalies.append(
                (
                    "EXPLOSION",
                    f"Sudden position jump of {jump:.2f}m (limit {jump_limit:.2f}m) to ({x:.2f},{y:.2f},{z:.2f})",
                )
            )

    if z < min_z:
        anomalies.append(
            ("FELL_THROUGH", f"Entity dropped below min_z={min_z:.2f}m (z={z:.3f}m)")
        )

    roll_deg = abs(math.degrees(roll))
    pitch_deg = abs(math.degrees(pitch))
    if roll_deg > max_tilt_deg or pitch_deg > max_tilt_deg:
        anomalies.append(
            (
                "FLIPPED",
                f"Excessive tilt: roll={roll_deg:.1f} deg, pitch={pitch_deg:.1f} deg (limit {max_tilt_deg:.1f} deg)",
            )
        )

    return anomalies


def _capture_incident_shot(
    state: dict[str, Any],
    pose: Pose6,
    out_path: Path,
    cfg: GzcamConfig,
    watch_cfg: WatchConfig,
    *,
    backend_override: str | None = None,
    launcher_override: list[str] | None = None,
    crop_sidebar: bool = True,
) -> str | None:
    if not all(math.isfinite(v) for v in pose[:3]):
        return None
    ex, ey, ez = pose[0], pose[1], pose[2]
    tz = ez + watch_cfg.zoff
    yr = math.radians(watch_cfg.yaw)
    er = math.radians(watch_cfg.elev)
    d_xy = watch_cfg.dist * math.cos(er)
    cam = (
        ex + d_xy * math.cos(yr),
        ey + d_xy * math.sin(yr),
        tz + watch_cfg.dist * math.sin(er),
    )
    try:
        move_camera(
            state,
            cam,
            (ex, ey, tz),
            settle_time=cfg.settle_time,
            launcher_override=launcher_override,
        )
        return capture(
            state,
            str(out_path),
            backend_override=backend_override,
            launcher_override=launcher_override,
            crop_sidebar=crop_sidebar,
        )
    except Exception:  # noqa: BLE001
        return None


def watch_entity(
    state: dict[str, Any],
    entity_name: str,
    cfg: GzcamConfig,
    watch_cfg: WatchConfig,
    *,
    out_dir: str | Path | None = None,
    backend_override: str | None = None,
    launcher_override: list[str] | None = None,
    crop_sidebar: bool = True,
) -> WatchReport:
    """Poll `entity_name` live in Gazebo, log anomalies, capture incident shots, and optionally recover."""
    safe_entity = sanitize_name(entity_name, "entity")
    dest_dir = Path(out_dir) if out_dir else (get_shot_dir() / f"watch_{safe_entity}_{int(time.time())}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    report_file = dest_dir / "watch_report.json"

    events: list[WatchEvent] = []
    prev_pose: Pose6 | None = None
    prev_time: float | None = None
    last_safe_pose: Pose6 | None = None
    paused_pose: Pose6 | None = None
    stall_anchor: tuple[float, float, float] | None = None
    stall_since: float | None = None
    stall_reported = False

    start = time.monotonic()
    samples = 0

    try:
        while True:
            now = time.monotonic()
            elapsed = now - start
            if watch_cfg.duration > 0 and elapsed > watch_cfg.duration:
                break

            pose = get_live_entity_pose6(state, entity_name, launcher_override=launcher_override)
            samples += 1

            if pose is None:
                prev_pose = None
                prev_time = None
                events.append(
                    WatchEvent(
                        elapsed_s=round(elapsed, 2),
                        kind="MISSING_POSE",
                        message=f"Could not read live pose for '{entity_name}'",
                        pose=[],
                    )
                )
                if watch_cfg.stop_on_issue:
                    break
                time.sleep(watch_cfg.interval)
                continue

            if paused_pose is not None:
                if all(math.isfinite(a) and math.isfinite(b) and abs(a - b) < 1e-4 for a, b in zip(pose, paused_pose)):
                    time.sleep(watch_cfg.interval)
                    continue
                if all(not math.isfinite(a) and not math.isfinite(b) for a, b in zip(pose, paused_pose)):
                    time.sleep(watch_cfg.interval)
                    continue
                paused_pose = None

            dt = (now - prev_time) if prev_time is not None else None
            anomalies = detect_anomalies(
                pose,
                prev_pose,
                max_tilt_deg=watch_cfg.max_tilt_deg,
                min_z=watch_cfg.min_z,
                max_jump=watch_cfg.max_jump,
                dt=dt,
            )

            # Optional stall detection
            if watch_cfg.stall_seconds > 0 and all(math.isfinite(v) for v in pose[:3]):
                if stall_anchor is None:
                    stall_anchor = pose[:3]
                    stall_since = now
                else:
                    moved = math.sqrt(
                        (pose[0] - stall_anchor[0]) ** 2
                        + (pose[1] - stall_anchor[1]) ** 2
                        + (pose[2] - stall_anchor[2]) ** 2
                    )
                    if moved >= watch_cfg.stall_eps:
                        stall_anchor = pose[:3]
                        stall_since = now
                        stall_reported = False
                    elif stall_since is not None and (now - stall_since) >= watch_cfg.stall_seconds and not stall_reported:
                        anomalies.append(
                            (
                                "STALLED",
                                f"Entity moved < {watch_cfg.stall_eps:.2f}m over {now - stall_since:.1f}s",
                            )
                        )
                        stall_reported = True

            if not anomalies:
                last_safe_pose = pose
                prev_pose = pose
                prev_time = now
            else:
                actions: list[str] = []
                paused_now = False
                if watch_cfg.auto_pause and control_world(
                    state, pause=True, launcher_override=launcher_override
                ):
                    actions.append("paused")
                    paused_now = True

                shot_path: str | None = None
                if watch_cfg.capture_shots:
                    primary_kind = anomalies[0][0].lower()
                    shot_file = dest_dir / f"incident_{len(events) + 1:02d}_{primary_kind}.png"
                    shot_path = _capture_incident_shot(
                        state,
                        pose,
                        shot_file,
                        cfg,
                        watch_cfg,
                        backend_override=backend_override,
                        launcher_override=launcher_override,
                        crop_sidebar=crop_sidebar,
                    )

                reset_done = False
                if watch_cfg.auto_reset and last_safe_pose is not None:
                    safe_upright: Pose6 = (
                        last_safe_pose[0],
                        last_safe_pose[1],
                        last_safe_pose[2] + 0.15,
                        0.0,
                        0.0,
                        last_safe_pose[5],
                    )
                    if set_entity_pose(
                        state, entity_name, safe_upright, launcher_override=launcher_override
                    ):
                        actions.append("reset_upright")
                        reset_done = True
                        prev_pose = safe_upright
                        prev_time = time.monotonic()
                        stall_anchor = None
                        stall_since = None
                        stall_reported = False
                        if watch_cfg.auto_pause and control_world(
                            state, pause=False, launcher_override=launcher_override
                        ):
                            actions.append("resumed")
                            paused_now = False

                if not reset_done:
                    if shot_path is not None:
                        prev_pose = None
                        prev_time = None
                    else:
                        prev_pose = pose
                        prev_time = now
                    if paused_now and not watch_cfg.auto_reset:
                        paused_pose = pose

                action_str = "+".join(actions) if actions else None
                for kind, msg in anomalies:
                    events.append(
                        WatchEvent(
                            elapsed_s=round(elapsed, 2),
                            kind=kind,
                            message=msg,
                            pose=[round(v, 4) if math.isfinite(v) else None for v in pose],
                            screenshot=shot_path,
                            action_taken=action_str,
                        )
                    )

                if watch_cfg.stop_on_issue:
                    break

            time.sleep(watch_cfg.interval)
    except KeyboardInterrupt:
        pass

    report = WatchReport(
        entity=entity_name,
        duration_s=time.monotonic() - start,
        samples=samples,
        events=events,
        report_path=str(report_file),
    )
    report_file.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    return report
