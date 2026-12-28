"""Command-line interface for gzcam."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from gzcam import __version__
from gzcam.backends import VALID_BACKENDS
from gzcam.config import (
    GzcamConfig,
    get_shot_dir,
    load_config,
    parse_cmd_value,
    resolve_target,
    sanitize_name,
)
from gzcam.geometry import parse_sdf_entities
from gzcam.publish import (
    COLOR_MAP,
    publish_goal,
    publish_initial_pose,
    publish_marker,
    publish_point,
)
from gzcam.session import (
    capture,
    capture_headless_frame,
    close_session,
    control_world,
    get_live_entity_pose,
    get_status,
    load_state,
    move_camera,
    open_session,
)
from gzcam.urdf import build_preview_world
from gzcam.visual import load_batch_spec, render_diff, stitch_turntable
from gzcam.watch import WatchConfig, watch_entity


def _resolve_entity(name: str, entities: dict[str, tuple[float, float, float]]) -> str:
    if name in entities:
        return name
    matches = [k for k in entities if name.lower() in k.lower()]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        sys.exit(f"gzcam: entity '{name}' not found in SDF world.")
    sys.exit(f"gzcam: entity '{name}' is ambiguous. Matches: {', '.join(matches[:12])}")


def _launcher_arg(args: argparse.Namespace) -> list[str] | None:
    raw = getattr(args, "launcher", None)
    return parse_cmd_value(raw) if raw is not None else None


def _crop_flag(args: argparse.Namespace, cfg: GzcamConfig) -> bool:
    if getattr(args, "no_crop", False):
        return False
    return cfg.crop_sidebar


def cmd_open(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    st = open_session(
        args.target,
        cfg,
        ws=args.ws,
        launcher_override=_launcher_arg(args),
        backend_override=args.backend,
        cwd_override=args.cwd,
        timeout=args.timeout,
        headless=args.headless,
        width=args.width,
        height=args.height,
        fov=args.fov,
    )
    mode = "headless" if st.get("headless") else "gui"
    print(
        f"READY target={st['target']} mode={mode} partition={st['partition']} "
        f"pid={st['pid']} win={st.get('win') or 'none'}"
    )
    return 0


def cmd_close(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    close_session()
    print("CLOSED")
    return 0


def cmd_status(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    print(json.dumps(get_status(), indent=2))
    return 0


def cmd_list(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    if args.target:
        sdf, _ = resolve_target(args.target, cfg)
    else:
        st = load_state()
        sdf = st.get("sdf")
    if not sdf or not os.path.isfile(sdf):
        sys.exit("gzcam: no active SDF world. Pass an SDF path or run 'gzcam open <world.sdf>'.")
    ents = parse_sdf_entities(sdf)
    for k, (x, y, z) in ents.items():
        if not k.endswith("_vis") and not k.endswith("_col"):
            print(f"{k:28s} ({x:7.2f}, {y:7.2f}, {z:6.2f})")
    return 0


def cmd_look(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    st = load_state()
    move_camera(
        st,
        (args.x, args.y, args.z),
        tuple(args.at),
        settle_time=cfg.settle_time,
        launcher_override=_launcher_arg(args),
    )
    p = capture(
        st,
        args.out,
        backend_override=args.backend,
        launcher_override=_launcher_arg(args),
        crop_sidebar=_crop_flag(args, cfg),
    )
    print(p)
    return 0


def cmd_entity(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    st = load_state()
    ents = parse_sdf_entities(st.get("sdf"))
    resolved = _resolve_entity(args.name, ents)
    ex, ey, ez = ents[resolved]
    tz = ez + args.zoff
    yr = math.radians(args.yaw)
    er = math.radians(args.elev)
    d_xy = args.dist * math.cos(er)
    cam = (ex + d_xy * math.cos(yr), ey + d_xy * math.sin(yr), tz + args.dist * math.sin(er))
    move_camera(
        st,
        cam,
        (ex, ey, tz),
        settle_time=cfg.settle_time,
        launcher_override=_launcher_arg(args),
    )
    p = capture(
        st,
        args.out,
        backend_override=args.backend,
        launcher_override=_launcher_arg(args),
        crop_sidebar=_crop_flag(args, cfg),
    )
    print(f"{p}  # entity={resolved} at ({ex:.2f},{ey:.2f},{ez:.2f})")
    return 0


def cmd_orbit(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    from PIL import Image, ImageDraw

    st = load_state()
    ents = parse_sdf_entities(st.get("sdf"))
    resolved = _resolve_entity(args.name, ents)
    ex, ey, ez = ents[resolved]
    tz = ez + args.zoff
    er = math.radians(args.elev)
    d_xy = args.dist * math.cos(er)
    keep_frames = bool(getattr(args, "keep_frames", False))

    tiles = []
    with tempfile.TemporaryDirectory(prefix="gzcam_orbit_") as tmpdir:
        for yaw_deg in (0, 90, 180, 270):
            yr = math.radians(yaw_deg)
            cam = (ex + d_xy * math.cos(yr), ey + d_xy * math.sin(yr), tz + args.dist * math.sin(er))
            move_camera(
                st,
                cam,
                (ex, ey, tz),
                settle_time=cfg.settle_time,
                launcher_override=_launcher_arg(args),
            )
            frame_out = None if keep_frames else str(Path(tmpdir) / f"yaw_{yaw_deg}.png")
            p = capture(
                st,
                frame_out,
                backend_override=args.backend,
                launcher_override=_launcher_arg(args),
                crop_sidebar=_crop_flag(args, cfg),
            )
            with Image.open(p) as raw_im:
                im = raw_im.convert("RGB").resize((640, 420), Image.Resampling.LANCZOS)
            draw = ImageDraw.Draw(im)
            label = f"{resolved}  yaw={yaw_deg} deg"
            box_w = max(210, 8 * len(label) + 16)
            draw.rectangle((0, 0, box_w, 28), fill=(18, 22, 28))
            draw.text((10, 7), label, fill=(245, 245, 245))
            tiles.append(im)

    sheet = Image.new("RGB", (1280, 840))
    for i, im in enumerate(tiles):
        sheet.paste(im, ((i % 2) * 640, (i // 2) * 420))

    shot_dir = get_shot_dir()
    shot_dir.mkdir(parents=True, exist_ok=True)
    safe_resolved = sanitize_name(resolved, "entity")
    outp = args.out or str(shot_dir / f"orbit_{safe_resolved}_{int(time.time())}.png")
    Path(outp).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(outp)
    print(outp)
    return 0


def cmd_top(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    st = load_state()
    move_camera(
        st,
        (args.x, args.y - 0.15, args.h),
        (args.x, args.y, args.z),
        settle_time=cfg.settle_time,
        launcher_override=_launcher_arg(args),
    )
    p = capture(
        st,
        args.out,
        backend_override=args.backend,
        launcher_override=_launcher_arg(args),
        crop_sidebar=_crop_flag(args, cfg),
    )
    print(p)
    return 0


def cmd_shot(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    st = load_state()
    p = capture(
        st,
        args.out,
        backend_override=args.backend,
        launcher_override=_launcher_arg(args),
        crop_sidebar=_crop_flag(args, cfg),
    )
    print(p)
    return 0


def cmd_topic_shot(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    st = load_state()
    shot_dir = get_shot_dir()
    shot_dir.mkdir(parents=True, exist_ok=True)
    safe_topic = sanitize_name(args.topic.strip("/"), "topic")
    dest = args.out or str(shot_dir / f"topic_{safe_topic}_{int(time.time() * 1000)}.png")
    path = capture_headless_frame(
        st,
        dest,
        topic=args.topic,
        launcher_override=_launcher_arg(args),
    )
    print(path)
    return 0


def cmd_reload(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    st = load_state()
    target = st.get("target") or st.get("sdf")
    if not target:
        sys.exit("gzcam: no previous session to reload.")
    last_cam = st.get("last_cam")
    last_tgt = st.get("last_tgt")
    ws = int(st["ws"]) if st.get("ws") is not None else None
    cli_l = _launcher_arg(args)
    launcher = cli_l if cli_l is not None else st.get("launcher")
    backend = args.backend or st.get("backend")

    st2 = open_session(
        target,
        cfg,
        ws=ws,
        launcher_override=launcher,
        backend_override=backend,
        cwd_override=st.get("cwd"),
        headless=bool(st.get("headless", False)),
    )
    if last_cam and last_tgt:
        move_camera(
            st2,
            tuple(last_cam),
            tuple(last_tgt),
            settle_time=cfg.settle_time,
            launcher_override=launcher,
        )
        p = capture(
            st2,
            args.out,
            backend_override=backend,
            launcher_override=launcher,
            crop_sidebar=_crop_flag(args, cfg),
        )
        print(p)
    else:
        print(f"RELOADED target={target} partition={st2['partition']}")
    return 0


def cmd_follow(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    st = load_state()
    launcher = _launcher_arg(args)
    live_pos = get_live_entity_pose(st, args.name, launcher_override=launcher)
    if live_pos is None:
        ents = parse_sdf_entities(st.get("sdf"))
        resolved = _resolve_entity(args.name, ents)
        live_pos = ents[resolved]
        source = "sdf"
    else:
        resolved = args.name
        source = "live"

    ex, ey, ez = live_pos
    tz = ez + args.zoff
    yr = math.radians(args.yaw)
    er = math.radians(args.elev)
    d_xy = args.dist * math.cos(er)
    cam = (ex + d_xy * math.cos(yr), ey + d_xy * math.sin(yr), tz + args.dist * math.sin(er))
    move_camera(
        st,
        cam,
        (ex, ey, tz),
        settle_time=cfg.settle_time,
        launcher_override=launcher,
    )
    p = capture(
        st,
        args.out,
        backend_override=args.backend,
        launcher_override=launcher,
        crop_sidebar=_crop_flag(args, cfg),
    )
    print(f"{p}  # follow={resolved} ({source}) at ({ex:.2f},{ey:.2f},{ez:.2f})")
    return 0


def cmd_pause(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    st = load_state()
    ok = control_world(st, pause=True, launcher_override=_launcher_arg(args))
    print("PAUSED" if ok else "PAUSE_FAILED")
    return 0 if ok else 1


def cmd_play(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    st = load_state()
    ok = control_world(st, pause=False, launcher_override=_launcher_arg(args))
    print("PLAYING" if ok else "PLAY_FAILED")
    return 0 if ok else 1


def cmd_step(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    st = load_state()
    ok = control_world(st, pause=True, step=args.count, launcher_override=_launcher_arg(args))
    print(f"STEPPED {args.count}" if ok else "STEP_FAILED")
    return 0 if ok else 1


def cmd_spin(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    st = load_state()
    launcher = _launcher_arg(args)
    live_pos = get_live_entity_pose(st, args.name, launcher_override=launcher)
    if live_pos is not None:
        resolved = args.name
        ex, ey, ez = live_pos
    else:
        ents = parse_sdf_entities(st.get("sdf"))
        resolved = _resolve_entity(args.name, ents)
        ex, ey, ez = ents[resolved]

    tz = ez + args.zoff
    er = math.radians(args.elev)
    d_xy = args.dist * math.cos(er)
    keep_frames = bool(getattr(args, "keep_frames", False))
    n = max(4, args.steps)
    shot_dir = get_shot_dir()
    shot_dir.mkdir(parents=True, exist_ok=True)
    safe_resolved = sanitize_name(resolved, "entity")
    outp = args.out or str(shot_dir / f"spin_{safe_resolved}_{int(time.time())}.gif")

    with tempfile.TemporaryDirectory(prefix="gzcam_spin_") as tmpdir:
        frames: list[str] = []
        for i in range(n):
            yaw_deg = 360.0 * i / n
            yr = math.radians(yaw_deg)
            cam = (ex + d_xy * math.cos(yr), ey + d_xy * math.sin(yr), tz + args.dist * math.sin(er))
            move_camera(
                st,
                cam,
                (ex, ey, tz),
                settle_time=cfg.settle_time,
                launcher_override=launcher,
            )
            frame_out = None if keep_frames else str(Path(tmpdir) / f"frame_{i:03d}.png")
            p = capture(
                st,
                frame_out,
                backend_override=args.backend,
                launcher_override=launcher,
                crop_sidebar=_crop_flag(args, cfg),
            )
            frames.append(p)
        result = stitch_turntable(frames, outp, fps=args.fps, width=args.width)
    print(result)
    return 0


def cmd_preview(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    launcher = _launcher_arg(args) if args.launcher is not None else cfg.launcher
    shot_dir = get_shot_dir()
    world_sdf, model_name = build_preview_world(
        args.file, shot_dir / "preview", launcher=launcher
    )
    open_session(
        str(world_sdf),
        cfg,
        ws=args.ws,
        launcher_override=launcher,
        backend_override=args.backend,
        timeout=args.timeout,
        headless=args.headless,
        width=args.width,
        height=args.height,
        fov=args.fov,
    )
    orbit_args = argparse.Namespace(
        name=model_name,
        dist=args.dist,
        elev=args.elev,
        zoff=args.zoff,
        out=args.out,
        backend=args.backend,
        launcher=args.launcher,
        no_crop=args.no_crop,
        keep_frames=False,
    )
    try:
        return cmd_orbit(orbit_args, cfg)
    finally:
        if not args.keep_open:
            close_session(quiet=True)


def cmd_batch(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    st = load_state()
    views = load_batch_spec(args.spec)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ents = parse_sdf_entities(st.get("sdf"))
    launcher = _launcher_arg(args)
    saved: list[str] = []

    for idx, v in enumerate(views):
        vname = sanitize_name(str(v.get("name") or f"view_{idx:02d}"), f"view_{idx:02d}")
        mode = str(v.get("mode") or "look")
        dest = str(out_dir / f"{vname}.png")
        if mode == "look":
            cam = tuple(float(c) for c in v["cam"])
            at = tuple(float(c) for c in v["at"])
            move_camera(st, cam, at, settle_time=cfg.settle_time, launcher_override=launcher)
        elif mode == "top":
            x, y = float(v["x"]), float(v["y"])
            h, z = float(v.get("h", 14.0)), float(v.get("z", 0.0))
            move_camera(st, (x, y - 0.15, h), (x, y, z), settle_time=cfg.settle_time, launcher_override=launcher)
        elif mode == "entity":
            resolved = _resolve_entity(str(v["entity"]), ents)
            ex, ey, ez = ents[resolved]
            zoff = float(v.get("zoff", 0.55))
            dist = float(v.get("dist", 2.8))
            yr = math.radians(float(v.get("yaw", 35.0)))
            er = math.radians(float(v.get("elev", 22.0)))
            d_xy = dist * math.cos(er)
            tz = ez + zoff
            cam = (ex + d_xy * math.cos(yr), ey + d_xy * math.sin(yr), tz + dist * math.sin(er))
            move_camera(st, cam, (ex, ey, tz), settle_time=cfg.settle_time, launcher_override=launcher)
        else:
            raise ValueError(f"gzcam: unsupported batch view mode '{mode}' in view '{vname}'")

        p = capture(
            st,
            dest,
            backend_override=args.backend,
            launcher_override=launcher,
            crop_sidebar=_crop_flag(args, cfg),
        )
        saved.append(p)
        print(p)

    return 0


def cmd_diff(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    metrics = render_diff(args.before, args.after, args.out, amplify=args.amplify)
    print(json.dumps(metrics, indent=2))
    return 0


def _effective_launcher(args: argparse.Namespace, cfg: GzcamConfig) -> list[str] | None:
    cli_l = _launcher_arg(args)
    if cli_l is not None:
        return cli_l
    st = load_state()
    return st.get("launcher") or cfg.launcher or None


def cmd_point(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    st = load_state()
    res = publish_point(
        st,
        args.x,
        args.y,
        args.z,
        frame=args.frame,
        topic=args.topic,
        show_marker=args.show,
        marker_id=args.id,
        color=args.color,
        scale=args.scale,
        label=args.label,
        launcher_override=_effective_launcher(args, cfg),
    )
    print(json.dumps(res, indent=2))
    return 0


def cmd_goal(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    st = load_state()
    res = publish_goal(
        st,
        args.x,
        args.y,
        z=args.z,
        yaw_deg=args.yaw,
        frame=args.frame,
        topic=args.topic,
        show_marker=args.show,
        color=args.color,
        launcher_override=_effective_launcher(args, cfg),
    )
    print(json.dumps(res, indent=2))
    return 0


def cmd_pose(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    st = load_state()
    res = publish_initial_pose(
        st,
        args.x,
        args.y,
        yaw_deg=args.yaw,
        frame=args.frame,
        topic=args.topic,
        show_marker=args.show,
        color=args.color,
        launcher_override=_effective_launcher(args, cfg),
    )
    print(json.dumps(res, indent=2))
    return 0


def cmd_marker(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    st = load_state()
    res = publish_marker(
        st,
        args.x,
        args.y,
        args.z,
        marker_id=args.id,
        scale=args.scale,
        color=args.color,
        label=args.label,
        clear=args.clear,
        delete_id=args.delete,
        launcher_override=_effective_launcher(args, cfg),
    )
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok", True) else 1


def cmd_watch(args: argparse.Namespace, cfg: GzcamConfig) -> int:
    st = load_state()
    wcfg = WatchConfig(
        interval=args.interval,
        duration=args.duration,
        max_tilt_deg=args.max_tilt,
        min_z=args.min_z,
        max_jump=args.max_jump,
        stall_seconds=args.stall_sec,
        auto_pause=args.auto_pause,
        auto_reset=args.auto_reset,
        stop_on_issue=args.stop_on_issue,
        capture_shots=not args.no_shots,
        dist=args.dist,
        yaw=args.yaw,
        elev=args.elev,
        zoff=args.zoff,
    )
    report = watch_entity(
        st,
        args.name,
        cfg,
        wcfg,
        out_dir=args.out_dir,
        backend_override=args.backend,
        launcher_override=_launcher_arg(args),
        crop_sidebar=_crop_flag(args, cfg),
    )
    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        status = "CLEAN" if report.clean else f"{len(report.events)} ANOMALY(S)"
        print(
            f"WATCH entity={report.entity} samples={report.samples} "
            f"duration={report.duration_s:.1f}s status={status}"
        )
        for ev in report.events:
            extra = []
            if ev.action_taken:
                extra.append(f"action={ev.action_taken}")
            if ev.screenshot:
                extra.append(f"shot={ev.screenshot}")
            suffix = f" ({', '.join(extra)})" if extra else ""
            print(f"  [{ev.elapsed_s:5.1f}s] [{ev.kind}] {ev.message}{suffix}")
        if report.report_path:
            print(f"Report: {report.report_path}")
    return 0 if report.clean else 1


def _add_capture_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", help="Output PNG file path")
    parser.add_argument(
        "--backend",
        choices=VALID_BACKENDS,
        default=None,
        help="Screenshot backend override",
    )
    parser.add_argument(
        "--launcher",
        default=None,
        help="Command wrapper prefix for invoking gz (e.g. 'distrobox enter ros2 --')",
    )
    parser.add_argument(
        "--no-crop",
        action="store_true",
        help="Disable Gazebo sidebar cropping on window-capture backends",
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="gzcam",
        description="Persistent interactive Gazebo camera CLI for visual world inspection.",
    )
    ap.add_argument("--version", action="version", version=f"gzcam {__version__}")
    ap.add_argument("--config", help="Path to custom config.toml")
    ap.add_argument("--session", default=None, help="Named session state slot (sets GZCAM_SESSION)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("open", help="Start a persistent Gazebo session for an SDF world or profile")
    p.add_argument("target", help="Path to .sdf file or profile name from config.toml")
    p.add_argument("--ws", type=int, default=None, help="Optional Hyprland workspace number")
    p.add_argument("--launcher", default=None, help="Wrapper command prefix for gz")
    p.add_argument("--backend", choices=VALID_BACKENDS, default=None, help="Screenshot backend")
    p.add_argument("--cwd", default=None, help="Working directory for Gazebo process")
    p.add_argument("--timeout", type=float, default=35.0, help="Startup timeout in seconds")
    p.add_argument("--width", type=int, default=960, help="Headless camera width in pixels")
    p.add_argument("--height", type=int, default=640, help="Headless camera height in pixels")
    p.add_argument("--fov", type=float, default=1.047, help="Headless camera horizontal FOV (rad)")
    p.add_argument(
        "--headless",
        action="store_true",
        help="Run Gazebo server-only (-s) with an injected camera sensor topic (for Docker/CI)",
    )
    p.set_defaults(fn=cmd_open)

    p = sub.add_parser("close", help="Close the active Gazebo session")
    p.set_defaults(fn=cmd_close)

    p = sub.add_parser("status", help="Show active session status as JSON")
    p.set_defaults(fn=cmd_status)

    p = sub.add_parser("list", help="List named models and poses from the active or given SDF")
    p.add_argument("target", nargs="?", default=None, help="Optional SDF path or profile name")
    p.set_defaults(fn=cmd_list)

    p = sub.add_parser("look", help="Move camera to (X, Y, Z) looking at --at TX TY TZ")
    p.add_argument("x", type=float)
    p.add_argument("y", type=float)
    p.add_argument("z", type=float)
    p.add_argument("--at", nargs=3, type=float, required=True, metavar=("TX", "TY", "TZ"))
    _add_capture_flags(p)
    p.set_defaults(fn=cmd_look)

    p = sub.add_parser("entity", help="Frame any model/entity by name from a chosen angle")
    p.add_argument("name", help="Entity name or unique substring")
    p.add_argument("--dist", type=float, default=2.8, help="Camera distance in meters")
    p.add_argument("--yaw", type=float, default=35.0, help="Azimuth angle in degrees")
    p.add_argument("--elev", type=float, default=22.0, help="Elevation angle in degrees")
    p.add_argument("--zoff", type=float, default=0.55, help="Vertical target offset in meters")
    _add_capture_flags(p)
    p.set_defaults(fn=cmd_entity)

    p = sub.add_parser("orbit", help="Capture 4-angle (0/90/180/270 deg) 2x2 contact sheet")
    p.add_argument("name", help="Entity name or unique substring")
    p.add_argument("--dist", type=float, default=2.8, help="Camera distance in meters")
    p.add_argument("--elev", type=float, default=22.0, help="Elevation angle in degrees")
    p.add_argument("--zoff", type=float, default=0.55, help="Vertical target offset in meters")
    p.add_argument("--keep-frames", action="store_true", help="Keep intermediate tile PNGs")
    _add_capture_flags(p)
    p.set_defaults(fn=cmd_orbit)

    p = sub.add_parser("top", help="Top-down view centered at (X, Y) from height H")
    p.add_argument("x", type=float)
    p.add_argument("y", type=float)
    p.add_argument("--h", type=float, default=14.0, help="Camera height Z in meters")
    p.add_argument("--z", type=float, default=0.0, help="Target Z in meters")
    _add_capture_flags(p)
    p.set_defaults(fn=cmd_top)

    p = sub.add_parser("shot", help="Capture current view without moving camera")
    _add_capture_flags(p)
    p.set_defaults(fn=cmd_shot)

    p = sub.add_parser("topic-shot", help="Capture one frame from a Gazebo image/depth topic")
    p.add_argument("topic", help="Gazebo topic name (e.g. /camera/image)")
    p.add_argument("--out", help="Output PNG file path")
    p.add_argument("--launcher", default=None, help="Wrapper command prefix for gz")
    p.set_defaults(fn=cmd_topic_shot)

    p = sub.add_parser("reload", help="Restart current world and restore last camera pose")
    _add_capture_flags(p)
    p.set_defaults(fn=cmd_reload)

    p = sub.add_parser("follow", help="Track a live moving robot/model via gz model pose")
    p.add_argument("name", help="Live model name")
    p.add_argument("--dist", type=float, default=2.8, help="Camera distance in meters")
    p.add_argument("--yaw", type=float, default=35.0, help="Azimuth angle in degrees")
    p.add_argument("--elev", type=float, default=22.0, help="Elevation angle in degrees")
    p.add_argument("--zoff", type=float, default=0.55, help="Vertical target offset in meters")
    _add_capture_flags(p)
    p.set_defaults(fn=cmd_follow)

    p = sub.add_parser("pause", help="Pause simulation physics")
    p.add_argument("--launcher", default=None, help="Wrapper command prefix for gz")
    p.set_defaults(fn=cmd_pause)

    p = sub.add_parser("play", help="Resume simulation physics")
    p.add_argument("--launcher", default=None, help="Wrapper command prefix for gz")
    p.set_defaults(fn=cmd_play)

    p = sub.add_parser("step", help="Advance paused simulation by N physics steps")
    p.add_argument("count", type=int, nargs="?", default=1, help="Number of physics steps")
    p.add_argument("--launcher", default=None, help="Wrapper command prefix for gz")
    p.set_defaults(fn=cmd_step)

    p = sub.add_parser("spin", help="Capture a smooth 360-degree turntable GIF or MP4")
    p.add_argument("name", help="Entity name or unique substring")
    p.add_argument("--steps", type=int, default=16, help="Number of frames around 360 deg")
    p.add_argument("--fps", type=int, default=8, help="Output frames per second")
    p.add_argument("--width", type=int, default=800, help="Output width in pixels")
    p.add_argument("--dist", type=float, default=2.8, help="Camera distance in meters")
    p.add_argument("--elev", type=float, default=22.0, help="Elevation angle in degrees")
    p.add_argument("--zoff", type=float, default=0.55, help="Vertical target offset in meters")
    p.add_argument("--keep-frames", action="store_true", help="Keep intermediate frame PNGs")
    _add_capture_flags(p)
    p.set_defaults(fn=cmd_spin)

    p = sub.add_parser("preview", help="Wrap a .urdf, .xacro, or model .sdf and capture an orbit sheet")
    p.add_argument("file", help="Path to .urdf, .urdf.xacro, or model .sdf")
    p.add_argument("--dist", type=float, default=2.5, help="Camera distance in meters")
    p.add_argument("--elev", type=float, default=22.0, help="Elevation angle in degrees")
    p.add_argument("--zoff", type=float, default=0.45, help="Vertical target offset in meters")
    p.add_argument("--ws", type=int, default=None, help="Optional Hyprland workspace number")
    p.add_argument("--timeout", type=float, default=35.0, help="Startup timeout in seconds")
    p.add_argument("--width", type=int, default=960, help="Headless camera width in pixels")
    p.add_argument("--height", type=int, default=640, help="Headless camera height in pixels")
    p.add_argument("--fov", type=float, default=1.047, help="Headless camera horizontal FOV (rad)")
    p.add_argument("--headless", action="store_true", help="Run preview in headless mode")
    p.add_argument("--keep-open", action="store_true", help="Leave Gazebo open after capturing")
    _add_capture_flags(p)
    p.set_defaults(fn=cmd_preview)

    p = sub.add_parser("batch", help="Capture multiple viewpoints from a TOML or JSON manifest")
    p.add_argument("spec", help="Path to batch viewpoints .toml or .json file")
    p.add_argument("--out-dir", required=True, help="Directory to write captured PNGs")
    p.add_argument("--backend", choices=VALID_BACKENDS, default=None, help="Screenshot backend")
    p.add_argument("--launcher", default=None, help="Wrapper command prefix for gz")
    p.add_argument("--no-crop", action="store_true", help="Disable sidebar cropping")
    p.set_defaults(fn=cmd_batch)

    p = sub.add_parser("diff", help="Create a 3-panel BEFORE | AFTER | DIFF HEATMAP comparison PNG")
    p.add_argument("before", help="Path to before PNG")
    p.add_argument("after", help="Path to after PNG")
    p.add_argument("--out", required=True, help="Output comparison PNG path")
    p.add_argument("--amplify", type=float, default=4.0, help="Heatmap amplification factor")
    p.set_defaults(fn=cmd_diff)

    p = sub.add_parser(
        "watch",
        help="Monitor a live entity for flips, floor drops, explosions, or stalls with auto-capture and recovery",
    )
    p.add_argument("name", help="Live model name to monitor")
    p.add_argument("--duration", type=float, default=30.0, help="Seconds to watch (0 = until Ctrl-C)")
    p.add_argument("--interval", type=float, default=1.0, help="Polling interval in seconds")
    p.add_argument("--max-tilt", type=float, default=60.0, help="Flip threshold in degrees (roll/pitch)")
    p.add_argument("--min-z", type=float, default=-0.5, help="Minimum allowed Z height in meters")
    p.add_argument("--max-jump", type=float, default=5.0, help="Max allowed meters moved per sample")
    p.add_argument("--stall-sec", type=float, default=0.0, help="Flag STALLED if stationary for N seconds (0=off)")
    p.add_argument("--auto-pause", action="store_true", help="Pause simulation on anomaly")
    p.add_argument("--auto-reset", action="store_true", help="Teleport entity upright to last safe pose on anomaly")
    p.add_argument("--stop-on-issue", action="store_true", help="Stop watching on first detected anomaly")
    p.add_argument("--no-shots", action="store_true", help="Disable incident screenshot capture")
    p.add_argument("--out-dir", default=None, help="Directory for incident shots and watch_report.json")
    p.add_argument("--json", action="store_true", dest="as_json", help="Print watch report as JSON")
    p.add_argument("--dist", type=float, default=2.8, help="Incident camera distance in meters")
    p.add_argument("--yaw", type=float, default=35.0, help="Incident camera azimuth in degrees")
    p.add_argument("--elev", type=float, default=22.0, help="Incident camera elevation in degrees")
    p.add_argument("--zoff", type=float, default=0.55, help="Incident camera vertical offset in meters")
    p.add_argument("--backend", choices=VALID_BACKENDS, default=None, help="Screenshot backend")
    p.add_argument("--launcher", default=None, help="Wrapper command prefix for gz")
    p.add_argument("--no-crop", action="store_true", help="Disable sidebar cropping")
    p.set_defaults(fn=cmd_watch)

    p = sub.add_parser(
        "point",
        help="Publish a ROS 2 PointStamped (/clicked_point) and optionally drop a Gazebo 3D marker",
    )
    p.add_argument("x", type=float)
    p.add_argument("y", type=float)
    p.add_argument("z", type=float, nargs="?", default=0.0)
    p.add_argument("--frame", default="map", help="TF frame_id")
    p.add_argument("--topic", default="/clicked_point", help="ROS 2 PointStamped topic")
    p.add_argument("--show", action="store_true", help="Also place a visible 3D marker in Gazebo")
    p.add_argument("--id", type=int, default=0, help="Gazebo marker ID")
    p.add_argument("--color", default="red", help=f"Marker color ({', '.join(COLOR_MAP)} or r,g,b)")
    p.add_argument("--scale", type=float, default=0.25, help="Marker size in meters")
    p.add_argument("--label", default=None, help="Optional floating text label in Gazebo")
    p.add_argument("--launcher", default=None, help="Wrapper command prefix for gz/ros2")
    p.set_defaults(fn=cmd_point)

    p = sub.add_parser("goal", help="Publish a 2D Goal Pose (PoseStamped) on /goal_pose")
    p.add_argument("x", type=float)
    p.add_argument("y", type=float)
    p.add_argument("--z", type=float, default=0.0)
    p.add_argument("--yaw", type=float, default=0.0, help="Goal yaw in degrees")
    p.add_argument("--frame", default="map", help="TF frame_id")
    p.add_argument("--topic", default="/goal_pose", help="ROS 2 PoseStamped topic")
    p.add_argument("--show", action="store_true", help="Also drop a Gazebo 3D GOAL marker")
    p.add_argument("--color", default="green", help="Marker color when --show is set")
    p.add_argument("--launcher", default=None, help="Wrapper command prefix for gz/ros2")
    p.set_defaults(fn=cmd_goal)

    p = sub.add_parser("pose", help="Publish a 2D Pose Estimate (PoseWithCovarianceStamped) on /initialpose")
    p.add_argument("x", type=float)
    p.add_argument("y", type=float)
    p.add_argument("--yaw", type=float, default=0.0, help="Initial pose yaw in degrees")
    p.add_argument("--frame", default="map", help="TF frame_id")
    p.add_argument("--topic", default="/initialpose", help="ROS 2 PoseWithCovarianceStamped topic")
    p.add_argument("--show", action="store_true", help="Also drop a Gazebo 3D INIT marker")
    p.add_argument("--color", default="cyan", help="Marker color when --show is set")
    p.add_argument("--launcher", default=None, help="Wrapper command prefix for gz/ros2")
    p.set_defaults(fn=cmd_pose)

    p = sub.add_parser("marker", help="Place a native 3D sphere/text marker (or --clear all) in Gazebo")
    p.add_argument("x", type=float, nargs="?", default=0.0)
    p.add_argument("y", type=float, nargs="?", default=0.0)
    p.add_argument("z", type=float, nargs="?", default=0.0)
    p.add_argument("--id", type=int, default=0, help="Marker ID")
    p.add_argument("--color", default="red", help=f"Marker color ({', '.join(COLOR_MAP)} or r,g,b)")
    p.add_argument("--scale", type=float, default=0.25, help="Marker size in meters")
    p.add_argument("--label", default=None, help="Optional floating text label")
    p.add_argument("--delete", type=int, default=None, help="Delete a single marker by ID")
    p.add_argument("--clear", action="store_true", help="Clear all gzcam markers in Gazebo")
    p.add_argument("--launcher", default=None, help="Wrapper command prefix for gz")
    p.set_defaults(fn=cmd_marker)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.session:
        os.environ["GZCAM_SESSION"] = args.session
    try:
        cfg = load_config(Path(args.config).expanduser() if args.config else None)
        return int(args.fn(args, cfg) or 0)
    except (
        FileNotFoundError,
        IsADirectoryError,
        RuntimeError,
        TimeoutError,
        subprocess.TimeoutExpired,
        ET.ParseError,
        OSError,
        ValueError,
    ) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
