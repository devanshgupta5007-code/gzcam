"""Pluggable screenshot and window-management backends for gzcam.

Supported screenshot backends:
  - gz:      Gazebo's built-in `/gui/screenshot` service (platform-independent)
  - hypruse: Hyprland Wayland window capture via `hypruse`
  - grim:    Generic wlroots Wayland capture via `grim`
  - scrot:   X11 window/screen capture via `xdotool` + `scrot`
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

VALID_BACKENDS = ("auto", "gz", "hypruse", "grim", "scrot")


def _has_cmd(name: str) -> bool:
    return shutil.which(name) is not None


def _is_hyprland() -> bool:
    return bool(os.environ.get("HYPRLAND_INSTANCE_SIGNATURE"))


def _is_wayland() -> bool:
    return bool(os.environ.get("WAYLAND_DISPLAY"))


def _is_x11() -> bool:
    return bool(os.environ.get("DISPLAY"))


def _match_hyprland_gz_client(clients: list[dict], ws: str | int | None = None) -> dict | None:
    """Return the best matching Gazebo client, preferring window class over title."""
    class_re = re.compile(r"(?:^|[^a-z0-9])(gz|ign|gazebo)(?:[^a-z0-9]|$)", re.IGNORECASE)
    filtered = [
        c
        for c in clients
        if ws is None or str((c.get("workspace") or {}).get("id")) == str(ws)
    ]
    for c in filtered:
        cls = f"{c.get('class') or ''} {c.get('initialClass') or ''}"
        if class_re.search(cls):
            return c
    for c in filtered:
        if "gazebo" in (c.get("title") or "").lower():
            return c
    return None


def find_gz_window(ws: str | int | None = None) -> str | None:
    """Find a running Gazebo GUI window ID using the active desktop's tool if available."""
    if _is_hyprland() and _has_cmd("hyprctl"):
        try:
            clients = json.loads(
                subprocess.check_output(
                    ["hyprctl", "clients", "-j"], text=True, stderr=subprocess.DEVNULL
                )
            )
            matched = _match_hyprland_gz_client(clients, ws=ws)
            if matched and matched.get("address"):
                return str(matched["address"])
        except (subprocess.SubprocessError, OSError, ValueError):
            pass

    if _is_hyprland() and _has_cmd("hypruse"):
        try:
            out = subprocess.check_output(["hypruse", "desktop"], text=True, stderr=subprocess.DEVNULL)
        except (subprocess.SubprocessError, OSError):
            out = ""
        for line in out.splitlines():
            if "Gazebo" in line:
                parts = line.split()
                if len(parts) < 2:
                    continue
                if ws is None or (len(parts) > 3 and parts[2] == "ws" and parts[3] == str(ws)):
                    return parts[1]

    if _is_x11() and _has_cmd("xdotool"):
        for args in (
            ["xdotool", "search", "--class", "^([Gg]z|[Ii]gn|[Gg]azebo)"],
            ["xdotool", "search", "--name", "Gazebo"],
        ):
            try:
                out = subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL)
                lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
                if lines:
                    return lines[-1]
            except (subprocess.SubprocessError, OSError):
                continue

    return None


def switch_workspace(ws: int | str | None) -> str | None:
    """Switch to Hyprland workspace `ws` if running under Hyprland + hypruse.

    Returns the previous workspace ID if switched, or None on other environments.
    """
    if ws is None or not (_is_hyprland() and _has_cmd("hypruse")):
        return None
    prev_ws: str | None = None
    try:
        out = subprocess.check_output(["hypruse", "desktop"], text=True, stderr=subprocess.DEVNULL)
        for line in out.splitlines():
            if "focused" in line and "ws " in line:
                m = re.search(r"ws (\d+)", line)
                if m:
                    prev_ws = m.group(1)
                    break
        subprocess.run(
            ["hypruse", "hypr", "workspace", str(ws)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    return prev_ws


def restore_workspace(prev_ws: str | None) -> None:
    """Restore a previously saved Hyprland workspace if hypruse is available."""
    if not prev_ws or not (_is_hyprland() and _has_cmd("hypruse")):
        return
    subprocess.run(
        ["hypruse", "hypr", "workspace", str(prev_ws)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def _crop_gazebo_sidebar(raw_path: Path, out_path: Path) -> None:
    """Crop Gazebo's title bar and right-hand plugin sidebar from a window screenshot."""
    try:
        from PIL import Image

        with Image.open(raw_path) as im:
            w, h = im.size
            if w > 300 and h > 150:
                im.crop((4, 38, int(w * 0.77), h - 6)).save(out_path)
            else:
                im.save(out_path)
        if raw_path != out_path and raw_path.exists():
            raw_path.unlink()
    except (OSError, ValueError):
        if raw_path != out_path and raw_path.exists():
            os.replace(raw_path, out_path)


def capture_gz_service(
    out_path: Path,
    launcher: list[str] | None = None,
    partition: str | None = None,
    cwd: str | None = None,
    timeout_ms: int = 4000,
) -> bool:
    """Capture a screenshot via Gazebo's built-in `/gui/screenshot` service.

    Gazebo's Screenshot plugin treats `data` as an output directory and writes
    a timestamped PNG inside it, so we pass a temporary directory and move the
    resulting PNG to `out_path`.
    """
    out_path = out_path.resolve()
    if out_path.is_dir():
        raise IsADirectoryError(f"gzcam: output path is a directory: {out_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stage_dir = out_path.parent / f".gz_shot_{os.getpid()}_{int(time.time() * 1000)}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    safe_stage = str(stage_dir).replace("\\", "\\\\").replace('"', '\\"')

    cmd = [
        *(launcher or []),
        "gz",
        "service",
        "-s",
        "/gui/screenshot",
        "--reqtype",
        "gz.msgs.StringMsg",
        "--reptype",
        "gz.msgs.Boolean",
        "--timeout",
        str(timeout_ms),
        "--req",
        f'data: "{safe_stage}"',
    ]
    env = os.environ.copy()
    if partition:
        env["GZ_PARTITION"] = partition

    try:
        proc = subprocess.run(
            cmd,
            env=env,
            cwd=cwd or None,
            capture_output=True,
            text=True,
            check=False,
            timeout=(timeout_ms / 1000.0) + 5.0,
        )
    except (subprocess.SubprocessError, OSError):
        shutil.rmtree(stage_dir, ignore_errors=True)
        return False

    if proc.returncode != 0 or "true" not in (proc.stdout or "").lower():
        shutil.rmtree(stage_dir, ignore_errors=True)
        return False

    # Gazebo streams the PNG asynchronously after replying true; wait for the PNG IEND footer
    png_iend = b"IEND\xaeB`\x82"
    deadline = time.monotonic() + 4.0
    found: Path | None = None
    while time.monotonic() < deadline:
        pngs = [p for p in stage_dir.glob("*.png") if p.is_file() and p.stat().st_size > 24]
        for cand in sorted(pngs, key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                with cand.open("rb") as fh:
                    fh.seek(-8, os.SEEK_END)
                    if fh.read(8) == png_iend:
                        found = cand
                        break
            except OSError:
                continue
        if found is not None:
            break
        time.sleep(0.08)

    if found is not None:
        os.replace(found, out_path)
        shutil.rmtree(stage_dir, ignore_errors=True)
        return True

    shutil.rmtree(stage_dir, ignore_errors=True)
    return False


def capture_hypruse(
    out_path: Path,
    ws: str | int | None = None,
    crop_sidebar: bool = True,
) -> tuple[bool, str | None]:
    """Capture the Gazebo window using `hypruse` on Hyprland."""
    if not (_is_hyprland() and _has_cmd("hypruse")):
        return False, None
    win = find_gz_window(ws) or find_gz_window()
    if not win:
        return False, None

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = out_path.with_suffix(".raw.png") if crop_sidebar else out_path
    try:
        subprocess.run(
            ["hypruse", "screenshot", "--window", win, "--out", str(raw)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.SubprocessError, OSError):
        return False, win

    if crop_sidebar:
        _crop_gazebo_sidebar(raw, out_path)
    return (out_path.is_file() and out_path.stat().st_size > 0), win


def capture_grim(out_path: Path, crop_sidebar: bool = True) -> bool:
    """Capture the Gazebo window or screen using `grim` on Wayland."""
    if not (_is_wayland() and _has_cmd("grim")):
        return False

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = out_path.with_suffix(".raw.png") if crop_sidebar else out_path
    geom: str | None = None

    # On Hyprland, try to grab the Gazebo window's exact geometry via hyprctl
    if _is_hyprland() and _has_cmd("hyprctl"):
        try:
            clients = json.loads(
                subprocess.check_output(["hyprctl", "clients", "-j"], text=True)
            )
            matched = _match_hyprland_gz_client(clients)
            if matched:
                at = matched.get("at") or [0, 0]
                sz = matched.get("size") or [0, 0]
                if sz[0] > 0 and sz[1] > 0:
                    geom = f"{at[0]},{at[1]} {sz[0]}x{sz[1]}"
        except (subprocess.SubprocessError, OSError, ValueError):
            geom = None

    cmd = ["grim", "-g", geom, str(raw)] if geom else ["grim", str(raw)]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (subprocess.SubprocessError, OSError):
        return False

    if crop_sidebar and geom:
        _crop_gazebo_sidebar(raw, out_path)
    elif raw != out_path and raw.exists():
        os.replace(raw, out_path)
    return out_path.is_file() and out_path.stat().st_size > 0


def capture_scrot(out_path: Path, crop_sidebar: bool = True) -> bool:
    """Capture the Gazebo window or screen on X11 using `xdotool` + `scrot`."""
    if not (_is_x11() and _has_cmd("scrot")):
        return False

    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = out_path.with_suffix(".raw.png") if crop_sidebar else out_path
    focused = False

    if _has_cmd("xdotool"):
        win = find_gz_window()
        if win:
            try:
                subprocess.run(
                    ["xdotool", "windowactivate", "--sync", win],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                time.sleep(0.15)
                focused = True
            except (subprocess.SubprocessError, OSError):
                focused = False

    cmd = ["scrot", "-u", "-o", str(raw)] if focused else ["scrot", "-o", str(raw)]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except (subprocess.SubprocessError, OSError):
        return False

    if crop_sidebar and focused:
        _crop_gazebo_sidebar(raw, out_path)
    elif raw != out_path and raw.exists():
        os.replace(raw, out_path)
    return out_path.is_file() and out_path.stat().st_size > 0


def candidate_backends(requested: str = "auto") -> list[str]:
    """Return ordered list of screenshot backends to try for a given request."""
    if requested != "auto":
        if requested not in VALID_BACKENDS:
            raise ValueError(
                f"Unknown backend '{requested}'. Choose from: {', '.join(VALID_BACKENDS)}"
            )
        return [requested]

    order = ["gz"]
    if _is_hyprland() and _has_cmd("hypruse"):
        order.append("hypruse")
    if _is_wayland() and _has_cmd("grim"):
        order.append("grim")
    if _is_x11() and _has_cmd("scrot"):
        order.append("scrot")
    return order


def capture_screenshot(
    out_path: str | Path,
    backend: str = "auto",
    launcher: list[str] | None = None,
    partition: str | None = None,
    ws: str | int | None = None,
    crop_sidebar: bool = True,
    cwd: str | None = None,
) -> tuple[str, str, str | None]:
    """Capture a screenshot using the requested or auto-detected backend.

    Returns (resolved_out_path, backend_used, window_id_or_none).
    """
    target = Path(out_path)
    tried: list[str] = []

    for name in candidate_backends(backend):
        tried.append(name)
        if name == "gz":
            if capture_gz_service(target, launcher=launcher, partition=partition, cwd=cwd):
                return str(target), "gz", None
        elif name == "hypruse":
            ok, win = capture_hypruse(target, ws=ws, crop_sidebar=crop_sidebar)
            if ok:
                return str(target), "hypruse", win
        elif name == "grim" and capture_grim(target, crop_sidebar=crop_sidebar):
            return str(target), "grim", None
        elif name == "scrot" and capture_scrot(target, crop_sidebar=crop_sidebar):
            return str(target), "scrot", None

    raise RuntimeError(
        f"gzcam: failed to capture screenshot (tried backends: {', '.join(tried)}). "
        "Ensure Gazebo is running with the Screenshot plugin or install hypruse/grim/scrot."
    )
