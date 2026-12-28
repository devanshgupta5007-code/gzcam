"""Unit tests for gzcam.config and gzcam.backends."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from gzcam.backends import candidate_backends, capture_gz_service, capture_screenshot
from gzcam.config import load_config, resolve_target
from gzcam.session import build_gz_cmd


def test_config_loading_and_env_override(tmp_path: Path, monkeypatch):
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        """
launcher = "distrobox enter ros2 --"
backend = "hypruse"
crop_sidebar = false
settle_time = 0.5

[profiles.demo]
sdf = "/tmp/demo.sdf"
cwd = "/tmp"

[extents]
CustomCrate = [0.6, 0.4, 0.5]
""",
        encoding="utf-8",
    )
    monkeypatch.delenv("GZCAM_LAUNCHER", raising=False)
    monkeypatch.delenv("GZCAM_BACKEND", raising=False)

    cfg = load_config(cfg_file)
    assert cfg.launcher == ["distrobox", "enter", "ros2", "--"]
    assert cfg.backend == "hypruse"
    assert cfg.crop_sidebar is False
    assert cfg.settle_time == pytest.approx(0.5)
    assert cfg.extents["CustomCrate"] == (0.6, 0.4, 0.5)

    sdf, prof = resolve_target("demo", cfg)
    assert sdf == "/tmp/demo.sdf"
    assert prof is not None and prof.cwd == "/tmp"

    monkeypatch.setenv("GZCAM_LAUNCHER", "/opt/enter_gz.sh")
    cfg2 = load_config(cfg_file)
    assert cfg2.launcher == ["/opt/enter_gz.sh"]


def test_build_gz_cmd():
    assert build_gz_cmd(None, "sim", "-r", "w.sdf") == ["gz", "sim", "-r", "w.sdf"]
    assert build_gz_cmd(["docker", "exec", "gz"], "service", "-l") == [
        "docker",
        "exec",
        "gz",
        "gz",
        "service",
        "-l",
    ]


def test_candidate_backends_x11_ubuntu(monkeypatch):
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setenv("DISPLAY", ":0")
    with patch("gzcam.backends.shutil.which", side_effect=lambda c: "/usr/bin/scrot" if c == "scrot" else None):
        assert candidate_backends("auto") == ["gz", "scrot"]


def test_candidate_backends_hyprland(monkeypatch):
    monkeypatch.setenv("HYPRLAND_INSTANCE_SIGNATURE", "sig")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-1")
    monkeypatch.delenv("DISPLAY", raising=False)
    with patch("gzcam.backends.shutil.which", side_effect=lambda c: f"/usr/bin/{c}" if c in ("hypruse", "grim") else None):
        assert candidate_backends("auto") == ["gz", "hypruse", "grim"]


def test_capture_screenshot_falls_back_from_gz_to_grim(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-1")
    monkeypatch.delenv("DISPLAY", raising=False)
    out = tmp_path / "out.png"

    with (
        patch("gzcam.backends.shutil.which", side_effect=lambda c: "/usr/bin/grim" if c == "grim" else None),
        patch("gzcam.backends.capture_gz_service", return_value=False),
        patch("gzcam.backends.capture_grim", return_value=True) as mock_grim,
    ):
        path, used, win = capture_screenshot(out, backend="auto")
        assert path == str(out)
        assert used == "grim"
        assert win is None
        mock_grim.assert_called_once()


def test_capture_gz_service_moves_staged_png(tmp_path: Path):
    from PIL import Image

    out = tmp_path / "shot.png"

    def fake_run(cmd, **kwargs):
        # Extract stage_dir from `--req 'data: "<dir>"'`
        req_str = cmd[cmd.index("--req") + 1]
        stage_dir = Path(req_str.split('"')[1])
        Image.new("RGB", (64, 48), color=(10, 20, 30)).save(stage_dir / "2026-12-27T09.png")

        class _Proc:
            returncode = 0
            stdout = "data: true\n"

        return _Proc()

    with patch("gzcam.backends.subprocess.run", side_effect=fake_run):
        assert capture_gz_service(out) is True
    assert out.is_file()
    with Image.open(out) as im:
        assert im.size == (64, 48)


def test_capture_gz_service_preserves_existing_file_and_rejects_dir(tmp_path: Path):
    d = tmp_path / "adir"
    d.mkdir()
    with pytest.raises(IsADirectoryError):
        capture_gz_service(d)
    assert d.is_dir()

    out = tmp_path / "existing.png"
    out.write_bytes(b"keep-me")

    class _FailProc:
        returncode = 1
        stdout = "data: false\n"

    with patch("gzcam.backends.subprocess.run", return_value=_FailProc()):
        assert capture_gz_service(out) is False
    assert out.read_bytes() == b"keep-me"


def test_find_gz_window_prefers_class_and_grim_crops_by_default(monkeypatch):
    import inspect
    import json

    from gzcam.backends import capture_grim, find_gz_window

    assert inspect.signature(capture_grim).parameters["crop_sidebar"].default is True

    monkeypatch.setenv("HYPRLAND_INSTANCE_SIGNATURE", "sig")
    clients = [
        {"address": "0xtitle", "class": "firefox", "title": "Gazebo Docs", "workspace": {"id": 1}},
        {"address": "0xreal", "class": "gz-sim-gui", "title": "World", "workspace": {"id": 1}},
    ]
    with (
        patch("gzcam.backends._has_cmd", side_effect=lambda c: c == "hyprctl"),
        patch("gzcam.backends.subprocess.check_output", return_value=json.dumps(clients)),
    ):
        assert find_gz_window(ws=1) == "0xreal"

    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    monkeypatch.setenv("DISPLAY", ":0")
    calls = []

    def fake_xdo(cmd, **kw):
        calls.append(cmd)
        return "12345\n"

    with (
        patch("gzcam.backends._has_cmd", side_effect=lambda c: c == "xdotool"),
        patch("gzcam.backends.subprocess.check_output", side_effect=fake_xdo),
    ):
        assert find_gz_window() == "12345"
    assert "--class" in calls[0]


def test_get_state_file_with_session(tmp_path: Path, monkeypatch):
    from gzcam.config import get_state_file

    monkeypatch.setenv("GZCAM_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("GZCAM_SESSION", raising=False)
    assert get_state_file() == tmp_path / "state.json"

    monkeypatch.setenv("GZCAM_SESSION", "../sim A/1")
    sf = get_state_file()
    assert sf.parent == tmp_path / "sessions"
    assert ".." not in sf.name and "/" not in sf.name
