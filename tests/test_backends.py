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
