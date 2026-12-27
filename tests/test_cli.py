"""Unit tests for gzcam.cli."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from gzcam.cli import main as cli_main
from gzcam.session import save_state


def test_cli_list_with_sdf_arg(tmp_path: Path, capsys):
    sdf = tmp_path / "sample.sdf"
    sdf.write_text(
        """<sdf version="1.9"><world name="w">
        <model name="robot"><pose>1.5 -2.0 0.25 0 0 0</pose></model>
        <include><name>table_1</name><uri>model://table</uri><pose>3 4 0 0 0 0</pose></include>
        </world></sdf>""",
        encoding="utf-8",
    )
    rc = cli_main(["list", str(sdf)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "robot" in out
    assert "table_1" in out


def test_cli_orbit_generates_2x2_contact_sheet(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("GZCAM_CACHE_DIR", str(tmp_path / "cache"))
    sdf = tmp_path / "world.sdf"
    sdf.write_text(
        """<sdf version="1.9"><world name="w">
        <model name="target_box"><pose>2 3 0.5 0 0 0</pose></model>
        </world></sdf>""",
        encoding="utf-8",
    )
    save_state({"sdf": str(sdf), "partition": "test_part", "launcher": []})

    tile_idx = 0

    def fake_capture(state, out_path=None, **kwargs):
        nonlocal tile_idx
        p = tmp_path / f"tile_{tile_idx}.png"
        tile_idx += 1
        Image.new("RGB", (320, 210), color=(40 * tile_idx, 80, 120)).save(p)
        return str(p)

    out_sheet = tmp_path / "orbit.png"
    with (
        patch("gzcam.cli.move_camera") as mock_move,
        patch("gzcam.cli.capture", side_effect=fake_capture),
    ):
        rc = cli_main(["orbit", "target_box", "--out", str(out_sheet)])

    assert rc == 0
    assert mock_move.call_count == 4
    assert out_sheet.is_file()
    with Image.open(out_sheet) as im:
        assert im.size == (1280, 840)
    assert str(out_sheet) in capsys.readouterr().out


def test_cli_status_and_close(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("GZCAM_CACHE_DIR", str(tmp_path / "cache"))
    save_state({"target": "demo.sdf", "sdf": "/tmp/demo.sdf", "pid": None})

    with patch("gzcam.session.find_gz_window", return_value=None):
        rc = cli_main(["status"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["alive"] is False
    assert data["target"] == "demo.sdf"

    rc2 = cli_main(["close"])
    assert rc2 == 0
    assert "CLOSED" in capsys.readouterr().out
