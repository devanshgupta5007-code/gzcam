"""Unit tests for gzcam.watch (live anomaly detection, auto-pause, auto-reset, CLI, MCP)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from gzcam.cli import main as cli_main
from gzcam.config import GzcamConfig
from gzcam.mcp_server import handle_request
from gzcam.session import get_live_entity_pose6, save_state
from gzcam.watch import WatchConfig, detect_anomalies, watch_entity


def test_get_live_entity_pose6_parses_xyz_and_rpy():
    sample = (
        "Model: [rover]\n"
        "  - Pose [ XYZ (m) ] [ RPY (rad) ]:\n"
        "    [1.25 -2.50 0.35]\n"
        "    [0.10 -0.20 1.57]\n"
    )
    with patch("gzcam.session.subprocess.check_output", return_value=sample):
        pose = get_live_entity_pose6({"partition": "p"}, "rover")
    assert pose == (1.25, -2.50, 0.35, 0.10, -0.20, 1.57)


def test_detect_anomalies_cases():
    # Clean upright pose
    assert detect_anomalies((0.0, 0.0, 0.3, 0.05, -0.05, 1.0), (0.0, 0.0, 0.3, 0, 0, 1.0)) == []

    # Flipped (roll > 60 deg)
    flipped = detect_anomalies((1.0, 0.0, 0.2, math.radians(85.0), 0.0, 0.0), None)
    assert [k for k, _ in flipped] == ["FLIPPED"]

    # Fell through floor
    fell = detect_anomalies((1.0, 0.0, -2.5, 0.0, 0.0, 0.0), None)
    assert [k for k, _ in fell] == ["FELL_THROUGH"]

    # Sudden explosion jump
    jump = detect_anomalies((20.0, 0.0, 0.3, 0.0, 0.0, 0.0), (0.0, 0.0, 0.3, 0.0, 0.0, 0.0))
    assert [k for k, _ in jump] == ["EXPLOSION"]

    # NaN explosion
    nan_ev = detect_anomalies((float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0), None)
    assert [k for k, _ in nan_ev] == ["EXPLOSION"]


def test_watch_entity_auto_pause_capture_and_reset(tmp_path: Path):
    poses = iter(
        [
            (0.0, 0.0, 0.3, 0.0, 0.0, 0.0),  # safe
            (1.0, 0.0, 0.2, math.radians(95.0), 0.0, 0.0),  # flipped!
        ]
    )

    def fake_capture(state, out_path=None, **kwargs):
        p = Path(out_path)
        Image.new("RGB", (64, 48), color=(180, 40, 40)).save(p)
        return str(p)

    with (
        patch("gzcam.watch.get_live_entity_pose6", side_effect=lambda *a, **kw: next(poses)),
        patch("gzcam.watch.control_world", return_value=True) as mock_ctrl,
        patch("gzcam.watch.set_entity_pose", return_value=True) as mock_set,
        patch("gzcam.watch.move_camera") as mock_move,
        patch("gzcam.watch.capture", side_effect=fake_capture),
        patch("gzcam.watch.time.sleep"),
    ):
        report = watch_entity(
            {"partition": "p", "world_name": "demo"},
            "rover",
            GzcamConfig(settle_time=0.0),
            WatchConfig(
                interval=0.01,
                duration=10.0,
                auto_pause=True,
                auto_reset=True,
                stop_on_issue=True,
                capture_shots=True,
            ),
            out_dir=tmp_path / "watch_out",
        )

    assert not report.clean
    assert len(report.events) == 1
    ev = report.events[0]
    assert ev.kind == "FLIPPED"
    assert ev.action_taken == "paused+reset_upright+resumed"
    assert ev.screenshot and Path(ev.screenshot).is_file()
    assert report.report_path and Path(report.report_path).is_file()
    mock_move.assert_called_once()
    mock_set.assert_called_once()
    assert mock_ctrl.call_count == 2  # pause then resume


def test_cli_watch_and_mcp_tool(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("GZCAM_CACHE_DIR", str(tmp_path / "cache"))
    save_state({"partition": "p", "world_name": "demo"})

    with (
        patch("gzcam.watch.get_live_entity_pose6", return_value=(0.0, 0.0, -3.0, 0.0, 0.0, 0.0)),
        patch("gzcam.watch.control_world", return_value=True),
        patch("gzcam.watch.time.sleep"),
    ):
        rc = cli_main(
            [
                "watch",
                "rover",
                "--duration",
                "5",
                "--interval",
                "0.01",
                "--auto-pause",
                "--stop-on-issue",
                "--no-shots",
                "--out-dir",
                str(tmp_path / "cli_watch"),
                "--json",
            ]
        )
    assert rc == 1
    data = json.loads(capsys.readouterr().out)
    assert data["clean"] is False
    assert data["events"][0]["kind"] == "FELL_THROUGH"

    # Verify MCP exposes gzcam_watch
    listed = handle_request({"jsonrpc": "2.0", "id": 10, "method": "tools/list", "params": {}})
    assert listed is not None
    names = {t["name"] for t in listed["result"]["tools"]}
    assert "gzcam_watch" in names


def test_detect_anomalies_scales_jump_by_dt():
    assert (
        detect_anomalies(
            (12.0, 0.0, 0.3, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.3, 0.0, 0.0, 0.0),
            max_jump=5.0,
            dt=3.0,
        )
        == []
    )
    assert [
        k
        for k, _ in detect_anomalies(
            (16.0, 0.0, 0.3, 0.0, 0.0, 0.0),
            (0.0, 0.0, 0.3, 0.0, 0.0, 0.0),
            max_jump=5.0,
            dt=3.0,
        )
    ] == ["EXPLOSION"]


def test_watch_entity_paused_dedupe_nan_pose_and_resume_check(tmp_path: Path):
    flipped = (1.0, 0.0, 0.2, math.radians(95.0), 0.0, 0.0)
    poses = iter([flipped, flipped, (float("nan"), 0.0, 0.2, 0.0, 0.0, 0.0)])
    ticks = iter([0.0, 0.1, 1.0, 2.0, 99.0, 99.0])

    with (
        patch("gzcam.watch.get_live_entity_pose6", side_effect=lambda *a, **kw: next(poses)),
        patch("gzcam.watch.control_world", return_value=True),
        patch("gzcam.watch.time.monotonic", side_effect=lambda: next(ticks)),
        patch("gzcam.watch.time.sleep"),
        patch("gzcam.watch.get_shot_dir", return_value=tmp_path),
    ):
        report = watch_entity(
            {"partition": "p", "world_name": "demo"},
            "../bad/bot",
            GzcamConfig(settle_time=0.0),
            WatchConfig(
                interval=0.1,
                duration=10.0,
                stall_seconds=0.5,
                auto_pause=True,
                auto_reset=False,
                stop_on_issue=False,
                capture_shots=False,
            ),
        )
    assert [e.kind for e in report.events] == ["FLIPPED", "EXPLOSION"]
    assert report.events[1].pose[0] is None
    assert ".." not in Path(report.report_path).parent.name

    # Failed resume must not append 'resumed'
    poses2 = iter([(0.0, 0.0, 0.3, 0.0, 0.0, 0.0), flipped])
    with (
        patch("gzcam.watch.get_live_entity_pose6", side_effect=lambda *a, **kw: next(poses2)),
        patch("gzcam.watch.control_world", side_effect=[True, False]),
        patch("gzcam.watch.set_entity_pose", return_value=True),
        patch("gzcam.watch.time.sleep"),
    ):
        rep2 = watch_entity(
            {"partition": "p", "world_name": "demo"},
            "rover",
            GzcamConfig(settle_time=0.0),
            WatchConfig(
                interval=0.01,
                duration=5.0,
                auto_pause=True,
                auto_reset=True,
                stop_on_issue=True,
                capture_shots=False,
            ),
            out_dir=tmp_path / "resume_fail",
        )
    assert rep2.events[0].action_taken == "paused+reset_upright"
