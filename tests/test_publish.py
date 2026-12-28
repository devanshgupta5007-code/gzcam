"""Unit tests for gzcam.publish (Gazebo /marker + ROS 2 point, goal, initialpose, CLI, MCP)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import patch

import pytest

from gzcam.cli import main as cli_main
from gzcam.mcp_server import handle_request
from gzcam.publish import (
    build_goal_msg,
    build_gz_marker_req,
    build_initial_pose_msg,
    build_point_msg,
    parse_color,
    publish_point,
    yaw_deg_to_quat,
)


def test_color_yaw_and_gz_marker_req():
    assert parse_color("green") == (0.18, 0.85, 0.30)
    assert parse_color("0.1, 0.5, 0.9") == pytest.approx((0.1, 0.5, 0.9))
    with pytest.raises(ValueError):
        parse_color("invalid")

    qz, qw = yaw_deg_to_quat(90.0)
    assert qz == pytest.approx(math.sin(math.pi / 4.0))
    assert qw == pytest.approx(math.cos(math.pi / 4.0))

    sphere_req = build_gz_marker_req(1.0, 2.0, 0.5, marker_id=3, color="red")
    assert "type: SPHERE" in sphere_req
    assert "id: 3" in sphere_req

    text_req = build_gz_marker_req(1.0, 2.0, 0.5, label="WP1", color="cyan")
    assert "type: TEXT" in text_req
    assert 'text: "WP1"' in text_req

    clear_req = build_gz_marker_req(0.0, 0.0, 0.0, clear=True)
    assert "DELETE_ALL" in clear_req


def test_ros2_message_builders():
    pt = build_point_msg(1.5, -2.0, 0.25, "map")
    assert pt["point"] == {"x": 1.5, "y": -2.0, "z": 0.25}

    goal = build_goal_msg(3.0, 4.0, 0.0, 180.0, "map")
    assert goal["pose"]["orientation"]["z"] == pytest.approx(1.0, abs=1e-5)

    init = build_initial_pose_msg(0.0, 0.0, 0.0, "map")
    assert len(init["pose"]["covariance"]) == 36


def test_publish_point_with_gazebo_marker():
    pub_calls = []
    marker_reqs = []

    with (
        patch("gzcam.publish.ros2_topic_pub", side_effect=lambda *a, **kw: pub_calls.append(a)),
        patch("gzcam.publish.send_gz_marker", side_effect=lambda st, req, **kw: (marker_reqs.append(req) or True)),
    ):
        res = publish_point(
            {"partition": "p"},
            2.0,
            3.0,
            0.5,
            frame="map",
            show_marker=True,
            label="WP1",
            color="cyan",
        )

    assert res["topic"] == "/clicked_point"
    assert len(pub_calls) == 1
    assert len(marker_reqs) == 2  # sphere + text label
    assert "type: SPHERE" in marker_reqs[0]
    assert 'text: "WP1"' in marker_reqs[1]


def test_cli_point_goal_pose_marker_and_mcp(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.setenv("GZCAM_CACHE_DIR", str(tmp_path / "cache"))

    with (
        patch("gzcam.publish.ros2_topic_pub", return_value=[]),
        patch("gzcam.publish.send_gz_marker", return_value=True),
    ):
        assert cli_main(["point", "1.0", "2.0", "0.5", "--frame", "map", "--show"]) == 0
        assert json.loads(capsys.readouterr().out)["point"] == [1.0, 2.0, 0.5]

        assert cli_main(["goal", "4.0", "-1.0", "--yaw", "90", "--show"]) == 0
        assert json.loads(capsys.readouterr().out)["topic"] == "/goal_pose"

        assert cli_main(["pose", "0.0", "0.0", "--yaw", "45"]) == 0
        assert json.loads(capsys.readouterr().out)["topic"] == "/initialpose"

        assert cli_main(["marker", "--clear"]) == 0
        assert json.loads(capsys.readouterr().out)["action"] == "DELETE_ALL"

        listed = handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}})
        assert listed is not None
        names = {t["name"] for t in listed["result"]["tools"]}
        assert {"gzcam_point", "gzcam_goal", "gzcam_pose", "gzcam_marker"} <= names

        called = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "gzcam_marker", "arguments": {"x": 1.0, "y": 2.0, "label": "T1"}},
            }
        )
        assert called is not None and called["result"]["isError"] is False


def test_marker_escaping_types_delete_and_errors():
    import subprocess

    from gzcam.publish import publish_goal, publish_marker, ros2_topic_pub, send_gz_marker

    req = build_gz_marker_req(0, 0, 0, ns='a\\"b\nc', label='L\r"1\\')
    assert 'ns: "a\\\\\\"b\\nc"' in req
    assert 'text: "L\\r\\"1\\\\"' in req

    arrow = build_gz_marker_req(1, 2, 0, marker_type="arrow", yaw_deg=90.0)
    assert "type: ARROW" in arrow and "orientation:" in arrow

    strip = build_gz_marker_req(0, 0, 0, marker_type="line_strip", points=[(0, 0, 0), (1, 2, 3)])
    assert "type: LINE_STRIP" in strip and "x: 1.0000" in strip

    del_req = build_gz_marker_req(0, 0, 0, delete_id=7)
    assert "DELETE_MARKER" in del_req and "id: 7" in del_req

    # label_ok combines into ok
    with patch("gzcam.publish.send_gz_marker", side_effect=[True, False]):
        res = publish_marker({}, 0, 0, 0, label="X")
    assert res["ok"] is False

    # publish_goal sends ARROW marker
    reqs = []
    with (
        patch("gzcam.publish.ros2_topic_pub", return_value=[]),
        patch("gzcam.publish.send_gz_marker", side_effect=lambda st, r, **kw: (reqs.append(r) or True)),
    ):
        publish_goal({}, 1, 2, yaw_deg=45, show_marker=True)
    assert "type: ARROW" in reqs[0]

    with patch("gzcam.publish.subprocess.run", side_effect=subprocess.TimeoutExpired("gz", 8)):
        assert send_gz_marker({}, arrow) is False
    with (
        patch("gzcam.publish.subprocess.run", side_effect=OSError("no ros2")),
        pytest.raises(RuntimeError),
    ):
        ros2_topic_pub("/t", "std_msgs/msg/Empty", {})
