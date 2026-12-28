"""Unit tests for v0.2 features: gzcheck extensions, diff, spin, batch, follow, headless, urdf, MCP."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from gzcam.check import audit_sdf
from gzcam.cli import main as cli_main
from gzcam.mcp_server import handle_request
from gzcam.session import (
    HEADLESS_SENSOR_MODEL,
    capture_headless_frame,
    control_world,
    get_live_entity_pose,
    inject_headless_camera,
    save_state,
)
from gzcam.urdf import build_preview_world
from gzcam.visual import load_batch_spec, render_diff, stitch_turntable

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_example_demo_and_buggy_worlds():
    clean = audit_sdf(REPO_ROOT / "examples" / "demo_world.sdf")
    assert clean.issue_count == 0

    strict = audit_sdf(REPO_ROOT / "examples" / "demo_world.sdf", strict_plugins=True)
    assert any(i.kind == "MISSING_PLUGIN" for i in strict.issues)

    buggy = audit_sdf(REPO_ROOT / "examples" / "buggy_world.sdf")
    kinds = {i.kind for i in buggy.issues}
    assert "MISSING_TEX" in kinds
    assert "MISSING_MESH" in kinds
    assert "BAD_INERTIA" in kinds
    assert "DUPLICATE_NAME" in kinds
    assert "Z_FIGHT" in kinds
    assert "GROUNDING" in kinds
    assert "WALL_CLIP" in kinds


def test_render_diff_and_cli_diff(tmp_path: Path, capsys):
    a = tmp_path / "before.png"
    b = tmp_path / "after.png"
    out = tmp_path / "diff.png"
    Image.new("RGB", (120, 80), color=(50, 50, 50)).save(a)
    Image.new("RGB", (120, 80), color=(50, 50, 50)).save(b)

    same = render_diff(a, b, out)
    assert same["mean_abs_diff"] == 0.0
    assert same["changed_pct"] == 0.0
    with Image.open(out) as im:
        assert im.size == (360, 80)

    # Modify after image and run via CLI
    Image.new("RGB", (120, 80), color=(200, 50, 50)).save(b)
    rc = cli_main(["diff", str(a), str(b), "--out", str(out)])
    assert rc == 0
    metrics = json.loads(capsys.readouterr().out)
    assert metrics["mean_abs_diff"] > 40.0
    assert metrics["changed_pct"] == 100.0


def test_stitch_turntable_gif(tmp_path: Path):
    frames = []
    for i in range(4):
        p = tmp_path / f"f{i}.png"
        Image.new("RGB", (160, 100), color=(40 * i, 100, 150)).save(p)
        frames.append(p)
    out_gif = tmp_path / "spin.gif"
    stitch_turntable(frames, out_gif, fps=8, width=160)
    assert out_gif.is_file()
    with Image.open(out_gif) as im:
        assert getattr(im, "n_frames", 1) == 4


def test_batch_spec_and_cli_batch(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GZCAM_CACHE_DIR", str(tmp_path / "cache"))
    views = load_batch_spec(REPO_ROOT / "examples" / "views.toml")
    assert len(views) == 3

    save_state({"sdf": str(REPO_ROOT / "examples" / "demo_world.sdf"), "partition": "p"})

    def fake_capture(state, out_path=None, **kwargs):
        p = Path(out_path)
        Image.new("RGB", (64, 48), color=(30, 60, 90)).save(p)
        return str(p)

    out_dir = tmp_path / "batch_out"
    with (
        patch("gzcam.cli.move_camera") as mock_move,
        patch("gzcam.cli.capture", side_effect=fake_capture),
    ):
        rc = cli_main(["batch", str(REPO_ROOT / "examples" / "views.toml"), "--out-dir", str(out_dir)])

    assert rc == 0
    assert mock_move.call_count == 3
    assert (out_dir / "overview.png").is_file()
    assert (out_dir / "crate_front.png").is_file()
    assert (out_dir / "top_down.png").is_file()


def test_live_follow_and_world_control(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GZCAM_CACHE_DIR", str(tmp_path / "cache"))
    st = {"sdf": str(REPO_ROOT / "examples" / "demo_world.sdf"), "world_name": "gzcam_demo", "partition": "p"}
    save_state(st)

    with patch("gzcam.session.subprocess.check_output", return_value="Model: [rover]\n  - XYZ: [1.5 -2.25 0.3]\n"):
        pos = get_live_entity_pose(st, "rover")
    assert pos == (1.5, -2.25, 0.3)

    class _OkProc:
        returncode = 0
        stdout = "data: true\n"

    with patch("gzcam.session.subprocess.run", return_value=_OkProc()):
        assert control_world(st, pause=True) is True
        assert control_world(st, pause=True, step=5) is True


def test_headless_camera_injection_and_topic_decode(tmp_path: Path):
    injected = inject_headless_camera(
        REPO_ROOT / "examples" / "demo_world.sdf",
        tmp_path / "headless.sdf",
    )
    root = ET.parse(injected).getroot()
    names = [m.attrib.get("name") for m in root.findall("world/model")]
    assert HEADLESS_SENSOR_MODEL in names

    # 2x2 RGB image (12 bytes: red, green, blue, white)
    payload = b'width: 2\nheight: 2\ndata: "\\377\\000\\000\\000\\377\\000\\000\\000\\377\\377\\377\\377"\n'

    class _TopicProc:
        returncode = 0
        stdout = payload

    out_png = tmp_path / "headless_shot.png"
    with patch("gzcam.session.subprocess.run", return_value=_TopicProc()):
        capture_headless_frame({"partition": "p"}, out_png)

    with Image.open(out_png) as im:
        assert im.size == (2, 2)
        assert im.getpixel((0, 0)) == (255, 0, 0)
        assert im.getpixel((1, 0)) == (0, 255, 0)


def test_build_preview_world_for_urdf(tmp_path: Path):
    urdf = tmp_path / "bot.urdf"
    urdf.write_text("<robot name='bot'/>", encoding="utf-8")

    class _SdfProc:
        returncode = 0
        stdout = "<sdf version='1.9'><model name='bot'><link name='base'/></model></sdf>"
        stderr = ""

    with patch("gzcam.urdf.subprocess.run", return_value=_SdfProc()):
        world_sdf, model_name = build_preview_world(urdf, tmp_path / "out")

    assert model_name == "bot"
    assert world_sdf.is_file()
    assert "<world name=\"gzcam_preview\">" in world_sdf.read_text(encoding="utf-8")


def test_mcp_server_protocol():
    init = handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init is not None
    assert init["result"]["serverInfo"]["name"] == "gzcam-mcp"

    listed = handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert listed is not None
    tool_names = {t["name"] for t in listed["result"]["tools"]}
    assert {"gzcheck_audit", "gzcam_open", "gzcam_orbit", "gzcam_follow", "gzcam_close"} <= tool_names

    called = handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "gzcheck_audit",
                "arguments": {"target": str(REPO_ROOT / "examples" / "demo_world.sdf")},
            },
        }
    )
    assert called is not None
    assert called["result"]["isError"] is False
    report = json.loads(called["result"]["content"][0]["text"])
    assert report["issue_count"] == 0


def test_headless_plugin_injection_and_multiformat_pb_decode(tmp_path: Path):
    import struct

    injected = inject_headless_camera(
        REPO_ROOT / "examples" / "demo_world.sdf",
        tmp_path / "h.sdf",
        width=320,
        height=240,
        fov=1.2,
    )
    root = ET.parse(injected).getroot()
    plugins = [p.attrib.get("filename", "") for p in root.findall("world/plugin")]
    assert "gz-sim-sensors-system" in plugins
    assert root.findtext(".//image/width") == "320"
    assert root.findtext(".//image/height") == "240"
    assert root.findtext(".//horizontal_fov") == "1.2"

    # Multi-line string literal with hex escape + RGBA_INT8
    rgba_payload = b'width: 2\nheight: 1\npixel_format_type: RGBA_INT8\ndata: "\\xff\\x00\\x00\\xff"\n      "\\x00\\xff\\x00\\x80"\n'

    class _Proc:
        def __init__(self, stdout: bytes):
            self.returncode = 0
            self.stdout = stdout

    out_rgba = tmp_path / "rgba.png"
    with patch("gzcam.session.subprocess.run", return_value=_Proc(rgba_payload)):
        capture_headless_frame({}, out_rgba)
    with Image.open(out_rgba) as im:
        assert im.mode == "RGBA" and im.getpixel((1, 0)) == (0, 255, 0, 128)

    # R_FLOAT32 depth normalization
    depth_bytes = struct.pack("<2f", 1.0, 5.0)
    esc = "".join(f"\\x{b:02x}" for b in depth_bytes).encode("ascii")
    depth_payload = b'width: 2\nheight: 1\npixel_format_type: R_FLOAT32\ndata: "' + esc + b'"\n'
    out_depth = tmp_path / "depth.png"
    with patch("gzcam.session.subprocess.run", return_value=_Proc(depth_payload)):
        capture_headless_frame({}, out_depth)
    with Image.open(out_depth) as im:
        assert im.mode == "L" and im.getpixel((0, 0)) == 0 and im.getpixel((1, 0)) == 255


def test_move_camera_failure_preserves_state_and_close_session_headless(tmp_path: Path, monkeypatch):
    import pytest

    from gzcam.session import close_session, move_camera, open_session

    monkeypatch.setenv("GZCAM_CACHE_DIR", str(tmp_path / "cache"))
    st = {"partition": "p1", "last_cam": [1, 2, 3], "last_tgt": [0, 0, 0]}

    class _FalseProc:
        returncode = 0
        stdout = "data: false\n"
        stderr = ""

    with (
        patch("gzcam.session.subprocess.run", return_value=_FalseProc()),
        pytest.raises(RuntimeError),
    ):
        move_camera(st, (9, 9, 9), (0, 0, 0), settle_time=0.0)
    assert st["last_cam"] == [1, 2, 3]

    # open_session restores workspace when Gazebo exits early
    class _DeadProc:
        pid = 999999
        returncode = 2

        def poll(self):
            return 2

    from gzcam.config import GzcamConfig

    with (
        patch("gzcam.session.close_session"),
        patch("gzcam.session.switch_workspace", return_value="1"),
        patch("gzcam.session.restore_workspace") as mock_restore,
        patch("gzcam.session.subprocess.Popen", return_value=_DeadProc()),
        pytest.raises(RuntimeError),
    ):
        open_session(str(REPO_ROOT / "examples" / "demo_world.sdf"), GzcamConfig(), ws=2)
    mock_restore.assert_called_once_with("1")

    # close_session runs scoped pkill for headless launcher sessions
    save_state(
        {
            "pid": None,
            "headless": True,
            "launcher": ["docker", "exec", "c"],
            "launch_sdf": "/tmp/headless_demo.sdf",
            "partition": "p1",
        }
    )
    with patch("gzcam.session.subprocess.run") as mock_run:
        assert close_session(quiet=True) is True
    assert "gz sim.*" in mock_run.call_args.args[0][-1]


def test_urdf_xacro_preamble_and_ffmpeg_error(tmp_path: Path):
    import subprocess

    import pytest

    xacro = tmp_path / "bot.urdf.xacro"
    xacro.write_text("<robot name='bot'/>", encoding="utf-8")

    class _Proc:
        def __init__(self, out: str):
            self.returncode = 0
            self.stdout = out
            self.stderr = ""

    with (
        patch("gzcam.urdf.shutil.which", return_value="/usr/bin/xacro"),
        patch(
            "gzcam.urdf.subprocess.run",
            side_effect=[
                _Proc("<robot name='bot'/>"),
                _Proc("Warning: banner\n<sdf version='1.9'><model name='a/b'><link name='l'/></model></sdf>"),
            ],
        ) as mock_run,
    ):
        world_sdf, mname = build_preview_world(xacro, tmp_path / "out")
    assert (tmp_path / "out" / "bot.urdf").is_file()
    assert mname == "a/b" and "/" not in world_sdf.name.replace("out/", "")
    assert mock_run.call_args.kwargs["timeout"] == 30.0

    # ffmpeg quotes single quote & raises stderr on failure
    f0 = tmp_path / "it's.png"
    Image.new("RGB", (16, 16), color=(1, 2, 3)).save(f0)
    with (
        patch("gzcam.visual.shutil.which", return_value="/usr/bin/ffmpeg"),
        patch(
            "gzcam.visual.subprocess.run",
            side_effect=subprocess.CalledProcessError(1, "ffmpeg", stderr="bad codec"),
        ),
        pytest.raises(RuntimeError, match="bad codec"),
    ):
        stitch_turntable([f0], tmp_path / "out.mp4")


def test_mcp_ping_watch_systemexit_image_and_parse_error(tmp_path: Path, monkeypatch, capsys):
    import io

    from gzcam.mcp_server import main as mcp_main
    from gzcam.watch import WatchEvent, WatchReport

    assert handle_request({"jsonrpc": "2.0", "id": 9, "method": "ping"}) == {
        "jsonrpc": "2.0",
        "id": 9,
        "result": {},
    }

    # Invalid JSON -> -32700
    monkeypatch.setattr("sys.stdin", io.StringIO("{bad json\n"))
    assert mcp_main([]) == 0
    err = json.loads(capsys.readouterr().out)
    assert err["error"]["code"] == -32700

    # SystemExit in CLI converted to isError=True
    with patch("gzcam.mcp_server.gzcam_cli_main", side_effect=SystemExit("missing")):
        res = handle_request(
            {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "gzcam_shot", "arguments": {}}}
        )
    assert res["result"]["isError"] is True
    assert "missing" in res["result"]["content"][0]["text"]

    # gzcam_watch returns isError=False even with anomaly events
    fake_report = WatchReport(
        entity="r",
        duration_s=1.0,
        samples=1,
        events=[WatchEvent(0.0, "FLIPPED", "tilted", [0, 0, 0, 1.5, 0, 0])],
    )
    with patch("gzcam.mcp_server.watch_entity", return_value=fake_report):
        wres = handle_request(
            {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "gzcam_watch", "arguments": {"name": "r"}}}
        )
    assert wres["result"]["isError"] is False
    assert json.loads(wres["result"]["content"][0]["text"])["clean"] is False

    # return_image appends base64 PNG block
    png = tmp_path / "shot.png"
    Image.new("RGB", (8, 8), color=(10, 20, 30)).save(png)
    with patch("gzcam.mcp_server._run_cli_captured", return_value=(0, str(png))):
        ires = handle_request(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "gzcam_shot", "arguments": {"return_image": True}},
            }
        )
    assert ires["result"]["content"][1]["type"] == "image"
    assert ires["result"]["content"][1]["mimeType"] == "image/png"

    listed = handle_request({"jsonrpc": "2.0", "id": 7, "method": "tools/list"})
    names = {t["name"] for t in listed["result"]["tools"]}
    assert {
        "gzcam_shot",
        "gzcam_top",
        "gzcam_diff",
        "gzcam_reload",
        "gzcam_status",
        "gzcam_pause",
        "gzcam_play",
        "gzcam_step",
    } <= names
