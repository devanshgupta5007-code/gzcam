"""Lightweight stdio MCP (Model Context Protocol) server for gzcam and gzcheck.

Zero extra dependencies beyond the Python standard library and gzcam itself.
Run via: `gzcam-mcp`
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from gzcam import __version__
from gzcam.check import audit_sdf
from gzcam.cli import main as gzcam_cli_main
from gzcam.config import load_config, resolve_target
from gzcam.geometry import parse_sdf_entities

PROTOCOL_VERSION = "2024-11-05"

TOOLS: list[dict[str, Any]] = [
    {
        "name": "gzcheck_audit",
        "description": "Audit an SDF world statically for missing textures/meshes, Z-fighting, grounding errors, bad inertials, duplicate names, and wall clipping.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Path to .sdf file or configured profile name"},
                "strict_plugins": {"type": "boolean", "default": False},
            },
            "required": ["target"],
        },
    },
    {
        "name": "gzcam_list",
        "description": "List named entities and world (x, y, z) coordinates from an SDF file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string", "description": "Path to .sdf file or profile name"},
            },
            "required": ["target"],
        },
    },
    {
        "name": "gzcam_open",
        "description": "Start a persistent Gazebo session for an SDF world or profile.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target": {"type": "string"},
                "launcher": {"type": "string", "description": "Optional command wrapper prefix for gz"},
                "headless": {"type": "boolean", "default": False},
            },
            "required": ["target"],
        },
    },
    {
        "name": "gzcam_orbit",
        "description": "Capture a 4-angle (0/90/180/270 deg) 2x2 labeled contact sheet around an entity.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "dist": {"type": "number", "default": 2.8},
                "elev": {"type": "number", "default": 22.0},
                "zoff": {"type": "number", "default": 0.55},
                "out": {"type": "string"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "gzcam_look",
        "description": "Move the Gazebo camera to (x, y, z) looking at (tx, ty, tz) and capture a PNG.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
                "z": {"type": "number"},
                "tx": {"type": "number"},
                "ty": {"type": "number"},
                "tz": {"type": "number"},
                "out": {"type": "string"},
            },
            "required": ["x", "y", "z", "tx", "ty", "tz"],
        },
    },
    {
        "name": "gzcam_follow",
        "description": "Frame a live moving robot/entity by querying its current Gazebo pose.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "dist": {"type": "number", "default": 2.8},
                "yaw": {"type": "number", "default": 35.0},
                "elev": {"type": "number", "default": 22.0},
                "out": {"type": "string"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "gzcam_watch",
        "description": "Monitor a live Gazebo robot/model for flips, floor drops, physics explosions, or stalls, capturing incident screenshots and returning a JSON report.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "duration": {"type": "number", "default": 15.0},
                "interval": {"type": "number", "default": 1.0},
                "max_tilt": {"type": "number", "default": 60.0},
                "min_z": {"type": "number", "default": -0.5},
                "stall_sec": {"type": "number", "default": 0.0},
                "auto_pause": {"type": "boolean", "default": True},
                "auto_reset": {"type": "boolean", "default": False},
                "stop_on_issue": {"type": "boolean", "default": True},
            },
            "required": ["name"],
        },
    },
    {
        "name": "gzcam_point",
        "description": "Publish a ROS 2 PointStamped (/clicked_point) and optionally drop a visible 3D marker in Gazebo.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
                "z": {"type": "number", "default": 0.0},
                "frame": {"type": "string", "default": "map"},
                "topic": {"type": "string", "default": "/clicked_point"},
                "show": {"type": "boolean", "default": False},
                "label": {"type": "string"},
                "color": {"type": "string", "default": "red"},
            },
            "required": ["x", "y"],
        },
    },
    {
        "name": "gzcam_goal",
        "description": "Publish a 2D Goal Pose (PoseStamped) on /goal_pose and optionally mark it in Gazebo.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
                "yaw": {"type": "number", "default": 0.0},
                "frame": {"type": "string", "default": "map"},
                "show": {"type": "boolean", "default": False},
            },
            "required": ["x", "y"],
        },
    },
    {
        "name": "gzcam_pose",
        "description": "Publish a 2D Pose Estimate (PoseWithCovarianceStamped) on /initialpose.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
                "yaw": {"type": "number", "default": 0.0},
                "frame": {"type": "string", "default": "map"},
                "show": {"type": "boolean", "default": False},
            },
            "required": ["x", "y"],
        },
    },
    {
        "name": "gzcam_marker",
        "description": "Place a native 3D sphere/label marker (or clear all markers) directly in Gazebo via /marker.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "x": {"type": "number", "default": 0.0},
                "y": {"type": "number", "default": 0.0},
                "z": {"type": "number", "default": 0.0},
                "id": {"type": "integer", "default": 0},
                "color": {"type": "string", "default": "red"},
                "label": {"type": "string"},
                "clear": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "gzcam_close",
        "description": "Close the active persistent Gazebo session.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _run_cli_captured(argv: list[str]) -> tuple[int, str]:
    import io
    from contextlib import redirect_stderr, redirect_stdout

    buf = io.StringIO()
    with redirect_stdout(buf), redirect_stderr(buf):
        rc = gzcam_cli_main(argv)
    return rc, buf.getvalue().strip()


def dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """Execute a single MCP tool call and return an MCP content payload."""
    if name == "gzcheck_audit":
        cfg = load_config()
        sdf, _ = resolve_target(str(args["target"]), cfg)
        report = audit_sdf(
            sdf,
            custom_extents=cfg.extents or None,
            strict_plugins=bool(args.get("strict_plugins", False)),
        )
        return {
            "content": [{"type": "text", "text": json.dumps(report.to_dict(), indent=2)}],
            "isError": False,
        }

    if name == "gzcam_list":
        cfg = load_config()
        sdf, _ = resolve_target(str(args["target"]), cfg)
        ents = parse_sdf_entities(sdf)
        return {
            "content": [{"type": "text", "text": json.dumps(ents, indent=2)}],
            "isError": False,
        }

    argv: list[str]
    if name == "gzcam_open":
        argv = ["open", str(args["target"])]
        if args.get("launcher"):
            argv.extend(["--launcher", str(args["launcher"])])
        if args.get("headless"):
            argv.append("--headless")
    elif name == "gzcam_orbit":
        argv = [
            "orbit",
            str(args["name"]),
            "--dist",
            str(args.get("dist", 2.8)),
            "--elev",
            str(args.get("elev", 22.0)),
            "--zoff",
            str(args.get("zoff", 0.55)),
        ]
        if args.get("out"):
            argv.extend(["--out", str(args["out"])])
    elif name == "gzcam_look":
        argv = [
            "look",
            str(args["x"]),
            str(args["y"]),
            str(args["z"]),
            "--at",
            str(args["tx"]),
            str(args["ty"]),
            str(args["tz"]),
        ]
        if args.get("out"):
            argv.extend(["--out", str(args["out"])])
    elif name == "gzcam_follow":
        argv = [
            "follow",
            str(args["name"]),
            "--dist",
            str(args.get("dist", 2.8)),
            "--yaw",
            str(args.get("yaw", 35.0)),
            "--elev",
            str(args.get("elev", 22.0)),
        ]
        if args.get("out"):
            argv.extend(["--out", str(args["out"])])
    elif name == "gzcam_watch":
        argv = [
            "watch",
            str(args["name"]),
            "--duration",
            str(args.get("duration", 15.0)),
            "--interval",
            str(args.get("interval", 1.0)),
            "--max-tilt",
            str(args.get("max_tilt", 60.0)),
            "--min-z",
            str(args.get("min_z", -0.5)),
            "--stall-sec",
            str(args.get("stall_sec", 0.0)),
            "--json",
        ]
        if args.get("auto_pause", True):
            argv.append("--auto-pause")
        if args.get("auto_reset", False):
            argv.append("--auto-reset")
        if args.get("stop_on_issue", True):
            argv.append("--stop-on-issue")
    elif name == "gzcam_point":
        argv = [
            "point",
            str(args["x"]),
            str(args["y"]),
            str(args.get("z", 0.0)),
            "--frame",
            str(args.get("frame", "map")),
            "--topic",
            str(args.get("topic", "/clicked_point")),
        ]
        if args.get("show"):
            argv.append("--show")
        if args.get("label"):
            argv.extend(["--label", str(args["label"])])
        if args.get("color"):
            argv.extend(["--color", str(args["color"])])
    elif name == "gzcam_goal":
        argv = [
            "goal",
            str(args["x"]),
            str(args["y"]),
            "--yaw",
            str(args.get("yaw", 0.0)),
            "--frame",
            str(args.get("frame", "map")),
        ]
        if args.get("show"):
            argv.append("--show")
    elif name == "gzcam_pose":
        argv = [
            "pose",
            str(args["x"]),
            str(args["y"]),
            "--yaw",
            str(args.get("yaw", 0.0)),
            "--frame",
            str(args.get("frame", "map")),
        ]
        if args.get("show"):
            argv.append("--show")
    elif name == "gzcam_marker":
        argv = ["marker", str(args.get("x", 0.0)), str(args.get("y", 0.0)), str(args.get("z", 0.0))]
        if "id" in args:
            argv.extend(["--id", str(args["id"])])
        if args.get("color"):
            argv.extend(["--color", str(args["color"])])
        if args.get("label"):
            argv.extend(["--label", str(args["label"])])
        if args.get("clear"):
            argv.append("--clear")
    elif name == "gzcam_close":
        argv = ["close"]
    else:
        return {
            "content": [{"type": "text", "text": f"Unknown tool: {name}"}],
            "isError": True,
        }

    rc, out = _run_cli_captured(argv)
    return {
        "content": [{"type": "text", "text": out or ("OK" if rc == 0 else f"Exit {rc}")}],
        "isError": rc != 0,
    }


def handle_request(msg: dict[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 request and return a response dict (or None for notifications)."""
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    if method == "notifications/initialized":
        return None
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "gzcam-mcp", "version": __version__},
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
    if method == "tools/call":
        try:
            result = dispatch_tool(str(params.get("name", "")), params.get("arguments") or {})
        except Exception as exc:  # noqa: BLE001
            result = {"content": [{"type": "text", "text": str(exc)}], "isError": True}
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gzcam-mcp", description="Stdio MCP server for gzcam/gzcheck")
    ap.add_argument("--version", action="version", version=f"gzcam-mcp {__version__}")
    ap.parse_args(argv)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        resp = handle_request(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
