# gzcam

Portable interactive Gazebo camera CLI (`gzcam`), static SDF world geometry auditor (`gzcheck`), and stdio MCP server (`gzcam-mcp`) for ROS 2 and Gazebo Sim.

Built for inspecting Gazebo worlds and URDF/Xacro models from the terminal, scripting repeatable multi-angle contact sheets and turntables, catching SDF bugs in CI, and giving AI coding agents eyes into Gazebo.

Sister project for RViz2 + ROS 2: [rvizcam](https://github.com/devanshgupta5007-code/rvizcam).

![gzcam 4-angle orbit contact sheet](docs/orbit_demo.png)

*Example 4-angle `gzcam orbit` contact sheet captured via Gazebo's built-in `/gui/screenshot` service.*

## Features

### `gzcam` — Interactive Gazebo Camera CLI
- **Persistent session**: Open any `.sdf` world (or named profile from `~/.config/gzcam/config.toml`) once and run fast camera commands without restarting Gazebo.
- **Full command set**:
  - Session & navigation: `open`, `close`, `status`, `list`, `reload`
  - Camera shots: `look`, `entity`, `orbit` (2x2 labeled contact sheet), `top`, `shot`, `spin` (360-deg GIF/MP4 turntable)
  - Live robotics & physics control: `follow` (tracks moving robots via `gz model`), `watch` (live anomaly detector for flips, floor drops, explosions, or stalls with auto-screenshot, `--auto-pause`, and `--auto-reset`), `pause`, `play`, `step`
  - Place & publish points/goals/poses/markers: `marker` (native Gazebo 3D sphere/text markers via `/marker`, or `--clear`), `point` (ROS 2 `PointStamped` on `/clicked_point` + optional `--show` Gazebo marker), `goal` (`PoseStamped` on `/goal_pose`), `pose` (`PoseWithCovarianceStamped` on `/initialpose`)
  - Model inspection & regression: `preview` (`.urdf` / `.urdf.xacro` / model `.sdf`), `batch` (TOML/JSON viewpoint manifests), `diff` (3-panel `BEFORE | AFTER | DIFF HEATMAP`)
- **Headless Docker/CI mode (`open --headless`)**: Launches `gz sim -s -r` with an injected camera sensor topic (`/gzcam/image`) so you can capture views without a display server.
- **Portable launcher**: Calls `gz` directly by default, or wraps it via `--launcher` / `GZCAM_LAUNCHER` for Docker, Distrobox, or ROS 2 scripts.
- **Pluggable screenshot backends**: Prefers Gazebo's built-in `/gui/screenshot` service (`gz`), with automatic fallbacks to `hypruse` (Hyprland), `grim` (Wayland), and `scrot` + `xdotool` (X11 / Ubuntu GNOME).

### `gzcheck` — Static SDF World Auditor
- **Missing assets**: Validates `<albedo_map>`, `<normal_map>`, `<roughness_map>`, `<metalness_map>`, `<emissive_map>`, `<heightmap><uri>`, and `<mesh><uri>` paths.
- **Physics & naming sanity**: Flags zero/negative mass, non-positive-definite `<inertial>` tensors (Sylvester's criterion + triangle inequality), duplicate entity names, and (with `--strict-plugins`) missing core `gz-sim` plugins.
- **Geometry & grounding**: Detects coplanar Z-fighting between walls and floor slabs, floating/sunk models against slabs or `<heightmap>` terrain, and bounding-box wall/obstacle clipping parsed directly from SDF `<box>`, `<cylinder>`, and `<sphere>` primitives.
- **CI ready**: Returns exit code `1` when issues are found and supports `--json` output.

### `gzcam-mcp` & Agent Skill
- Zero-extra-dependency stdio MCP server (`gzcam-mcp`) exposing `gzcheck_audit`, `gzcam_list`, `gzcam_open`, `gzcam_look`, `gzcam_orbit`, `gzcam_follow`, `gzcam_watch`, `gzcam_point`, `gzcam_goal`, `gzcam_pose`, `gzcam_marker`, and `gzcam_close`.
- Drop-in agent skill at [`skill/SKILL.md`](skill/SKILL.md).

## Installation

Requires Python 3.10+ and `uv` (or `pip`).

```bash
uv tool install git+https://github.com/devanshgupta5007-code/gzcam
# Or for local editable development:
uv tool install --editable .
```

## Quick Start

### 1. Try `gzcheck` on the bundled example worlds (no Gazebo required)

```bash
gzcheck examples/demo_world.sdf
gzcheck examples/buggy_world.sdf
gzcheck examples/buggy_world.sdf --json
```

### 2. Inspect a world interactively with `gzcam`

```bash
# Open any SDF world directly with `gz` (or pass --headless for Docker/CI)
gzcam open examples/demo_world.sdf

# Or through a container / ROS 2 wrapper
gzcam open /path/to/world.sdf --launcher "distrobox enter ros2-humble --"

# List named entities and coordinates
gzcam list

# Move camera to (4, -3, 2.5) looking at (0, 0, 0.8)
gzcam look 4 -3 2.5 --at 0 0 0.8 --out view.png

# 4-angle (0 / 90 / 180 / 270 deg) 2x2 labeled contact sheet
gzcam orbit target_crate --dist 2.8 --elev 24 --out orbit.png

# 360-degree animated turntable GIF (or .mp4 with ffmpeg)
gzcam spin target_crate --steps 16 --fps 8 --out turntable.gif

# Track a moving robot in real time, or step physics
gzcam follow rover --dist 2.5 --out rover.png
gzcam pause && gzcam step 50 && gzcam play

# Watch a live run for flips, floor drops, physics explosions, or stalls
gzcam watch rover --duration 60 --auto-pause --auto-reset --out-dir watch_logs/

# Preview any URDF or Xacro robot in one command
gzcam preview robot.urdf.xacro --out robot_orbit.png

# Batch viewpoints & before/after visual diff
gzcam batch examples/views.toml --out-dir shots/
gzcam diff before.png after.png --out diff.png

# Reload after editing the SDF and restore the last camera pose
gzcam reload

# Place native 3D markers in Gazebo and publish ROS 2 points, goals, and poses
gzcam marker 2.5 -1.0 0.5 --color cyan --label "WP1"
gzcam point 2.5 -1.0 0.0 --frame map --show --label "WP1"
gzcam goal 4.0 1.5 --yaw 90 --frame map --show
gzcam pose 0.0 0.0 --yaw 0 --frame map
gzcam marker --clear

# Close cleanly
gzcam close
```

## GitHub Actions CI Example

```yaml
- name: Audit Gazebo SDF worlds
  run: |
    uvx --from git+https://github.com/devanshgupta5007-code/gzcam gzcheck worlds/my_world.sdf
```

## Configuration (`~/.config/gzcam/config.toml`)

```toml
# Optional default launcher prefix (can also be set via GZCAM_LAUNCHER)
launcher = ""

# Screenshot backend: auto | gz | hypruse | grim | scrot
backend = "auto"

# Crop Gazebo's right plugin sidebar on window-capture backends
crop_sidebar = true

# Wait time (seconds) after moving the camera before capturing
settle_time = 0.75

[profiles.warehouse]
sdf = "/path/to/warehouse.sdf"
# Optional per-profile launcher, working directory, or custom command:
# launcher = "/path/to/enter_ros2.sh"
# cwd = "/path/to/workspace"

[extents]
# Optional half-extents [hx, hy, hz] in meters for mesh-only <include> models in gzcheck
"MyCustomMesh" = [0.6, 0.4, 0.5]
```

## License

MIT — see [LICENSE](LICENSE).
