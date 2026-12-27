# gzcam

Portable interactive Gazebo camera CLI (`gzcam`) and static SDF world geometry auditor (`gzcheck`).

Built for inspecting Gazebo Sim worlds from the terminal, scripting repeatable multi-angle contact sheets, and catching SDF geometry bugs before launching a full robotics stack.

![gzcam 4-angle orbit contact sheet](docs/orbit_demo.png)

*Example 4-angle `gzcam orbit` contact sheet captured via Gazebo's built-in `/gui/screenshot` service.*

## Features

### `gzcam` — Interactive Gazebo Camera CLI
- **Persistent session**: Open any `.sdf` world (or named profile from `~/.config/gzcam/config.toml`) once and fire fast camera commands without restarting Gazebo.
- **Full command set**: `open`, `close`, `status`, `list`, `look`, `entity`, `orbit` (2x2 labeled contact sheet), `top`, `shot`, and `reload`.
- **Portable launcher**: Invokes `gz` directly by default, or wraps it via `--launcher` / `GZCAM_LAUNCHER` for Docker, Distrobox, or ROS 2 environment scripts.
- **Pluggable screenshot backends**: Prefers Gazebo's built-in `/gui/screenshot` service (`gz`), with automatic fallbacks to `hypruse` (Hyprland), `grim` (Wayland), and `scrot` + `xdotool` (X11 / Ubuntu GNOME).

### `gzcheck` — Static SDF World Auditor
- **Missing textures**: Verifies `<albedo_map>`, `<normal_map>`, `<roughness_map>`, `<metalness_map>`, `<emissive_map>`, and `<heightmap><uri>` paths.
- **Coplanar Z-fighting**: Flags walls or overlapping floor slabs with flush top faces within 1.5 cm.
- **Grounding checks**: Detects floating or sunk models against floor slabs or `<heightmap>` terrain (both inline and inside included models).
- **Bounding-box clipping**: Parses `<box>`, `<cylinder>`, and `<sphere>` geometry extents directly from SDF, with optional custom overrides via `--extents` or `config.toml`.

## Installation

Requires Python 3.10+ and `uv` (or `pip`).

```bash
uv tool install .
# Or for local editable development:
uv tool install --editable .
```

## Quick Start

### Audit an SDF world statically

```bash
gzcheck /path/to/world.sdf
gzcheck /path/to/world.sdf --json
```

### Inspect a world interactively with `gzcam`

```bash
# Open any SDF world directly with `gz`
gzcam open /path/to/world.sdf

# Or through a container / ROS 2 launcher wrapper
gzcam open /path/to/world.sdf --launcher "distrobox enter ros2-humble --"

# List named entities and coordinates in the world
gzcam list

# Move camera to (4, -3, 2.5) looking at (0, 0, 0.8)
gzcam look 4 -3 2.5 --at 0 0 0.8 --out view.png

# Frame an entity by name or unique substring
gzcam entity chair_1 --dist 2.8 --yaw 35 --elev 22 --out chair.png

# Capture a 4-angle (0 / 90 / 180 / 270 deg) 2x2 labeled contact sheet
gzcam orbit chair_1 --dist 3.0 --elev 24 --out orbit.png

# Top-down overview at (0, 0) from height 14 m
gzcam top 0 0 --h 14 --out top.png

# Reload after editing the SDF and restore the last camera pose
gzcam reload

# Close the session cleanly
gzcam close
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
