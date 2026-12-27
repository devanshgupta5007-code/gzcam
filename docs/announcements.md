# Community Announcement Drafts for `gzcam`

Ready-to-post drafts for ROS Discourse, Gazebo Community, and Reddit (`r/ROS`, `r/robotics`).
Attach `docs/orbit_demo.png` (and optionally a `gzcam spin` GIF) when posting.

---

## 1. ROS Discourse (`discourse.ros.org` — Category: General / Simulation)

**Title:** `gzcam` + `gzcheck`: Terminal camera CLI, URDF/SDF visual inspector, and static SDF linter for Gazebo Sim

Hi everyone,

I built two small open-source CLI tools while iterating on multi-story SAR worlds and mobile robots in ROS 2 + Gazebo Sim, and just packaged them cleanly as **`gzcam`**:

https://github.com/devanshgupta5007-code/gzcam

### Why I built it
Debugging Gazebo worlds and robot spawns usually meant manually orbiting the GUI after every edit, or launching a full ROS 2 stack only to discover a floating prop, a wall clip, a missing texture, or a broken inertia tensor.

### What's included
1. **`gzcheck` (static SDF auditor, runs in milliseconds, no GUI needed)**
   - Missing `<albedo_map>` / PBR textures, `<heightmap>` URIs, and `<mesh><uri>` files
   - Coplanar Z-fighting between walls and floor slabs
   - Floating or sunk models against floor slabs or `<heightmap>` terrain
   - Bounding-box wall/obstacle clipping parsed from SDF `<box>`, `<cylinder>`, and `<sphere>` primitives
   - Non-positive-definite `<inertial>` tensors, zero mass, and duplicate entity names
   - `--json` output and exit codes for CI / GitHub Actions

2. **`gzcam` (persistent interactive Gazebo camera CLI)**
   - `open` / `close` / `reload` / `status` / `list`
   - `look`, `entity`, `top`, `orbit` (4-angle 2x2 labeled contact sheet), `spin` (360-deg GIF/MP4 turntable), `follow` (tracks live moving models via `gz model`), `pause` / `play` / `step`
   - `preview robot.urdf.xacro` (wraps any URDF/Xacro in a sunlit world and captures a 4-angle orbit sheet)
   - `batch views.toml` + `diff before.png after.png` (3-panel visual diff heatmap)
   - `--headless` mode for Docker/CI (injects a temporary camera sensor topic)
   - `--launcher` / `GZCAM_LAUNCHER` for Docker, Distrobox, or ROS 2 wrapper scripts
   - Built-in stdio MCP server (`gzcam-mcp`) and `SKILL.md` so AI coding agents can visually inspect Gazebo worlds

Feedback, issues, and PRs are welcome!

---

## 2. Gazebo Community (`community.gazebosim.org`)

**Title:** `gzcam` & `gzcheck`: CLI camera control, 2x2 orbit sheets, and static SDF geometry auditing for Gazebo Sim

Sharing an open-source Python CLI tool for Gazebo Sim users: https://github.com/devanshgupta5007-code/gzcam

- **`gzcheck world.sdf`** catches missing textures/meshes, Z-fighting, floating/sunk models (against slabs or `<heightmap>`), wall clipping, duplicate names, and bad inertia tensors before you launch Gazebo.
- **`gzcam`** keeps a persistent Gazebo session open and lets you script camera shots from the terminal (`look`, `entity`, `orbit`, `spin`, `follow`, `preview` for URDF/Xacro, `batch`, `diff`, and `--headless`).
- Uses Gazebo's native `/gui/screenshot` service first, with automatic fallbacks to `hypruse`, `grim`, and `scrot`/`xdotool`.

Try it on the bundled example worlds:
```bash
git clone https://github.com/devanshgupta5007-code/gzcam
cd gzcam
uv run gzcheck examples/buggy_world.sdf
```

---

## 3. Reddit (`r/ROS` & `r/robotics`)

**Title:** I built `gzcam` + `gzcheck` — a terminal camera CLI and static SDF linter for Gazebo Sim + ROS 2 (with URDF preview, visual diffs, and MCP support)

Body:
If you spend a lot of time tweaking Gazebo worlds or URDF/Xacro robots, I open-sourced a pair of CLI tools that cut my iteration loop way down:

- **`gzcheck world.sdf`** statically flags missing textures/meshes, floating/sunk models (on slabs or heightmaps), wall clipping, Z-fighting, duplicate entity names, and bad inertia tensors in < 100 ms.
- **`gzcam`** lets you control the Gazebo camera from the terminal (`orbit` 2x2 contact sheets, `spin` 360-deg GIF/MP4 turntables, `follow` live moving robots, `preview robot.urdf.xacro`, `diff` before/after heatmaps, `--headless` Docker/CI mode, and a built-in `gzcam-mcp` server for AI coding agents).

Repo (MIT): https://github.com/devanshgupta5007-code/gzcam
