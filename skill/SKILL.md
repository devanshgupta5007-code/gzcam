---
name: gzcam
description: >
  Inspect Gazebo Sim worlds visually from the terminal and statically audit SDF
  files for missing textures/meshes, Z-fighting, grounding errors, bad inertials,
  duplicate names, and wall clipping. Use whenever debugging Gazebo worlds,
  verifying URDF/Xacro models, or checking robot placement in ROS 2 simulation.
license: MIT
---

# gzcam — Visual Gazebo & SDF Verification Skill

## Workflow

1. **Audit statically first (milliseconds, no GUI needed)**:
   ```bash
   gzcheck path/to/world.sdf
   ```
   Fix any `MISSING_TEX`, `MISSING_MESH`, `BAD_INERTIA`, `DUPLICATE_NAME`, `Z_FIGHT`, `GROUNDING`, or `WALL_CLIP` issues before booting Gazebo.

2. **Open a persistent Gazebo session once**:
   ```bash
   gzcam open path/to/world.sdf
   # Inside Docker/Distrobox/ROS 2 wrapper:
   gzcam open path/to/world.sdf --launcher "distrobox enter ros2-humble --"
   # Headless CI / no display:
   gzcam open path/to/world.sdf --headless
   ```

3. **Inspect entities and capture multi-angle views**:
   ```bash
   gzcam list
   gzcam orbit <entity_name> --dist 3.0 --elev 24 --out orbit.png
   gzcam follow <robot_name> --dist 2.5 --out robot.png
   gzcam top 0 0 --h 15 --out top.png
   ```

4. **Place 3D markers and publish ROS 2 points, goals, and poses**:
   ```bash
   gzcam marker 2.5 -1.0 0.5 --color cyan --label "WP1"
   gzcam point 2.5 -1.0 0.0 --frame map --show --label "WP1"
   gzcam goal 4.0 1.5 --yaw 90 --frame map --show
   gzcam pose 0.0 0.0 --yaw 0 --frame map
   ```

5. **Watch live runs and auto-diagnose mistakes**:
   ```bash
   gzcam watch <robot_name> --duration 30 --auto-pause --stop-on-issue --json
   ```
   Inspect any captured incident screenshot, edit the SDF/URDF/controller, re-run `gzcheck`, call `gzcam reload`, and re-run `gzcam watch` until clean.

6. **Iterate and visually diff**:
   After editing the SDF, run `gzcam reload --out after.png` and `gzcam diff before.png after.png --out diff.png`.

7. **Close cleanly when done**:
   ```bash
   gzcam close
   ```
