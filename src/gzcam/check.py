"""gzcheck: Generic static SDF world geometry, grounding, clearance, and overlap auditor."""

from __future__ import annotations

import argparse
import json
import math
import sys
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from gzcam import __version__
from gzcam.config import load_config, resolve_target
from gzcam.geometry import (
    AABB,
    Heightmap,
    Pose6,
    aabb_from_box,
    compose_pose,
    load_heightmap,
    merge_aabbs,
    overlap_3d,
    parse_geometry_aabb,
    parse_pose,
    resolve_uri_path,
)

# Fallback half-extents (hx, hy, hz) for common mesh-only Gazebo Fuel models
# when no primitive <box>/<cylinder>/<sphere> geometry is available in their SDF.
DEFAULT_MESH_HALF_EXTENTS: dict[str, tuple[float, float, float]] = {
    "Bed": (1.05, 0.82, 0.45),
    "Armchair": (0.45, 0.45, 0.45),
    "Dining Table": (0.85, 0.50, 0.40),
    "Dining Chair": (0.28, 0.28, 0.45),
    "Office Desk": (0.80, 0.42, 0.40),
    "Office Chair": (0.34, 0.34, 0.48),
    "BedsideTableCart": (0.30, 0.28, 0.35),
    "OutsideBench": (0.75, 0.35, 0.45),
    "Rescue Randy": (0.32, 0.22, 0.88),
    "Rescue Randy Sitting": (0.38, 0.30, 0.55),
}

TEXTURE_TAGS = (
    "albedo_map",
    "normal_map",
    "roughness_map",
    "metalness_map",
    "emissive_map",
)


@dataclass
class Issue:
    kind: str
    message: str


@dataclass
class AuditReport:
    world_name: str
    sdf_path: str
    visual_geoms: int
    slabs: int
    walls: int
    heightmaps: int
    includes: int
    issues: list[Issue]

    @property
    def issue_count(self) -> int:
        return len(self.issues)

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_name": self.world_name,
            "sdf_path": self.sdf_path,
            "visual_geoms": self.visual_geoms,
            "slabs": self.slabs,
            "walls": self.walls,
            "heightmaps": self.heightmaps,
            "includes": self.includes,
            "issue_count": self.issue_count,
            "issues": [asdict(i) for i in self.issues],
        }


def _find_model_sdf(model_dir: Path) -> Path | None:
    """Locate model.sdf (or first .sdf) inside a resolved model directory."""
    if model_dir.is_file() and model_dir.suffix == ".sdf":
        return model_dir
    if not model_dir.is_dir():
        return None
    direct = model_dir / "model.sdf"
    if direct.is_file():
        return direct
    for cand in sorted(model_dir.glob("*.sdf")):
        return cand
    return None


def _extract_model_primitive_aabb(model_sdf: Path) -> AABB | None:
    """Compute a local AABB from primitive geometries (<box>, <cylinder>, <sphere>) in model.sdf."""
    try:
        root = ET.parse(model_sdf).getroot()
    except (ET.ParseError, OSError):
        return None
    model = root.find("model")
    if model is None:
        model = root
    aabbs: list[AABB] = []
    for tag in ("collision", "visual"):
        for link in model.findall("link"):
            lp = parse_pose(link.findtext("pose"))
            for elem in link.findall(tag):
                ep = compose_pose(lp, parse_pose(elem.findtext("pose")))
                parsed = parse_geometry_aabb(elem.find("geometry"), ep)
                if parsed is not None:
                    aabbs.append(parsed[0])
        if aabbs:
            break
    return merge_aabbs(aabbs)


def _extract_terrain_from_include(
    model_sdf: Path,
    inc_pose: Pose6,
) -> tuple[list[Heightmap], list[tuple[str, AABB]]]:
    """Load any <heightmap> and obstacle <collision> AABBs from an included terrain model."""
    heightmaps: list[Heightmap] = []
    obstacles: list[tuple[str, AABB]] = []
    try:
        root = ET.parse(model_sdf).getroot()
    except (ET.ParseError, OSError):
        return heightmaps, obstacles

    model = root.find("model")
    if model is None:
        model = root
    base_dir = model_sdf.parent
    for link in model.findall("link"):
        lp = compose_pose(inc_pose, parse_pose(link.findtext("pose")))
        for col in link.findall("collision"):
            cname = col.attrib.get("name", "")
            cp = compose_pose(lp, parse_pose(col.findtext("pose")))
            hm_el = col.find("geometry/heightmap")
            if hm_el is not None:
                hm = load_heightmap(hm_el, cp, base_dir)
                if hm is not None:
                    heightmaps.append(hm)
                continue

            if cname in ("heightmap_collision", "boundary") or "ground" in cname.lower():
                continue

            parsed = parse_geometry_aabb(col.find("geometry"), cp)
            if parsed is not None:
                obstacles.append((cname, parsed[0]))
            elif col.find("geometry/mesh") is not None:
                # Conservative cylinder/box fallback for mesh obstacles inside terrain
                rad = 1.15 if "rock" in cname.lower() else (0.55 if "stump" in cname.lower() else 0.45)
                obstacles.append((cname, aabb_from_box(cp, (2.0 * rad, 2.0 * rad, 2.0))))

        # Also check visuals for heightmap if collision had none
        if not heightmaps:
            for vis in link.findall("visual"):
                vp = compose_pose(lp, parse_pose(vis.findtext("pose")))
                hm_el = vis.find("geometry/heightmap")
                if hm_el is not None:
                    hm = load_heightmap(hm_el, vp, base_dir)
                    if hm is not None:
                        heightmaps.append(hm)

    return heightmaps, obstacles


def _check_missing_textures(root: ET.Element, base_dir: Path, issues: list[Issue]) -> None:
    """Flag missing local texture files referenced in PBR material maps or heightmaps."""
    seen: set[str] = set()
    for tag in TEXTURE_TAGS:
        for el in root.findall(f".//{tag}"):
            uri = (el.text or "").strip()
            if not uri or uri in seen:
                continue
            if uri.startswith(("http://", "https://", "package://")):
                continue
            resolved = resolve_uri_path(uri, base_dir=base_dir)
            if resolved is None:
                if uri.startswith("model://"):
                    seen.add(uri)
                    issues.append(Issue("MISSING_TEX", f"Unresolved texture URI: {uri}"))
                continue
            if not resolved.exists():
                seen.add(uri)
                issues.append(Issue("MISSING_TEX", f"Missing texture file: {resolved}"))

    for hm_uri in root.findall(".//heightmap/uri"):
        uri = (hm_uri.text or "").strip()
        if not uri or uri in seen or uri.startswith(("http://", "https://", "package://")):
            continue
        resolved = resolve_uri_path(uri, base_dir=base_dir)
        if resolved is None or not resolved.exists():
            seen.add(uri)
            issues.append(Issue("MISSING_TEX", f"Missing heightmap URI: {uri}"))


def _check_missing_meshes(root: ET.Element, base_dir: Path, issues: list[Issue]) -> None:
    """Flag missing local mesh files referenced by <mesh><uri>."""
    seen: set[str] = set()
    for el in root.findall(".//mesh/uri"):
        uri = (el.text or "").strip()
        if not uri or uri in seen or uri.startswith(("http://", "https://", "package://")):
            continue
        resolved = resolve_uri_path(uri, base_dir=base_dir)
        if resolved is None:
            if uri.startswith("model://"):
                seen.add(uri)
                issues.append(Issue("MISSING_MESH", f"Unresolved mesh URI: {uri}"))
            continue
        if not resolved.exists():
            seen.add(uri)
            issues.append(Issue("MISSING_MESH", f"Missing mesh file: {resolved}"))


def _check_duplicate_names(world: ET.Element, issues: list[Issue]) -> None:
    """Flag duplicate top-level model or include names inside the same world."""
    seen: set[str] = set()
    for tag in ("model", "include"):
        for el in world.findall(tag):
            name = el.attrib.get("name") or (el.findtext("name") or "").strip()
            if not name:
                continue
            if name in seen:
                issues.append(Issue("DUPLICATE_NAME", f"Duplicate world entity name: '{name}'"))
            else:
                seen.add(name)


def _check_inertials(world: ET.Element, issues: list[Issue]) -> None:
    """Validate <inertial> blocks on non-static models for physics stability."""
    for model in world.findall("model"):
        mname = model.attrib.get("name", "<unnamed>")
        is_static = (model.findtext("static") or "").strip().lower() in ("1", "true")
        if is_static:
            continue
        for link in model.findall("link"):
            lname = link.attrib.get("name", "<link>")
            inertial = link.find("inertial")
            if inertial is None:
                continue
            mass_txt = inertial.findtext("mass")
            if mass_txt is not None:
                try:
                    mass = float(mass_txt.strip())
                except ValueError:
                    issues.append(Issue("BAD_INERTIA", f"{mname}/{lname}: non-numeric mass '{mass_txt}'"))
                    continue
                if mass <= 0.0:
                    issues.append(Issue("BAD_INERTIA", f"{mname}/{lname}: mass must be > 0 (got {mass})"))

            inertia = inertial.find("inertia")
            if inertia is None:
                continue
            try:
                ixx = float(inertia.findtext("ixx") or 0.0)
                iyy = float(inertia.findtext("iyy") or 0.0)
                izz = float(inertia.findtext("izz") or 0.0)
                ixy = float(inertia.findtext("ixy") or 0.0)
                ixz = float(inertia.findtext("ixz") or 0.0)
                iyz = float(inertia.findtext("iyz") or 0.0)
            except ValueError:
                issues.append(Issue("BAD_INERTIA", f"{mname}/{lname}: non-numeric inertia tensor"))
                continue

            # Sylvester's criterion for symmetric 3x3 positive-definite matrix
            d1 = ixx
            d2 = ixx * iyy - ixy * ixy
            d3 = (
                ixx * (iyy * izz - iyz * iyz)
                - ixy * (ixy * izz - iyz * ixz)
                + ixz * (ixy * iyz - iyy * ixz)
            )
            if d1 <= 0.0 or iyy <= 0.0 or izz <= 0.0 or d2 <= 0.0 or d3 <= 0.0:
                issues.append(
                    Issue(
                        "BAD_INERTIA",
                        f"{mname}/{lname}: inertia tensor is not positive-definite "
                        f"(ixx={ixx}, iyy={iyy}, izz={izz})",
                    )
                )
            elif (
                ixx + iyy < izz - 1e-6
                or ixx + izz < iyy - 1e-6
                or iyy + izz < ixx - 1e-6
            ):
                issues.append(
                    Issue(
                        "BAD_INERTIA",
                        f"{mname}/{lname}: principal moments violate triangle inequality "
                        f"(ixx={ixx}, iyy={iyy}, izz={izz})",
                    )
                )


def _check_core_plugins(world: ET.Element, issues: list[Issue]) -> None:
    """Optionally verify that core gz-sim world plugins are declared."""
    plugin_names = [
        (p.attrib.get("filename", "") + " " + p.attrib.get("name", "")).lower()
        for p in world.findall("plugin")
    ]
    required = (
        ("physics", "gz-sim-physics-system"),
        ("user-commands", "gz-sim-user-commands-system"),
        ("scene-broadcaster", "gz-sim-scene-broadcaster-system"),
    )
    for token, label in required:
        if not any(token in pn for pn in plugin_names):
            issues.append(Issue("MISSING_PLUGIN", f"World is missing core plugin: {label}"))


def audit_sdf(
    sdf_path: str | Path,
    *,
    custom_extents: dict[str, tuple[float, float, float]] | None = None,
    strict_plugins: bool = False,
) -> AuditReport:
    """Run all static geometry, texture, Z-fighting, grounding, and clipping checks on an SDF."""
    path = Path(sdf_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"gzcheck: SDF file not found: {path}")

    root = ET.parse(path).getroot()
    world = root.find("world")
    if world is None:
        world = root
    wname = world.attrib.get("name", path.name)
    base_dir = path.parent

    issues: list[Issue] = []
    extents_overrides = dict(DEFAULT_MESH_HALF_EXTENTS)
    if custom_extents:
        extents_overrides.update(custom_extents)

    # 1. Missing textures, meshes, duplicate names, inertials, and optional plugin checks
    _check_missing_textures(root, base_dir, issues)
    _check_missing_meshes(root, base_dir, issues)
    _check_duplicate_names(world, issues)
    _check_inertials(world, issues)
    if strict_plugins:
        _check_core_plugins(world, issues)

    # 2. Collect static geometries, slabs, walls, and inline heightmaps from <model> elements
    visual_geoms: list[tuple[str, str, AABB, str, tuple[float, float, float]]] = []
    slabs: list[tuple[str, str, AABB]] = []
    walls: list[tuple[str, str, AABB]] = []
    heightmaps: list[Heightmap] = []
    terrain_obstacles: list[tuple[str, AABB]] = []
    standalone_models: list[tuple[str, Pose6, AABB]] = []

    for model in world.findall("model"):
        mname = model.attrib.get("name", "")
        mp = parse_pose(model.findtext("pose"))
        model_aabbs: list[AABB] = []
        has_slab_or_wall = False
        has_plane_or_hm = False

        links = model.findall("link")
        containers: list[tuple[Pose6, ET.Element]] = [
            (compose_pose(mp, parse_pose(lk.findtext("pose"))), lk) for lk in links
        ]
        # Handle direct visual/collision children if present
        if not links:
            containers.append((mp, model))

        for lp, container in containers:
            for vis in container.findall("visual"):
                vn = vis.attrib.get("name", "") or mname
                vp = compose_pose(lp, parse_pose(vis.findtext("pose")))
                geom = vis.find("geometry")
                if geom is None:
                    continue
                if geom.find("plane") is not None:
                    has_plane_or_hm = True
                    continue
                hm_el = geom.find("heightmap")
                if hm_el is not None:
                    has_plane_or_hm = True
                    hm = load_heightmap(hm_el, vp, base_dir)
                    if hm is not None:
                        heightmaps.append(hm)
                    continue

                parsed = parse_geometry_aabb(geom, vp)
                if parsed is None:
                    continue
                bb, kind, size = parsed
                visual_geoms.append((mname, vn, bb, kind, size))
                model_aabbs.append(bb)

                if kind == "box":
                    if size[2] <= 0.25 and max(size[0], size[1]) >= 1.2:
                        slabs.append((mname, vn, bb))
                        has_slab_or_wall = True
                    elif size[2] >= 0.55 and min(size[0], size[1]) <= 0.30:
                        walls.append((mname, vn, bb))
                        has_slab_or_wall = True

            # Also check collision heightmaps if visual didn't carry one
            for col in container.findall("collision"):
                cp = compose_pose(lp, parse_pose(col.findtext("pose")))
                hm_el = col.find("geometry/heightmap")
                if hm_el is not None:
                    has_plane_or_hm = True
                    hm = load_heightmap(hm_el, cp, base_dir)
                    if hm is not None and not any(h.path == hm.path for h in heightmaps):
                        heightmaps.append(hm)

        if not has_slab_or_wall and not has_plane_or_hm and model_aabbs:
            merged = merge_aabbs(model_aabbs)
            if merged is not None:
                standalone_models.append((mname, mp, merged))

    # 3. Check coplanar Z-fighting between walls and floor slabs
    for _, wn, wbb in walls:
        for _, sn, sbb in slabs:
            if abs(wbb[5] - sbb[5]) < 0.015:
                dx = min(wbb[1], sbb[1]) - max(wbb[0], sbb[0])
                dy = min(wbb[3], sbb[3]) - max(wbb[2], sbb[2])
                if dx > 0.04 and dy > 0.04:
                    issues.append(
                        Issue(
                            "Z_FIGHT",
                            f"{wn} top (z={wbb[5]:.3f}) flush with slab {sn} top (z={sbb[5]:.3f})",
                        )
                    )

    # Also check coplanar Z-fighting between distinct overlapping slabs
    for i in range(len(slabs)):
        _, s1n, s1bb = slabs[i]
        for j in range(i + 1, len(slabs)):
            _, s2n, s2bb = slabs[j]
            if abs(s1bb[5] - s2bb[5]) < 0.015:
                dx = min(s1bb[1], s2bb[1]) - max(s1bb[0], s2bb[0])
                dy = min(s1bb[3], s2bb[3]) - max(s1bb[2], s2bb[2])
                if dx > 0.04 and dy > 0.04:
                    issues.append(
                        Issue(
                            "Z_FIGHT",
                            f"Slab {s1n} top (z={s1bb[5]:.3f}) flush with slab {s2n} top (z={s2bb[5]:.3f})",
                        )
                    )

    # 4. Inspect <include> models: first discover any terrain heightmaps, then audit placed models
    includes = world.findall("include")
    terrain_include_indices: set[int] = set()
    resolved_include_sdfs: dict[int, Path] = {}

    for idx, inc in enumerate(includes):
        uri = (inc.findtext("uri") or "").strip()
        pose = parse_pose(inc.findtext("pose"))
        res_path = resolve_uri_path(uri, base_dir=base_dir)
        model_sdf = _find_model_sdf(res_path) if res_path is not None else None
        if model_sdf is not None:
            resolved_include_sdfs[idx] = model_sdf
            hms, obs = _extract_terrain_from_include(model_sdf, pose)
            if hms:
                heightmaps.extend(hms)
                terrain_obstacles.extend(obs)
                terrain_include_indices.add(idx)

    def _terrain_z_at(x: float, y: float) -> float | None:
        zs = [hm.z_at(x, y) for hm in heightmaps if hm.in_bounds(x, y, margin=0.05)]
        return max(zs) if zs else None

    # 5. Grounding & clipping checks for <include> models
    for idx, inc in enumerate(includes):
        if idx in terrain_include_indices:
            continue
        name = (inc.findtext("name") or "").strip() or f"include_{idx}"
        uri = (inc.findtext("uri") or "").strip()
        pose = parse_pose(inc.findtext("pose"))
        x, y, z, _, _, yaw = pose
        model_key = uri.rstrip("/").split("/")[-1]

        # Determine model AABB: custom override > local SDF primitive geometry > fallback dict
        ibb: AABB
        if custom_extents and (name in custom_extents or model_key in custom_extents):
            hx, hy, hz = custom_extents.get(name) or custom_extents[model_key]
            c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
            rx, ry = hx * c + hy * s, hx * s + hy * c
            ibb = (x - rx, x + rx, y - ry, y + ry, z + 0.04, z + 2.0 * hz)
        elif idx in resolved_include_sdfs:
            local_bb = _extract_model_primitive_aabb(resolved_include_sdfs[idx])
            if local_bb is not None:
                sx = local_bb[1] - local_bb[0]
                sy = local_bb[3] - local_bb[2]
                sz = local_bb[5] - local_bb[4]
                center_local = (
                    0.5 * (local_bb[0] + local_bb[1]),
                    0.5 * (local_bb[2] + local_bb[3]),
                    0.5 * (local_bb[4] + local_bb[5]),
                )
                world_center = compose_pose(pose, (*center_local, 0.0, 0.0, 0.0))
                ibb = aabb_from_box(world_center, (sx, sy, sz))
            else:
                hx, hy, hz = extents_overrides.get(model_key, (0.35, 0.35, 0.50))
                c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
                rx, ry = hx * c + hy * s, hx * s + hy * c
                ibb = (x - rx, x + rx, y - ry, y + ry, z + 0.04, z + 2.0 * hz)
        else:
            hx, hy, hz = extents_overrides.get(model_key, (0.35, 0.35, 0.50))
            c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
            rx, ry = hx * c + hy * s, hx * s + hy * c
            ibb = (x - rx, x + rx, y - ry, y + ry, z + 0.04, z + 2.0 * hz)

        # Grounding against slabs or heightmaps
        under_slabs = [
            sbb[5]
            for _, _, sbb in slabs
            if sbb[0] - 0.1 <= x <= sbb[1] + 0.1
            and sbb[2] - 0.1 <= y <= sbb[3] + 0.1
            and sbb[5] <= z + 0.15
        ]
        tz = _terrain_z_at(x, y)

        if under_slabs:
            zf = max(under_slabs)
            if abs(z - zf) > 0.08:
                issues.append(
                    Issue(
                        "GROUNDING",
                        f"{name} at ({x:.2f},{y:.2f},{z:.3f}) vs floor z={zf:.3f} (dz={z - zf:+.3f}m)",
                    )
                )
        elif tz is not None:
            dz = z - tz
            if dz < -0.05 or dz > 0.15:
                issues.append(
                    Issue(
                        "GROUNDING",
                        f"{name} ({model_key}) at ({x:.2f},{y:.2f},{z:.3f}) vs terrain z={tz:.3f} (dz={dz:+.3f}m)",
                    )
                )
        elif slabs:
            issues.append(
                Issue("NO_FLOOR", f"{name} at ({x:.2f},{y:.2f},{z:.2f}) has no slab underneath")
            )

        # Wall clipping
        for _, wn, wbb in walls:
            ov, (dx, dy, dz) = overlap_3d(ibb, wbb, eps=0.04)
            if ov:
                issues.append(
                    Issue(
                        "WALL_CLIP",
                        f"{name} ({model_key} at {x:.2f},{y:.2f},{z:.2f}) overlaps {wn} by ({dx:.2f},{dy:.2f},{dz:.2f})m",
                    )
                )

        # Terrain obstacle clipping
        for oname, obb in terrain_obstacles:
            ov, (dx, dy, dz) = overlap_3d(ibb, obb, eps=0.04)
            if ov:
                issues.append(
                    Issue(
                        "OBSTACLE_CLIP",
                        f"{name} at ({x:.2f},{y:.2f},{z:.2f}) overlaps terrain obstacle {oname} by ({dx:.2f},{dy:.2f},{dz:.2f})m",
                    )
                )

    # 6. Grounding & wall-clipping checks for standalone primitive <model> elements
    for mname, mp, mbb in standalone_models:
        cx = 0.5 * (mbb[0] + mbb[1])
        cy = 0.5 * (mbb[2] + mbb[3])
        z_bottom = mbb[4]

        under_slabs = [
            sbb[5]
            for _, _, sbb in slabs
            if sbb[0] - 0.1 <= cx <= sbb[1] + 0.1
            and sbb[2] - 0.1 <= cy <= sbb[3] + 0.1
            and sbb[5] <= z_bottom + 0.15
        ]
        tz = _terrain_z_at(cx, cy)

        if under_slabs:
            zf = max(under_slabs)
            if abs(z_bottom - zf) > 0.08:
                issues.append(
                    Issue(
                        "GROUNDING",
                        f"model {mname} bottom at ({cx:.2f},{cy:.2f},{z_bottom:.3f}) vs floor z={zf:.3f} (dz={z_bottom - zf:+.3f}m)",
                    )
                )
        elif tz is not None:
            dz = z_bottom - tz
            if dz < -0.05 or dz > 0.15:
                issues.append(
                    Issue(
                        "GROUNDING",
                        f"model {mname} bottom at ({cx:.2f},{cy:.2f},{z_bottom:.3f}) vs terrain z={tz:.3f} (dz={dz:+.3f}m)",
                    )
                )

        for wmname, wn, wbb in walls:
            if wmname == mname:
                continue
            ov, (dx, dy, dz) = overlap_3d(mbb, wbb, eps=0.04)
            if ov:
                issues.append(
                    Issue(
                        "WALL_CLIP",
                        f"model {mname} overlaps {wn} by ({dx:.2f},{dy:.2f},{dz:.2f})m",
                    )
                )

    return AuditReport(
        world_name=wname,
        sdf_path=str(path),
        visual_geoms=len(visual_geoms),
        slabs=len(slabs),
        walls=len(walls),
        heightmaps=len(heightmaps),
        includes=len(includes),
        issues=issues,
    )


def _load_extents_file(path: Path) -> dict[str, tuple[float, float, float]]:
    if path.suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
    else:
        try:
            import tomllib
        except ModuleNotFoundError:  # pragma: no cover
            import tomli as tomllib  # type: ignore[no-redef]
        with path.open("rb") as fh:
            data = tomllib.load(fh)
        raw = data.get("extents", data)
    out: dict[str, tuple[float, float, float]] = {}
    for k, v in raw.items():
        if isinstance(v, (list, tuple)) and len(v) == 3:
            out[str(k)] = (float(v[0]), float(v[1]), float(v[2]))
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="gzcheck",
        description="Static SDF world geometry, grounding, clearance, and Z-fighting auditor.",
    )
    ap.add_argument("--version", action="version", version=f"gzcheck {__version__}")
    ap.add_argument("target", help="Path to .sdf file or profile name from config.toml")
    ap.add_argument("--config", help="Path to custom config.toml")
    ap.add_argument(
        "--extents",
        help="Optional JSON or TOML file mapping model names to [hx, hy, hz] half-extents",
    )
    ap.add_argument("--json", action="store_true", dest="as_json", help="Print report as JSON")
    ap.add_argument(
        "--strict-plugins",
        action="store_true",
        help="Flag missing core gz-sim world plugins (Physics, UserCommands, SceneBroadcaster)",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = load_config(Path(args.config).expanduser() if args.config else None)
    sdf_path, _ = resolve_target(args.target, cfg)

    extents = dict(cfg.extents)
    if args.extents:
        extents.update(_load_extents_file(Path(args.extents).expanduser()))

    try:
        report = audit_sdf(
            sdf_path,
            custom_extents=extents or None,
            strict_plugins=args.strict_plugins,
        )
    except (FileNotFoundError, ET.ParseError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(f"=== gzcheck: {report.world_name} ({report.sdf_path}) ===")
        print(
            f"Visual geoms: {report.visual_geoms} | Slabs: {report.slabs} | "
            f"Walls: {report.walls} | Heightmaps: {report.heightmaps} | "
            f"Includes: {report.includes} | Issues: {report.issue_count}"
        )
        for iss in report.issues:
            print(f"  [{iss.kind}] {iss.message}")

    return 1 if report.issue_count > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
