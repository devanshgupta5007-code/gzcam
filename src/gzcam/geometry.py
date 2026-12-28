"""Geometry, quaternion math, SDF entity parsing, and heightmap loading."""

from __future__ import annotations

import math
import os
import re
import struct
import xml.etree.ElementTree as ET
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

Pose6 = tuple[float, float, float, float, float, float]
AABB = tuple[float, float, float, float, float, float]


def look_at_quat(
    cam: tuple[float, float, float],
    tgt: tuple[float, float, float],
) -> tuple[float, float, float, float]:
    """Compute a unit quaternion (x, y, z, w) for a Gazebo camera at `cam` looking at `tgt`.

    Gazebo camera convention: +X forward, +Y left, +Z up.
    """
    fx = tgt[0] - cam[0]
    fy = tgt[1] - cam[1]
    fz = tgt[2] - cam[2]
    fn = math.sqrt(fx * fx + fy * fy + fz * fz)
    if fn < 1e-9:
        return (0.0, 0.0, 0.0, 1.0)
    fx, fy, fz = fx / fn, fy / fn, fz / fn

    # Reference up (+Z, fallback +X if looking nearly straight up/down)
    ux, uy, uz = (1.0, 0.0, 0.0) if abs(fz) > 0.98 else (0.0, 0.0, 1.0)

    # left = normalize(up_ref x fwd)
    lx = uy * fz - uz * fy
    ly = uz * fx - ux * fz
    lz = ux * fy - uy * fx
    ln = math.sqrt(lx * lx + ly * ly + lz * lz) or 1e-9
    lx, ly, lz = lx / ln, ly / ln, lz / ln

    # up = fwd x left
    ux2 = fy * lz - fz * ly
    uy2 = fz * lx - fx * lz
    uz2 = fx * ly - fy * lx

    r = ((fx, lx, ux2), (fy, ly, uy2), (fz, lz, uz2))
    tr = r[0][0] + r[1][1] + r[2][2]
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        return (
            (r[2][1] - r[1][2]) / s,
            (r[0][2] - r[2][0]) / s,
            (r[1][0] - r[0][1]) / s,
            0.25 * s,
        )
    if r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        s = math.sqrt(1.0 + r[0][0] - r[1][1] - r[2][2]) * 2.0
        return (
            0.25 * s,
            (r[0][1] + r[1][0]) / s,
            (r[0][2] + r[2][0]) / s,
            (r[2][1] - r[1][2]) / s,
        )
    if r[1][1] > r[2][2]:
        s = math.sqrt(1.0 + r[1][1] - r[0][0] - r[2][2]) * 2.0
        return (
            (r[0][1] + r[1][0]) / s,
            0.25 * s,
            (r[1][2] + r[2][1]) / s,
            (r[0][2] - r[2][0]) / s,
        )
    s = math.sqrt(1.0 + r[2][2] - r[0][0] - r[1][1]) * 2.0
    return (
        (r[0][2] + r[2][0]) / s,
        (r[1][2] + r[2][1]) / s,
        0.25 * s,
        (r[1][0] - r[0][1]) / s,
    )


def parse_pose(text: str | None) -> Pose6:
    """Parse an SDF <pose> string into (x, y, z, roll, pitch, yaw)."""
    if not text:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    vals = [float(x) for x in text.strip().split()]
    while len(vals) < 6:
        vals.append(0.0)
    return (vals[0], vals[1], vals[2], vals[3], vals[4], vals[5])


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> tuple[tuple[float, float, float], ...]:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def compose_pose(parent: Pose6, child: Pose6) -> Pose6:
    """Compose a child pose in a parent frame into world coordinates."""
    px, py, pz, pr, pp, pyaw = parent
    cx, cy, cz, cr, cp, cyaw = child
    if pr == 0.0 and pp == 0.0 and pyaw == 0.0:
        return (px + cx, py + cy, pz + cz, cr, cp, cyaw)
    pm = np.asarray(_rpy_matrix(pr, pp, pyaw), dtype=np.float64)
    cm = np.asarray(_rpy_matrix(cr, cp, cyaw), dtype=np.float64)
    wx = px + float(pm[0, 0] * cx + pm[0, 1] * cy + pm[0, 2] * cz)
    wy = py + float(pm[1, 0] * cx + pm[1, 1] * cy + pm[1, 2] * cz)
    wz = pz + float(pm[2, 0] * cx + pm[2, 1] * cy + pm[2, 2] * cz)
    rm = pm @ cm
    r20 = float(rm[2, 0])
    if abs(r20) >= 1.0 - 1e-9:
        pitch = math.pi * 0.5 if r20 < 0.0 else -math.pi * 0.5
        roll = 0.0
        yaw = math.atan2(float(-rm[0, 1]), float(rm[1, 1]))
    else:
        pitch = math.asin(-r20)
        roll = math.atan2(float(rm[2, 1]), float(rm[2, 2]))
        yaw = math.atan2(float(rm[1, 0]), float(rm[0, 0]))
    return (wx, wy, wz, roll, pitch, yaw)


def aabb_from_box(pose: Pose6, size: tuple[float, float, float]) -> AABB:
    """Compute a conservative world-axis-aligned bounding box for a box geometry."""
    cx, cy, cz, roll, pitch, yaw = pose
    sx, sy, sz = size
    m = _rpy_matrix(roll, pitch, yaw)
    hx = 0.5 * (abs(m[0][0]) * sx + abs(m[0][1]) * sy + abs(m[0][2]) * sz)
    hy = 0.5 * (abs(m[1][0]) * sx + abs(m[1][1]) * sy + abs(m[1][2]) * sz)
    hz = 0.5 * (abs(m[2][0]) * sx + abs(m[2][1]) * sy + abs(m[2][2]) * sz)
    return (cx - hx, cx + hx, cy - hy, cy + hy, cz - hz, cz + hz)


def aabb_from_cylinder(pose: Pose6, radius: float, length: float) -> AABB:
    """Compute a conservative AABB for a cylinder geometry (aligned along local Z)."""
    return aabb_from_box(pose, (2.0 * radius, 2.0 * radius, length))


def aabb_from_sphere(pose: Pose6, radius: float) -> AABB:
    """Compute an exact AABB for a sphere geometry."""
    cx, cy, cz = pose[0], pose[1], pose[2]
    return (cx - radius, cx + radius, cy - radius, cy + radius, cz - radius, cz + radius)


def parse_geometry_aabb(
    geom_el: ET.Element | None,
    pose: Pose6,
) -> tuple[AABB, str, tuple[float, float, float]] | None:
    """Parse <box>, <cylinder>, or <sphere> under <geometry> into (aabb, kind, size_xyz)."""
    if geom_el is None:
        return None

    box_size = geom_el.findtext("box/size")
    if box_size:
        vals = [float(x) for x in box_size.strip().split()]
        if len(vals) >= 3:
            size = (vals[0], vals[1], vals[2])
            return (aabb_from_box(pose, size), "box", size)

    cyl = geom_el.find("cylinder")
    if cyl is not None:
        r_txt = cyl.findtext("radius")
        l_txt = cyl.findtext("length")
        if r_txt and l_txt:
            r, length = float(r_txt.strip()), float(l_txt.strip())
            return (aabb_from_cylinder(pose, r, length), "cylinder", (2.0 * r, 2.0 * r, length))

    sph = geom_el.find("sphere")
    if sph is not None:
        r_txt = sph.findtext("radius")
        if r_txt:
            r = float(r_txt.strip())
            return (aabb_from_sphere(pose, r), "sphere", (2.0 * r, 2.0 * r, 2.0 * r))

    return None


def overlap_3d(a: AABB, b: AABB, eps: float = 0.005) -> tuple[bool, tuple[float, float, float]]:
    """Return (overlaps, (dx, dy, dz)) for two 3D AABBs."""
    dx = min(a[1], b[1]) - max(a[0], b[0])
    dy = min(a[3], b[3]) - max(a[2], b[2])
    dz = min(a[5], b[5]) - max(a[4], b[4])
    return (dx > eps and dy > eps and dz > eps), (dx, dy, dz)


def merge_aabbs(aabbs: Iterable[AABB]) -> AABB | None:
    """Return the enclosing AABB of a sequence of AABBs, or None if empty."""
    it = iter(aabbs)
    try:
        first = next(it)
    except StopIteration:
        return None
    xmin, xmax, ymin, ymax, zmin, zmax = first
    for a in it:
        xmin = min(xmin, a[0])
        xmax = max(xmax, a[1])
        ymin = min(ymin, a[2])
        ymax = max(ymax, a[3])
        zmin = min(zmin, a[4])
        zmax = max(zmax, a[5])
    return (xmin, xmax, ymin, ymax, zmin, zmax)


def parse_sdf_entities(sdf_path: str | Path | None) -> dict[str, tuple[float, float, float]]:
    """Extract named models, includes, and visuals with world (x, y, z) positions."""
    entities: dict[str, tuple[float, float, float]] = {}
    if not sdf_path:
        return entities
    path = Path(sdf_path)
    if not path.is_file():
        return entities

    root = ET.parse(path).getroot()
    world = root.find("world")
    if world is None:
        world = root

    for tag in ("include", "model"):
        for el in world.findall(tag):
            name = el.attrib.get("name") or (el.findtext("name") or "").strip()
            pose = parse_pose(el.findtext("pose"))
            if name:
                entities[name] = (pose[0], pose[1], pose[2])

    # Also index named visuals inside models with composed link + visual poses
    for model in world.findall("model"):
        mp = parse_pose(model.findtext("pose"))
        for link in model.findall("link"):
            lp = compose_pose(mp, parse_pose(link.findtext("pose")))
            for vis in link.findall("visual"):
                vn = vis.attrib.get("name", "")
                if vn and vn not in entities:
                    vp = compose_pose(lp, parse_pose(vis.findtext("pose")))
                    entities[vn] = (vp[0], vp[1], vp[2])
        # Direct visuals (if any) not under a link
        for vis in model.findall("visual"):
            vn = vis.attrib.get("name", "")
            if vn and vn not in entities:
                vp = compose_pose(mp, parse_pose(vis.findtext("pose")))
                entities[vn] = (vp[0], vp[1], vp[2])

    return entities


def _resource_search_dirs(base_dir: Path | None) -> list[Path]:
    dirs: list[Path] = []
    if base_dir is not None:
        dirs.append(base_dir)
    for var in ("GZ_SIM_RESOURCE_PATH", "IGN_GAZEBO_RESOURCE_PATH", "SDF_PATH"):
        raw = os.environ.get(var, "")
        for part in raw.split(os.pathsep):
            if part:
                p = Path(part).expanduser()
                if p.is_dir():
                    dirs.append(p)
    return dirs


def _resolve_fuel_cache(uri: str) -> Path | None:
    """Resolve a Gazebo Fuel HTTPS URI to its local ~/.gz/fuel cache directory if present."""
    m = re.match(
        r"^https?://(fuel\.(?:gazebosim|ignitionrobotics)\.org)/1\.0/([^/]+)/models/([^/]+?)(?:/(\d+))?/?$",
        uri.strip(),
    )
    if not m:
        return None
    host, owner, model_name, version = m.groups()
    fuel_root = Path.home() / ".gz" / "fuel" / host
    if not fuel_root.is_dir():
        return None

    # Fuel cache often lowercases owner and model names
    candidates = [
        fuel_root / owner / "models" / model_name,
        fuel_root / owner.lower() / "models" / model_name.lower(),
    ]
    for model_dir in candidates:
        if not model_dir.is_dir():
            continue
        if version:
            vdir = model_dir / version
            if vdir.is_dir():
                return vdir
        versions = sorted(
            (d for d in model_dir.iterdir() if d.is_dir() and d.name.isdigit()),
            key=lambda d: int(d.name),
            reverse=True,
        )
        if versions:
            return versions[0]
    return None


def resolve_uri_path(uri: str, base_dir: Path | None = None) -> Path | None:
    """Resolve a file://, model://, Fuel HTTPS, or relative URI to a local path if it exists."""
    uri = uri.strip()
    if not uri:
        return None

    if uri.startswith("file://"):
        raw_path = uri[7:]
        p = Path(raw_path)
        if not p.is_absolute() and base_dir is not None:
            p = base_dir / p
        return p

    if uri.startswith(("http://", "https://")):
        return _resolve_fuel_cache(uri)

    if uri.startswith("model://"):
        rel = uri[len("model://") :]
        for d in _resource_search_dirs(base_dir):
            cand = d / rel
            if cand.exists():
                return cand
        return None

    if uri.startswith("package://"):
        return None

    # Plain path (absolute or relative to SDF directory)
    p = Path(uri)
    if not p.is_absolute() and base_dir is not None:
        p = base_dir / p
    return p


@dataclass
class Heightmap:
    """Bilinear-interpolated heightmap loaded from an SDF <heightmap> element."""

    uri: str
    path: Path
    size: tuple[float, float, float]
    pos: tuple[float, float, float]
    grid: np.ndarray

    def in_bounds(self, x: float, y: float, margin: float = 0.0) -> bool:
        sx, sy, _ = self.size
        px, py, _ = self.pos
        return (
            px - 0.5 * sx - margin <= x <= px + 0.5 * sx + margin
            and py - 0.5 * sy - margin <= y <= py + 0.5 * sy + margin
        )

    def z_at(self, x: float, y: float) -> float:
        sx, sy, _ = self.size
        px, py, pz = self.pos
        h, w = self.grid.shape[:2]
        if sx <= 0.0 or sy <= 0.0 or h == 0 or w == 0:
            return float(pz)
        u = max(0.0, min(float(w - 1), (x - (px - 0.5 * sx)) / sx * (w - 1)))
        v = max(0.0, min(float(h - 1), ((py + 0.5 * sy) - y) / sy * (h - 1)))
        x0, y0 = int(u), int(v)
        x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
        dx, dy = u - x0, v - y0
        z_local = (
            self.grid[y0, x0] * (1.0 - dx) * (1.0 - dy)
            + self.grid[y0, x1] * dx * (1.0 - dy)
            + self.grid[y1, x0] * (1.0 - dx) * dy
            + self.grid[y1, x1] * dx * dy
        )
        return float(pz + z_local)


def load_heightmap(
    hm_el: ET.Element,
    parent_pose: Pose6,
    base_dir: Path | None,
) -> Heightmap | None:
    """Parse an SDF <heightmap> element into a Heightmap interpolator, or None if unavailable."""
    uri = (hm_el.findtext("uri") or "").strip()
    if not uri:
        return None
    img_path = resolve_uri_path(uri, base_dir=base_dir)
    if img_path is None or not img_path.is_file():
        return None

    size_vals = [float(x) for x in (hm_el.findtext("size") or "1 1 1").split()]
    while len(size_vals) < 3:
        size_vals.append(1.0)
    pos_vals = [float(x) for x in (hm_el.findtext("pos") or "0 0 0").split()]
    while len(pos_vals) < 3:
        pos_vals.append(0.0)

    sx, sy, sz = size_vals[0], size_vals[1], size_vals[2]
    if sx <= 0.0 or sy <= 0.0:
        return None
    px, py, pz = compose_pose(parent_pose, (pos_vals[0], pos_vals[1], pos_vals[2], 0.0, 0.0, 0.0))[:3]

    with Image.open(img_path) as im:
        src = im.convert("L") if im.mode in ("P", "RGBA", "LA") else im
        mode = src.mode
        arr = np.asarray(src, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if mode == "F":
        scale = 1.0
    elif mode in ("I;16", "I;16B", "I;16L", "I"):
        scale = 65535.0
    else:
        scale = 255.0
    grid = arr * (sz / scale)
    return Heightmap(uri=uri, path=img_path, size=(sx, sy, sz), pos=(px, py, pz), grid=grid)


def _strip_ns(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def mesh_local_aabb(
    path: Path,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> AABB | None:
    """Compute a local AABB for binary/ASCII .stl, .obj, or Collada .dae meshes."""
    if not path.is_file():
        return None
    ext = path.suffix.lower()
    pts: np.ndarray | None = None
    try:
        if ext == ".stl":
            data = path.read_bytes()
            if len(data) >= 84:
                n_tri = struct.unpack_from("<I", data, 80)[0]
                if n_tri > 0 and 84 + n_tri * 50 == len(data):
                    tri_dtype = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
                    pts = np.frombuffer(data, dtype=tri_dtype, count=n_tri, offset=84)["v"].reshape(-1, 3).astype(np.float64)
            if pts is None:
                verts = []
                for line in data.decode("utf-8", errors="ignore").splitlines():
                    s = line.strip()
                    if s.lower().startswith("vertex "):
                        parts = s.split()
                        if len(parts) >= 4:
                            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
                if verts:
                    pts = np.asarray(verts, dtype=np.float64)
        elif ext == ".obj":
            verts = []
            for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith(("v ", "v\t")):
                    parts = line.split()
                    if len(parts) >= 4:
                        verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            if verts:
                pts = np.asarray(verts, dtype=np.float64)
        elif ext == ".dae":
            root = ET.parse(path).getroot()
            pos_source_ids: set[str] = set()
            for el in root.iter():
                if _strip_ns(el.tag) == "input" and el.attrib.get("semantic", "").upper() == "POSITION":
                    src = el.attrib.get("source", "").lstrip("#")
                    if src:
                        pos_source_ids.add(src)
            arrays: list[str] = []
            fallback: list[str] = []
            for el in root.iter():
                if _strip_ns(el.tag) == "source":
                    sid = el.attrib.get("id", "")
                    fa = next((c for c in el if _strip_ns(c.tag) == "float_array" and c.text), None)
                    if fa is None or not fa.text:
                        continue
                    if sid in pos_source_ids:
                        arrays.append(fa.text)
                    elif "pos" in sid.lower():
                        fallback.append(fa.text)
            if not arrays:
                arrays = fallback or [
                    el.text
                    for el in root.iter()
                    if _strip_ns(el.tag) == "float_array" and el.text
                ]
            chunks: list[np.ndarray] = []
            for txt in arrays:
                vals = np.fromstring(txt, sep=" ", dtype=np.float64)
                if vals.size >= 3 and vals.size % 3 == 0:
                    chunks.append(vals.reshape(-1, 3))
            if chunks:
                pts = np.vstack(chunks)
    except (OSError, ValueError, ET.ParseError, struct.error):
        return None

    if pts is None or pts.size == 0:
        return None
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.size == 0:
        return None
    scaled = pts * np.asarray(scale, dtype=np.float64)
    mins = scaled.min(axis=0)
    maxs = scaled.max(axis=0)
    return (
        float(mins[0]),
        float(maxs[0]),
        float(mins[1]),
        float(maxs[1]),
        float(mins[2]),
        float(maxs[2]),
    )
