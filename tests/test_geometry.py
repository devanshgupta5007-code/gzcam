"""Unit tests for gzcam.geometry."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gzcam.geometry import (
    _rpy_matrix,
    aabb_from_box,
    aabb_from_cylinder,
    aabb_from_sphere,
    compose_pose,
    load_heightmap,
    look_at_quat,
    mesh_local_aabb,
    overlap_3d,
    parse_geometry_aabb,
    parse_pose,
    parse_sdf_entities,
)


def _rotate_vec(q: tuple[float, float, float, float], v: tuple[float, float, float]) -> tuple[float, float, float]:
    """Rotate vector v by unit quaternion q = (x, y, z, w)."""
    qx, qy, qz, qw = q
    vx, vy, vz = v
    # t = 2 * cross(q_xyz, v)
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    # v' = v + qw * t + cross(q_xyz, t)
    return (
        vx + qw * tx + (qy * tz - qz * ty),
        vy + qw * ty + (qz * tx - qx * tz),
        vz + qw * tz + (qx * ty - qy * tx),
    )


@pytest.mark.parametrize(
    "cam,tgt",
    [
        ((0.0, 0.0, 0.0), (5.0, 0.0, 0.0)),
        ((0.0, 0.0, 0.0), (-5.0, 0.0, 0.0)),
        ((0.0, 0.0, 0.0), (0.0, 5.0, 0.0)),
        ((0.0, 0.0, 0.0), (0.0, -5.0, 0.0)),
        ((3.0, -4.0, 2.5), (-1.0, 2.0, 0.5)),
        ((0.0, 0.0, 10.0), (0.0, 0.0, 0.0)),  # straight down
        ((0.0, 0.0, 0.0), (0.0, 0.0, 10.0)),  # straight up
    ],
)
def test_look_at_quat_points_forward_x(cam, tgt):
    q = look_at_quat(cam, tgt)
    norm = math.sqrt(sum(c * c for c in q))
    assert norm == pytest.approx(1.0, abs=1e-6)

    fwd = _rotate_vec(q, (1.0, 0.0, 0.0))
    dx, dy, dz = tgt[0] - cam[0], tgt[1] - cam[1], tgt[2] - cam[2]
    d = math.sqrt(dx * dx + dy * dy + dz * dz)
    expected = (dx / d, dy / d, dz / d)
    assert fwd[0] == pytest.approx(expected[0], abs=1e-5)
    assert fwd[1] == pytest.approx(expected[1], abs=1e-5)
    assert fwd[2] == pytest.approx(expected[2], abs=1e-5)


def test_compose_pose_with_yaw():
    parent = (10.0, 2.0, 0.0, 0.0, 0.0, math.pi / 2.0)
    child = (1.0, 0.0, 0.5, 0.0, 0.0, 0.0)
    res = compose_pose(parent, child)
    assert res[0] == pytest.approx(10.0, abs=1e-6)
    assert res[1] == pytest.approx(3.0, abs=1e-6)
    assert res[2] == pytest.approx(0.5, abs=1e-6)


def test_parse_geometry_aabb_primitives():
    pose = parse_pose("1 2 3 0 0 0")

    box_el = ET.fromstring("<geometry><box><size>2 4 6</size></box></geometry>")
    bb, kind, size = parse_geometry_aabb(box_el, pose)
    assert kind == "box"
    assert size == (2.0, 4.0, 6.0)
    assert bb == pytest.approx((0.0, 2.0, 0.0, 4.0, 0.0, 6.0))

    cyl_el = ET.fromstring("<geometry><cylinder><radius>0.5</radius><length>2.0</length></cylinder></geometry>")
    bb_c, kind_c, _ = parse_geometry_aabb(cyl_el, pose)
    assert kind_c == "cylinder"
    assert bb_c == pytest.approx(aabb_from_cylinder(pose, 0.5, 2.0))

    sph_el = ET.fromstring("<geometry><sphere><radius>0.25</radius></sphere></geometry>")
    bb_s, kind_s, _ = parse_geometry_aabb(sph_el, pose)
    assert kind_s == "sphere"
    assert bb_s == pytest.approx(aabb_from_sphere(pose, 0.25))


def test_overlap_3d():
    a = aabb_from_box((0, 0, 0, 0, 0, 0), (2, 2, 2))
    b = aabb_from_box((1.5, 0, 0, 0, 0, 0), (2, 2, 2))
    c = aabb_from_box((5, 0, 0, 0, 0, 0), (2, 2, 2))
    ov_ab, (dx, dy, dz) = overlap_3d(a, b)
    assert ov_ab is True
    assert dx == pytest.approx(0.5)
    assert dy == pytest.approx(2.0)
    assert dz == pytest.approx(2.0)
    assert overlap_3d(a, c)[0] is False


def test_parse_sdf_entities(tmp_path: Path):
    sdf = tmp_path / "world.sdf"
    sdf.write_text(
        """<sdf version="1.9"><world name="demo">
        <include><name>chair_1</name><uri>model://chair</uri><pose>1 2 0.1 0 0 0</pose></include>
        <model name="building">
          <pose>10 0 0 0 0 0</pose>
          <link name="base">
            <pose>0 5 0 0 0 0</pose>
            <visual name="pillar_a"><pose>1 1 0.5 0 0 0</pose></visual>
          </link>
        </model>
        </world></sdf>""",
        encoding="utf-8",
    )
    ents = parse_sdf_entities(sdf)
    assert ents["chair_1"] == pytest.approx((1.0, 2.0, 0.1))
    assert ents["building"] == pytest.approx((10.0, 0.0, 0.0))
    assert ents["pillar_a"] == pytest.approx((11.0, 6.0, 0.5))


def test_load_heightmap_interpolation(tmp_path: Path):
    # Create an 8-bit 5x5 ramp image (left=0, right=255)
    arr = np.tile(np.linspace(0, 255, 5, dtype=np.uint8), (5, 1))
    hm_png = tmp_path / "hm.png"
    Image.fromarray(arr, mode="L").save(hm_png)

    hm_el = ET.fromstring(
        f"<heightmap><uri>{hm_png.name}</uri><size>10 10 4</size><pos>0 0 1</pos></heightmap>"
    )
    hm = load_heightmap(hm_el, (0, 0, 0, 0, 0, 0), base_dir=tmp_path)
    assert hm is not None
    assert hm.in_bounds(0.0, 0.0)
    assert not hm.in_bounds(10.0, 0.0)
    # At x=-5 -> 0 + pos_z(1) = 1.0; at x=0 -> 2 + 1 = 3.0; at x=+5 -> 4 + 1 = 5.0
    assert hm.z_at(-5.0, 0.0) == pytest.approx(1.0, abs=0.05)
    assert hm.z_at(0.0, 0.0) == pytest.approx(3.0, abs=0.05)
    assert hm.z_at(5.0, 0.0) == pytest.approx(5.0, abs=0.05)


def test_look_at_quat_coincident_returns_identity():
    assert look_at_quat((1.0, 2.0, 3.0), (1.0, 2.0, 3.0)) == (0.0, 0.0, 0.0, 1.0)


def test_compose_pose_3d_rotation_and_gimbal_lock():
    p = (0.0, 0.0, 0.0, 0.3, 0.4, 0.5)
    c = (0.0, 0.0, 0.0, -0.2, 0.7, -0.6)
    res = compose_pose(p, c)
    expected_m = np.asarray(_rpy_matrix(*p[3:])) @ np.asarray(_rpy_matrix(*c[3:]))
    got_m = np.asarray(_rpy_matrix(*res[3:]))
    assert np.allclose(got_m, expected_m, atol=1e-6)

    # Gimbal lock at pitch = +pi/2
    gl = compose_pose((0.0, 0.0, 0.0, 0.0, math.pi / 2.0, 0.4), (0.0, 0.0, 0.0, 0.2, 0.0, 0.0))
    gl_expected = np.asarray(_rpy_matrix(0.0, math.pi / 2.0, 0.4)) @ np.asarray(_rpy_matrix(0.2, 0.0, 0.0))
    assert np.allclose(np.asarray(_rpy_matrix(*gl[3:])), gl_expected, atol=1e-6)


def test_heightmap_guards_modes_and_parent_pose(tmp_path: Path):
    # 1x1 float heightmap with rotated parent pose
    p_f = tmp_path / "hm_f.tif"
    Image.fromarray(np.array([[0.5]], dtype=np.float32), mode="F").save(p_f)
    el = ET.fromstring(f"<heightmap><uri>{p_f.name}</uri><size>4 4 10</size><pos>1 0 2</pos></heightmap>")
    hm = load_heightmap(el, (0.0, 0.0, 1.0, 0.0, 0.0, math.pi / 2.0), base_dir=tmp_path)
    assert hm is not None
    assert hm.pos == pytest.approx((0.0, 1.0, 3.0), abs=1e-6)
    assert hm.z_at(0.0, 1.0) == pytest.approx(8.0, abs=1e-5)

    # Zero size returns None on load and pz on z_at
    zero_el = ET.fromstring(f"<heightmap><uri>{p_f.name}</uri><size>0 4 1</size></heightmap>")
    assert load_heightmap(zero_el, (0, 0, 0, 0, 0, 0), base_dir=tmp_path) is None
    hm.size = (0.0, 4.0, 10.0)
    assert hm.z_at(0.0, 0.0) == pytest.approx(3.0)

    # P, RGBA, LA modes load cleanly
    for mode, name in (("P", "p.png"), ("RGBA", "rgba.png"), ("LA", "la.png")):
        img_p = tmp_path / name
        Image.new("RGB", (2, 2), color=(255, 255, 255)).convert(mode).save(img_p)
        mel = ET.fromstring(f"<heightmap><uri>{name}</uri><size>2 2 1</size></heightmap>")
        mhm = load_heightmap(mel, (0, 0, 0, 0, 0, 0), base_dir=tmp_path)
        assert mhm is not None and mhm.z_at(0.0, 0.0) == pytest.approx(1.0, abs=0.05)


def test_mesh_local_aabb_formats(tmp_path: Path):
    import struct

    # Binary STL (1 triangle)
    bstl = tmp_path / "tri_bin.stl"
    header = b"solid binary_tricky".ljust(80, b"\x00")
    tri = struct.pack("<12fH", 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 2, 3, 0)
    bstl.write_bytes(header + struct.pack("<I", 1) + tri)
    assert mesh_local_aabb(bstl, (2.0, 1.0, 1.0)) == pytest.approx((0.0, 2.0, 0.0, 2.0, 0.0, 3.0))

    # ASCII STL
    astl = tmp_path / "tri_ascii.stl"
    astl.write_text(
        "solid s\nfacet normal 0 0 1\nouter loop\n"
        "vertex -1 0 0\nvertex 2 3 0\nvertex 0 0 4\nendloop\nendfacet\nendsolid s\n",
        encoding="utf-8",
    )
    assert mesh_local_aabb(astl) == pytest.approx((-1.0, 2.0, 0.0, 3.0, 0.0, 4.0))

    # OBJ
    obj = tmp_path / "box.obj"
    obj.write_text("v -1 -2 -3\nv 4 5 6\n", encoding="utf-8")
    assert mesh_local_aabb(obj) == pytest.approx((-1.0, 4.0, -2.0, 5.0, -3.0, 6.0))

    # Namespaced Collada DAE ignoring non-POSITION sources
    dae = tmp_path / "mesh.dae"
    dae.write_text(
        """<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema">
          <library_geometries><geometry id="g"><mesh>
            <source id="pos-src"><float_array id="p" count="6">0 0 -1 2 4 3</float_array></source>
            <source id="nrm-src"><float_array id="n" count="6">100 0 0 0 0 0</float_array></source>
            <vertices id="v"><input semantic="POSITION" source="#pos-src"/></vertices>
          </mesh></geometry></library_geometries>
        </COLLADA>""",
        encoding="utf-8",
    )
    assert mesh_local_aabb(dae) == pytest.approx((0.0, 2.0, 0.0, 4.0, -1.0, 3.0))
