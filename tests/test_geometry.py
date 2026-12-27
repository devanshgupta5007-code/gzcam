"""Unit tests for gzcam.geometry."""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gzcam.geometry import (
    aabb_from_box,
    aabb_from_cylinder,
    aabb_from_sphere,
    compose_pose,
    load_heightmap,
    look_at_quat,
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
