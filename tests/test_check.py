"""Unit tests for gzcam.check (gzcheck)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from gzcam.check import audit_sdf
from gzcam.check import main as check_main


def test_clean_world_passes(tmp_path: Path):
    tex = tmp_path / "floor.png"
    Image.new("RGB", (4, 4), color=(120, 120, 120)).save(tex)

    sdf = tmp_path / "clean.sdf"
    sdf.write_text(
        f"""<sdf version="1.9"><world name="clean">
        <model name="room">
          <link name="link">
            <visual name="floor_slab">
              <pose>0 0 -0.05 0 0 0</pose>
              <geometry><box><size>10 10 0.1</size></box></geometry>
              <material><pbr><metal><albedo_map>file://{tex}</albedo_map></metal></pbr></material>
            </visual>
            <visual name="north_wall">
              <pose>0 4.9 1.25 0 0 0</pose>
              <geometry><box><size>10 0.2 2.5</size></box></geometry>
            </visual>
          </link>
        </model>
        <model name="crate">
          <pose>0 0 0.5 0 0 0</pose>
          <link name="body">
            <visual name="crate_vis">
              <geometry><box><size>0.6 0.6 1.0</size></box></geometry>
            </visual>
          </link>
        </model>
        </world></sdf>""",
        encoding="utf-8",
    )
    report = audit_sdf(sdf)
    assert report.slabs == 1
    assert report.walls == 1
    assert report.issue_count == 0
    assert check_main([str(sdf)]) == 0


def test_detects_missing_texture_and_z_fighting(tmp_path: Path):
    sdf = tmp_path / "zfight.sdf"
    sdf.write_text(
        """<sdf version="1.9"><world name="zfight">
        <model name="room">
          <link name="link">
            <visual name="floor_slab">
              <pose>0 0 -0.05 0 0 0</pose>
              <geometry><box><size>10 10 0.1</size></box></geometry>
              <material><pbr><metal><albedo_map>file:///nonexistent/missing_tex.png</albedo_map></metal></pbr></material>
            </visual>
            <visual name="flush_wall">
              <pose>0 0 -0.5 0 0 0</pose>
              <geometry><box><size>4 0.2 1.0</size></box></geometry>
            </visual>
          </link>
        </model>
        </world></sdf>""",
        encoding="utf-8",
    )
    report = audit_sdf(sdf)
    kinds = {i.kind for i in report.issues}
    assert "MISSING_TEX" in kinds
    assert "Z_FIGHT" in kinds
    assert check_main([str(sdf)]) == 1


def test_detects_floating_and_wall_clip_using_sdf_primitives(tmp_path: Path):
    # Create an included local model with a cylinder geometry (not in any hardcoded dict)
    inc_dir = tmp_path / "custom_barrel"
    inc_dir.mkdir()
    (inc_dir / "model.sdf").write_text(
        """<sdf version="1.9"><model name="custom_barrel">
          <link name="link">
            <collision name="col">
              <pose>0 0 0.5 0 0 0</pose>
              <geometry><cylinder><radius>0.4</radius><length>1.0</length></cylinder></geometry>
            </collision>
          </link>
        </model></sdf>""",
        encoding="utf-8",
    )

    sdf = tmp_path / "clip.sdf"
    sdf.write_text(
        f"""<sdf version="1.9"><world name="clip">
        <model name="room">
          <link name="link">
            <visual name="floor_slab">
              <pose>0 0 -0.05 0 0 0</pose>
              <geometry><box><size>10 10 0.1</size></box></geometry>
            </visual>
            <visual name="east_wall">
              <pose>4.9 0 1.25 0 0 0</pose>
              <geometry><box><size>0.2 10 2.5</size></box></geometry>
            </visual>
          </link>
        </model>
        <include>
          <name>floating_barrel</name>
          <uri>file://{inc_dir}</uri>
          <pose>0 0 0.5 0 0 0</pose>
        </include>
        <include>
          <name>clipped_barrel</name>
          <uri>file://{inc_dir}</uri>
          <pose>4.7 0 0.0 0 0 0</pose>
        </include>
        </world></sdf>""",
        encoding="utf-8",
    )
    report = audit_sdf(sdf)
    kinds = [i.kind for i in report.issues]
    assert "GROUNDING" in kinds
    assert "WALL_CLIP" in kinds


def test_heightmap_grounding_and_custom_extents(tmp_path: Path, capsys):
    # Flat heightmap at z = 2.0m (all pixels = 255 with size_z = 2.0)
    hm_png = tmp_path / "flat_hm.png"
    Image.fromarray(np.full((9, 9), 255, dtype=np.uint8), mode="L").save(hm_png)

    sdf = tmp_path / "terrain.sdf"
    sdf.write_text(
        f"""<sdf version="1.9"><world name="terrain">
        <model name="ground">
          <link name="link">
            <visual name="hm_vis">
              <geometry>
                <heightmap>
                  <uri>{hm_png.name}</uri>
                  <size>20 20 2.0</size>
                  <pos>0 0 0</pos>
                </heightmap>
              </geometry>
            </visual>
          </link>
        </model>
        <include>
          <name>ok_prop</name>
          <uri>model://SomeProp</uri>
          <pose>0 0 2.0 0 0 0</pose>
        </include>
        <include>
          <name>sunk_prop</name>
          <uri>model://SomeProp</uri>
          <pose>2 2 1.2 0 0 0</pose>
        </include>
        </world></sdf>""",
        encoding="utf-8",
    )
    ext_file = tmp_path / "extents.json"
    ext_file.write_text(json.dumps({"SomeProp": [0.5, 0.5, 0.5]}), encoding="utf-8")

    rc = check_main([str(sdf), "--extents", str(ext_file), "--json"])
    assert rc == 1
    out = json.loads(capsys.readouterr().out)
    assert out["heightmaps"] == 1
    assert out["issue_count"] == 1
    assert out["issues"][0]["kind"] == "GROUNDING"
    assert "sunk_prop" in out["issues"][0]["message"]


def test_nested_inertials_and_static_ancestor_skip(tmp_path: Path):
    sdf = tmp_path / "inertials.sdf"
    sdf.write_text(
        """<sdf version="1.9"><world name="w">
        <model name="static_parent">
          <static>true</static>
          <model name="nested_in_static">
            <link name="l"><inertial><mass>0</mass></inertial></link>
          </model>
        </model>
        <model name="dyn_parent">
          <model name="missing_fields">
            <link name="l"><inertial/></link>
          </model>
          <model name="bad_eig">
            <link name="l"><inertial>
              <mass>1.0</mass>
              <inertia><ixx>1</ixx><iyy>1</iyy><izz>1</izz><ixy>1.5</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
            </inertial></link>
          </model>
          <model name="nan_mass">
            <link name="l"><inertial>
              <mass>nan</mass>
              <inertia><ixx>1</ixx><iyy>1</iyy><izz>1</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia>
            </inertial></link>
          </model>
        </model>
        </world></sdf>""",
        encoding="utf-8",
    )
    report = audit_sdf(sdf)
    msgs = [i.message for i in report.issues if i.kind == "BAD_INERTIA"]
    assert not any("nested_in_static" in m for m in msgs)
    assert any("missing_fields/l: missing <mass>" in m for m in msgs)
    assert any("missing_fields/l: missing <inertia>" in m for m in msgs)
    assert any("bad_eig/l" in m for m in msgs)
    assert any("nan_mass/l" in m for m in msgs)


def test_rotated_box_classification_mesh_include_audit_and_ignore(tmp_path: Path):
    inc_dir = tmp_path / "mesh_prop"
    inc_dir.mkdir()
    (inc_dir / "box.obj").write_text(
        "v -0.2 -0.2 0.1\nv 0.2 0.2 0.9\n",
        encoding="utf-8",
    )
    (inc_dir / "model.sdf").write_text(
        """<sdf version="1.9"><model name="mesh_prop">
          <pose>0 0 0.05 0 0 0</pose>
          <link name="link">
            <visual name="v">
              <geometry><mesh><uri>box.obj</uri><scale>1 1 2</scale></mesh></geometry>
              <material><pbr><metal><albedo_map>nope.png</albedo_map></metal></pbr></material>
            </visual>
          </link>
        </model></sdf>""",
        encoding="utf-8",
    )
    sdf = tmp_path / "world.sdf"
    sdf.write_text(
        f"""<sdf version="1.9"><world name="w">
        <model name="room"><static>true</static><link name="link">
          <visual name="rotated_slab">
            <pose>0 0 -0.05 1.5707963 0 0</pose>
            <geometry><box><size>10 0.1 10</size></box></geometry>
          </visual>
        </link></model>
        <include><name>p1</name><uri>file://{inc_dir}</uri><pose>0 0 -0.25 0 0 0</pose></include>
        <include><name>p2</name><uri>file://{inc_dir}</uri><pose>2 0 -0.25 0 0 0</pose></include>
        </world></sdf>""",
        encoding="utf-8",
    )
    # p1/p2 bottom z = -0.25 + (0.05 + 0.1*2) = 0.0 -> grounded!
    report = audit_sdf(sdf)
    assert report.slabs == 1
    assert [i.kind for i in report.issues] == ["MISSING_TEX"]
    assert report.issues[0].severity == "error"

    ignored = audit_sdf(sdf, ignore_kinds={"missing_tex"})
    assert ignored.issue_count == 0
    assert check_main([str(sdf), "--ignore", "MISSING_TEX,Z_FIGHT"]) == 0


def test_check_main_catches_bad_config_and_extents(tmp_path: Path, capsys):
    bad_ext = tmp_path / "bad.json"
    bad_ext.write_text("{not json", encoding="utf-8")
    sdf = tmp_path / "w.sdf"
    sdf.write_text('<sdf version="1.9"><world name="w"/></sdf>', encoding="utf-8")
    assert check_main([str(sdf), "--extents", str(bad_ext)]) == 2
    assert capsys.readouterr().err

    bad_cfg = tmp_path / "bad.toml"
    bad_cfg.write_text("= invalid toml", encoding="utf-8")
    assert check_main([str(sdf), "--config", str(bad_cfg)]) == 2
