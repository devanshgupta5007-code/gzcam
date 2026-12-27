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
