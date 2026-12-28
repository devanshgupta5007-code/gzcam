"""URDF and Xacro preview world generation for `gzcam preview`."""

from __future__ import annotations

import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

from gzcam.config import sanitize_name
from gzcam.session import build_gz_cmd

_PREVIEW_WORLD_TEMPLATE = """<?xml version="1.0" ?>
<sdf version="1.9">
  <world name="gzcam_preview">
    <physics name="1ms" type="ignored">
      <max_step_size>0.001</max_step_size>
      <real_time_factor>1.0</real_time_factor>
    </physics>
    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 10 0 0 0</pose>
      <diffuse>0.9 0.9 0.9 1</diffuse>
      <specular>0.3 0.3 0.3 1</specular>
      <direction>-0.5 0.2 -0.9</direction>
    </light>
    <model name="ground_plane">
      <static>true</static>
      <link name="link">
        <collision name="col">
          <geometry><plane><normal>0 0 1</normal><size>40 40</size></plane></geometry>
        </collision>
        <visual name="vis">
          <geometry><plane><normal>0 0 1</normal><size>40 40</size></plane></geometry>
          <material>
            <ambient>0.72 0.74 0.76 1</ambient>
            <diffuse>0.78 0.80 0.82 1</diffuse>
          </material>
        </visual>
      </link>
    </model>
    {model_xml}
  </world>
</sdf>
"""


def _expand_xacro(xacro_path: Path, out_urdf: Path, launcher: list[str] | None = None) -> Path:
    cmd = [*(launcher or []), "xacro", str(xacro_path)]
    if not launcher and shutil.which("xacro") is None:
        raise RuntimeError(
            "gzcam: `xacro` command not found. Pass --launcher with your ROS 2 environment or convert to .urdf first."
        )
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30.0)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"gzcam: xacro failed ({proc.returncode}): {proc.stderr.strip()}")
    out_urdf.write_text(proc.stdout, encoding="utf-8")
    return out_urdf


def _urdf_to_sdf_model_xml(
    urdf_path: Path,
    launcher: list[str] | None = None,
) -> tuple[str, str]:
    """Convert a URDF file to an SDF <model> XML block and return (model_xml, model_name)."""
    cmd = build_gz_cmd(launcher, "sdf", "-p", str(urdf_path))
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30.0)
    if proc.returncode != 0 or "<model" not in proc.stdout:
        raise RuntimeError(
            f"gzcam: `gz sdf -p` failed for {urdf_path}: {proc.stderr.strip() or proc.stdout.strip()}"
        )
    xml_start = proc.stdout.find("<sdf")
    xml_text = proc.stdout[xml_start:] if xml_start != -1 else proc.stdout
    root = ET.fromstring(xml_text)
    model = root.find("model")
    if model is None:
        raise RuntimeError(f"gzcam: no <model> element produced from {urdf_path}")
    name = model.attrib.get("name") or urdf_path.stem
    model.attrib["name"] = name
    return ET.tostring(model, encoding="unicode"), name


def build_preview_world(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    launcher: list[str] | None = None,
) -> tuple[Path, str]:
    """Build a standalone preview SDF world wrapping a .urdf, .xacro, or model .sdf file.

    Returns (preview_world_sdf_path, model_name).
    """
    src = Path(input_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"gzcam: file not found: {src}")

    dest_dir = Path(out_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    suffixes = "".join(src.suffixes).lower()

    if suffixes.endswith(".xacro"):
        base_name = src.name.removesuffix(".xacro")
        if not base_name.lower().endswith(".urdf"):
            base_name = f"{Path(base_name).stem}.urdf"
        urdf_path = _expand_xacro(src, dest_dir / base_name, launcher=launcher)
        model_xml, model_name = _urdf_to_sdf_model_xml(urdf_path, launcher=launcher)
    elif src.suffix.lower() == ".urdf":
        model_xml, model_name = _urdf_to_sdf_model_xml(src, launcher=launcher)
    elif src.suffix.lower() == ".sdf":
        root = ET.parse(src).getroot()
        if root.find("world") is not None:
            # Already a full world SDF
            first_model = root.find("world/model")
            mname = first_model.attrib.get("name", src.stem) if first_model is not None else src.stem
            return src, mname
        model = root.find("model")
        if model is None:
            raise ValueError(f"gzcam: {src} contains neither <world> nor <model>")
        model_name = model.attrib.get("name") or src.stem
        model_xml = ET.tostring(model, encoding="unicode")
    else:
        raise ValueError(f"gzcam: unsupported preview file type '{src.name}' (use .urdf, .xacro, or .sdf)")

    world_sdf = dest_dir / f"preview_{sanitize_name(model_name, 'model')}.sdf"
    world_sdf.write_text(_PREVIEW_WORLD_TEMPLATE.format(model_xml=model_xml), encoding="utf-8")
    return world_sdf, model_name
