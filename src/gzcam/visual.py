"""Visual utilities: before/after image diff, turntable GIF/MP4 stitching, and batch specs."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]


def render_diff(
    before_path: str | Path,
    after_path: str | Path,
    out_path: str | Path,
    *,
    amplify: float = 4.0,
) -> dict[str, float | str]:
    """Create a 3-panel BEFORE | AFTER | DIFF HEATMAP comparison image.

    Returns summary metrics (mean_abs_diff, max_abs_diff, changed_pct, out_path).
    """
    with Image.open(before_path) as im_a, Image.open(after_path) as im_b:
        a_rgb = im_a.convert("RGB")
        b_rgb = im_b.convert("RGB")
        if b_rgb.size != a_rgb.size:
            b_rgb = b_rgb.resize(a_rgb.size, Image.Resampling.LANCZOS)

        arr_a = np.asarray(a_rgb, dtype=np.float32)
        arr_b = np.asarray(b_rgb, dtype=np.float32)

    diff = np.abs(arr_a - arr_b)
    gray_diff = diff.mean(axis=2)
    mean_abs = float(gray_diff.mean())
    max_abs = float(gray_diff.max())
    changed_pct = float((gray_diff > 5.0).mean() * 100.0)

    # Build red/orange heat overlay over dimmed after image
    heat = np.clip(gray_diff * amplify, 0.0, 255.0)
    base = arr_b * 0.35
    heat_rgb = np.stack(
        [
            np.clip(base[:, :, 0] + heat, 0.0, 255.0),
            np.clip(base[:, :, 1] + heat * 0.35, 0.0, 255.0),
            np.clip(base[:, :, 2] * 0.6, 0.0, 255.0),
        ],
        axis=2,
    ).astype(np.uint8)
    heat_im = Image.fromarray(heat_rgb, mode="RGB")

    # Resize panels to uniform width for clean side-by-side layout
    pw = min(640, a_rgb.width)
    ph = max(1, int(a_rgb.height * (pw / a_rgb.width)))
    panels = [
        (a_rgb.resize((pw, ph), Image.Resampling.LANCZOS), "BEFORE"),
        (b_rgb.resize((pw, ph), Image.Resampling.LANCZOS), "AFTER"),
        (
            heat_im.resize((pw, ph), Image.Resampling.LANCZOS),
            f"DIFF  mean={mean_abs:.1f}  changed={changed_pct:.1f}%",
        ),
    ]

    canvas = Image.new("RGB", (pw * 3, ph), color=(18, 22, 28))
    for i, (panel, label) in enumerate(panels):
        draw = ImageDraw.Draw(panel)
        bw = max(120, 8 * len(label) + 16)
        draw.rectangle((0, 0, bw, 26), fill=(18, 22, 28))
        draw.text((8, 6), label, fill=(245, 245, 245))
        canvas.paste(panel, (i * pw, 0))

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest)
    return {
        "out_path": str(dest),
        "mean_abs_diff": round(mean_abs, 3),
        "max_abs_diff": round(max_abs, 3),
        "changed_pct": round(changed_pct, 2),
    }


def stitch_turntable(
    frame_paths: list[str | Path],
    out_path: str | Path,
    *,
    fps: int = 8,
    width: int = 800,
) -> str:
    """Stitch a sequence of PNG frames into an animated GIF or MP4 turntable."""
    if not frame_paths:
        raise ValueError("gzcam: no frames to stitch")

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ext = dest.suffix.lower()

    if ext == ".mp4":
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError(
                "gzcam: ffmpeg is required for .mp4 output (or use a .gif output path)."
            )
        list_file = dest.parent / f".gzcam_frames_{dest.stem}.txt"
        try:
            lines = []
            dur = 1.0 / max(1, fps)
            for fp in frame_paths:
                esc = str(Path(fp).resolve()).replace("'", "'\\''")
                lines.append(f"file '{esc}'\nduration {dur:.4f}\n")
            last_esc = str(Path(frame_paths[-1]).resolve()).replace("'", "'\\''")
            lines.append(f"file '{last_esc}'\n")
            list_file.write_text("".join(lines), encoding="utf-8")
            try:
                subprocess.run(
                    [
                        ffmpeg,
                        "-y",
                        "-f",
                        "concat",
                        "-safe",
                        "0",
                        "-i",
                        str(list_file),
                        "-vf",
                        f"scale={width}:-2:flags=lanczos",
                        "-pix_fmt",
                        "yuv420p",
                        str(dest),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=120.0,
                )
            except subprocess.CalledProcessError as exc:
                err = (exc.stderr or "").strip()
                raise RuntimeError(f"gzcam: ffmpeg failed ({exc.returncode}): {err}") from exc
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("gzcam: ffmpeg timed out after 120s") from exc
        finally:
            if list_file.exists():
                list_file.unlink()
        return str(dest)

    # Default: animated GIF via Pillow (zero external binaries needed)
    frames: list[Image.Image] = []
    for fp in frame_paths:
        with Image.open(fp) as im:
            rgb = im.convert("RGB")
            h = max(1, int(rgb.height * (width / rgb.width)))
            frames.append(rgb.resize((width, h), Image.Resampling.LANCZOS))

    duration_ms = max(20, int(1000 / max(1, fps)))
    frames[0].save(
        dest,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    return str(dest)


def load_batch_spec(spec_path: str | Path) -> list[dict[str, Any]]:
    """Load a TOML or JSON batch viewpoints file.

    Expected schema:
      [[views]]
      name = "front"
      mode = "look"          # look | entity | top
      cam = [4.0, -3.0, 2.5]
      at = [0.0, 0.0, 0.8]
    """
    path = Path(spec_path)
    if not path.is_file():
        raise FileNotFoundError(f"gzcam: batch spec not found: {path}")

    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
    else:
        with path.open("rb") as fh:
            raw = tomllib.load(fh)

    views = raw.get("views") if isinstance(raw, dict) else raw
    if not isinstance(views, list) or not views:
        raise ValueError(f"gzcam: batch spec {path} must define a non-empty 'views' list")
    return views
