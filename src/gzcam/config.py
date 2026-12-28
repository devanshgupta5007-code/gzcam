"""Configuration and XDG path helpers for gzcam and gzcheck."""

from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]


def sanitize_name(name: str, fallback: str = "item") -> str:
    """Sanitize a user/SDF identifier for safe single-segment filenames."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name.strip()).strip("._-")
    return cleaned or fallback


def get_config_path() -> Path:
    """Return the path to the user config file."""
    override = os.environ.get("GZCAM_CONFIG")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    return base / "gzcam" / "config.toml"


def get_cache_dir() -> Path:
    """Return the cache directory for session state and screenshots."""
    override = os.environ.get("GZCAM_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return base / "gzcam"


def get_state_file() -> Path:
    session = os.environ.get("GZCAM_SESSION", "").strip()
    if session:
        return get_cache_dir() / "sessions" / f"{sanitize_name(session, 'default')}.json"
    return get_cache_dir() / "state.json"


def get_shot_dir() -> Path:
    return get_cache_dir() / "shots"


@dataclass
class ProfileConfig:
    """A named world profile from config.toml."""

    name: str
    sdf: str
    launcher: list[str] = field(default_factory=list)
    cmd: list[str] = field(default_factory=list)
    cwd: str | None = None
    env: dict[str, str] = field(default_factory=dict)


@dataclass
class GzcamConfig:
    """Top-level configuration loaded from ~/.config/gzcam/config.toml."""

    launcher: list[str] = field(default_factory=list)
    backend: str = "auto"
    crop_sidebar: bool = True
    settle_time: float = 0.75
    profiles: dict[str, ProfileConfig] = field(default_factory=dict)
    extents: dict[str, tuple[float, float, float]] = field(default_factory=dict)


def parse_cmd_value(value: str | list[str] | None) -> list[str]:
    """Parse a command string or list of strings into argv tokens."""
    if not value:
        return []
    if isinstance(value, str):
        return shlex.split(value)
    return [str(x) for x in value]


def load_config(path: Path | None = None) -> GzcamConfig:
    """Load gzcam configuration from TOML if it exists, otherwise return defaults."""
    cfg_path = path or get_config_path()
    cfg = GzcamConfig()

    if cfg_path.is_file():
        with cfg_path.open("rb") as fh:
            raw: dict[str, Any] = tomllib.load(fh)

        cfg.launcher = parse_cmd_value(raw.get("launcher"))
        if "backend" in raw:
            cfg.backend = str(raw["backend"])
        if "crop_sidebar" in raw:
            cfg.crop_sidebar = bool(raw["crop_sidebar"])
        if "settle_time" in raw:
            cfg.settle_time = float(raw["settle_time"])

        for pname, pdata in (raw.get("profiles") or {}).items():
            if isinstance(pdata, str):
                cfg.profiles[pname] = ProfileConfig(
                    name=pname, sdf=os.path.expanduser(pdata)
                )
            elif isinstance(pdata, dict):
                sdf_val = os.path.expanduser(str(pdata.get("sdf", "")))
                cwd_val = pdata.get("cwd")
                cfg.profiles[pname] = ProfileConfig(
                    name=pname,
                    sdf=sdf_val,
                    launcher=parse_cmd_value(pdata.get("launcher")),
                    cmd=parse_cmd_value(pdata.get("cmd")),
                    cwd=os.path.expanduser(str(cwd_val)) if cwd_val else None,
                    env={str(k): str(v) for k, v in (pdata.get("env") or {}).items()},
                )

        for ename, evals in (raw.get("extents") or {}).items():
            if isinstance(evals, (list, tuple)) and len(evals) == 3:
                cfg.extents[str(ename)] = (
                    float(evals[0]),
                    float(evals[1]),
                    float(evals[2]),
                )

    env_launcher = os.environ.get("GZCAM_LAUNCHER")
    if env_launcher:
        cfg.launcher = parse_cmd_value(env_launcher)

    env_backend = os.environ.get("GZCAM_BACKEND")
    if env_backend:
        cfg.backend = env_backend.strip()

    return cfg


def resolve_target(target: str, cfg: GzcamConfig) -> tuple[str, ProfileConfig | None]:
    """Resolve a profile name or SDF file path into (abs_sdf_path, profile_or_none)."""
    if target in cfg.profiles:
        prof = cfg.profiles[target]
        return os.path.abspath(os.path.expanduser(prof.sdf)), prof
    return os.path.abspath(os.path.expanduser(target)), None
