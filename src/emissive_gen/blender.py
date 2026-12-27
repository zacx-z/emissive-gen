"""Locate and drive headless Blender for the pipeline's ``bpy`` scripts."""
from __future__ import annotations

import os
import glob
import re
import shutil
import subprocess
from typing import List, Optional

from .util import get_logger

BLENDER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "blender")

SCRIPTS = {
    "render": "render_rig.py",
    "bake": "bake_engine.py",
    "make_test_asset": "make_test_asset.py",
    "export_glb": "export_glb.py",
}

_MAC_CANDIDATES = [
    "/Applications/Blender.app/Contents/MacOS/Blender",
    os.path.expanduser("~/Applications/Blender.app/Contents/MacOS/Blender"),
]


class BlenderError(RuntimeError):
    pass


def find_blender(explicit: Optional[str] = None) -> str:
    """Resolve the Blender executable (flag > env BLENDER_PATH > PATH > common locations)."""
    candidates: List[str] = []
    if explicit:
        candidates.append(explicit)
    if os.environ.get("BLENDER_PATH"):
        candidates.append(os.environ["BLENDER_PATH"])
    which = shutil.which("blender")
    if which:
        candidates.append(which)
        # Homebrew wrappers exec the app bundle; resolve to the real binary for version checks.
        try:
            real = os.path.realpath(which)
            if os.path.isfile(real) and real.endswith("MacOS/Blender"):
                candidates.insert(0, real)
        except OSError:
            pass
    candidates.extend(_MAC_CANDIDATES)
    candidates.extend(sorted(glob.glob("/Applications/Blender*.app/Contents/MacOS/Blender"), reverse=True))
    candidates.extend(sorted(glob.glob(os.path.expanduser("~/Applications/Blender*.app/Contents/MacOS/Blender")), reverse=True))
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    raise BlenderError("Blender not found. Install Blender 4.2+ or pass --blender /path/to/blender (or set BLENDER_PATH).")


def blender_version(blender: Optional[str] = None) -> Optional[str]:
    exe = blender or find_blender()
    try:
        out = subprocess.run([exe, "--version"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"Blender (\d+\.\d+(?:\.\d+)?)", out)
    return m.group(1) if m else (out.strip().splitlines()[0] if out.strip() else None)


def script_path(name: str) -> str:
    try:
        return os.path.join(BLENDER_DIR, SCRIPTS[name])
    except KeyError:
        raise KeyError(f"Unknown Blender script '{name}'. Known: {sorted(SCRIPTS)}") from None


def run_blender(script: str, args: List[str], blender: Optional[str] = None, factory_startup: bool = True,
                log_path: Optional[str] = None, timeout: Optional[float] = None, quiet: bool = False) -> subprocess.CompletedProcess:
    """Run a pipeline script inside Blender's Python, streaming its output to the logger.

    Arguments after ``--`` are parsed by the script itself.
    """
    exe = find_blender(blender)
    cmd = [exe, "--background"]
    if factory_startup:
        cmd.append("--factory-startup")
    cmd += ["--python", script_path(script), "--"] + [str(a) for a in args]
    logger = get_logger()
    logger.debug("running: " + " ".join(cmd))
    log_fh = open(log_path, "a", encoding="utf-8") if log_path else None
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        tail: List[str] = []
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.rstrip("\n")
            if log_fh:
                log_fh.write(line + "\n")
            tail.append(line)
            if len(tail) > 60:
                tail.pop(0)
            if not quiet:
                if line.startswith("[blender]"):
                    logger.info("   " + line[len("[blender] "):])
                else:
                    logger.debug("   " + line)
        proc.wait(timeout=timeout)
    except FileNotFoundError as exc:
        raise BlenderError(f"Blender executable not found: {exe}") from exc
    finally:
        if log_fh:
            log_fh.close()
    if proc.returncode != 0 or any("Traceback (most recent call last)" in line for line in tail):
        # Blender can exit 0 after an unhandled Python exception in --background mode
        raise BlenderError(f"Blender script {script} failed (exit {proc.returncode}):\n" + "\n".join(tail))
    return proc
