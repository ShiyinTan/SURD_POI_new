"""Build the native event index into a temporary path before publishing it."""

import importlib
import os
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path


def build(name="global_stream"):
    """Build the pybind11 index locally. Avoid shipping a platform-specific binary."""
    if name not in ("global_stream", "kernel_field"):
        raise ValueError("Unknown native component")
    folder = Path(__file__).resolve().parent
    source = folder / (name + ".cpp")
    module = folder / ("_" + name + sysconfig.get_config_var("EXT_SUFFIX"))
    if module.exists() and module.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        return
    import shutil

    import pybind11

    if shutil.which(os.environ.get("CXX", "c++")) is None:
        raise RuntimeError("C++17 compiler missing. Install g++/build-essential or set CXX.")
    if not (Path(sysconfig.get_paths()["include"]) / "Python.h").is_file():
        raise RuntimeError("Python.h missing. Install matching Python development headers.")

    flags = [
        "-O3",
        "-std=c++17",
        "-fPIC",
        "-shared",
        "-I" + sysconfig.get_paths()["include"],
        "-I" + pybind11.get_include(),
    ]
    if sys.platform == "darwin":
        flags += ["-undefined", "dynamic_lookup"]
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        binary = Path(tmp) / module.name
        subprocess.run(
            [os.environ.get("CXX", "c++"), *flags, str(source), "-o", str(binary)], check=True
        )
        binary.replace(module)
    importlib.invalidate_caches()
