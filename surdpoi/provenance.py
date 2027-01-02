"""Minimal experiment snapshot. Never copy a working tree, secrets or datasets."""

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from importlib.metadata import version

from .config import ROOT, SOURCES
from .io import atomic, dump


def snapshot(out):
    files = [
        ROOT / "main.py",
        ROOT / "audit_surd15.py",
        ROOT / "reeval_field15.py",
        ROOT / "ablate_field.py",
        ROOT / "kernel_experiment.py",
        ROOT / "joint_kernel.py",
        ROOT / "audit_joint.py",
        *sorted((ROOT / "configs").rglob("*.yaml")),
        ROOT / "requirements-ppt17.txt",
        ROOT / "requirements-top1.txt",
        ROOT / "tools" / "tune_unified15_v5.sh",
        ROOT / "setup.sh",
    ]
    package = ROOT / "surdpoi"
    files.extend(
        sorted(
            path
            for path in package.rglob("*")
            if path.suffix in (".py", ".cpp", ".json", ".txt", ".csv", ".html") and path.is_file()
        )
    )
    manifest = {}
    with atomic(out / "source.zip") as tmp, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for source in files:
            name = source.relative_to(ROOT).as_posix()
            data = source.read_bytes()
            z.writestr(name, data)
            manifest[name] = hashlib.sha256(data).hexdigest()
    binary = shutil.which(os.environ.get("CXX", "c++"))
    compiler = (
        subprocess.run([binary, "--version"], capture_output=True, text=True) if binary else None
    )
    dump(
        out / "environment.json",
        dict(
            sources=manifest,
            raw_data=SOURCES,
            platform=platform.platform(),
            python=sys.version,
            compiler=compiler.stdout.splitlines()[:1] if compiler else None,
            threads={
                k: os.environ.get(k)
                for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
            },
            packages={
                k: version(k)
                for k in ("torch", "numpy", "scipy", "pandas", "pyarrow", "pybind11", "PyYAML")
            },
        ),
    )
