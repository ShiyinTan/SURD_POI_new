"""Export the public code and verified local data, excluding every historical experiment."""

import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]


def paths():
    for name in [
        ".gitignore",
        "README.md",
        "main.py",
        "audit_surd15.py",
        "reeval_field15.py",
        "ablate_field.py",
        "setup.sh",
        "requirements-ppt17.txt",

        "docs/usage_zh.md",
        "docs/architecture.svg",
        "tools/export_paper.py",
        "replay_data/DATA_SOURCES.txt",
        "replay_data/LICENSE-Apache-2.0.txt",
    ]:
        yield ROOT / name
    yield from sorted((ROOT / "configs").rglob("*.yaml"))
    for folder in ("surdpoi", "tests/paper"):
        for p in sorted((ROOT / folder).rglob("*")):
            if p.suffix in (".py", ".json", ".html", ".cpp", ".txt", ".csv") and p.is_file():
                yield p
    pinned = json.loads((ROOT / "surdpoi/reference/data.json").read_text())
    for city, info in pinned.items():
        for split, h in zip(("train", "validation", "test"), info["sha256"], strict=True):
            p = ROOT / "replay_data" / f"tab_{city}_{split}.parquet"
            if p.exists():
                if hashlib.sha256(p.read_bytes()).hexdigest() != h:
                    raise ValueError(f"Unexpected data in {p}")
                yield p


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "SURD_POI_15city.zip"
    items = list(paths())
    with ZipFile(out, "x") as z:
        for path in items:
            name = ZipInfo("SURD_POI/" + path.relative_to(ROOT).as_posix())
            name.external_attr = (0o100755 if path.name == "setup.sh" else 0o100644) << 16
            z.writestr(name, path.read_bytes(), compress_type=ZIP_DEFLATED)
    print(f"{out} · {len(items)} files")
