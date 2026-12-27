"""Download only missing files. Verify raw bytes before caching or training."""

import hashlib
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from surdpoi.config import PARTS, REVISIONS, SOURCES

HASHES = {
    f"tab_{city}_{split}.parquet": h
    for city, v in SOURCES.items()
    for split, h in zip(PARTS, v["sha256"], strict=True)
}


def fetch(item):
    folder, city, split = item
    path = folder / f"tab_{city}_{split}.parquet"
    if path.is_file():
        print(f"Using local {path.name}", flush=True)
        return
    repo = "CRUISEResearchGroup/Massive-STEPS-" + city.title()
    url = f"https://huggingface.co/datasets/{repo}/resolve/{REVISIONS[city]}/tabular/{split}-00000-of-00001.parquet"
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        part = Path(tmp) / "download"
        subprocess.run(
            [
                "curl",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--retry",
                "2",
                "--max-time",
                "180",
                "-fsSL",
                url,
                "-o",
                str(part),
            ],
            check=True,
        )
        if hashlib.sha256(part.read_bytes()).hexdigest() != HASHES[path.name]:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")
        try:
            path.hardlink_to(part)
        except FileExistsError:
            if hashlib.sha256(path.read_bytes()).hexdigest() != HASHES[path.name]:
                raise
    print(f"Downloaded and verified {path.name}", flush=True)


def fetch_missing(raw, cities):
    raw = Path(raw)
    raw.mkdir(parents=True, exist_ok=True)
    jobs = [
        (raw, c, s)
        for c in sorted(set(cities))
        for s in ("train", "validation", "test")
        if not (raw / f"tab_{c}_{s}.parquet").is_file()
    ]
    if jobs:
        print(f"Fetching {len(jobs)} missing files in {raw}", flush=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(fetch, jobs))
    for city in cities:
        for split in PARTS:
            p = raw / f"tab_{city}_{split}.parquet"
            if hashlib.sha256(p.read_bytes()).hexdigest() != HASHES[p.name]:
                raise ValueError(f"Data fingerprint mismatch: {p}. Existing data left untouched.")
