"""Download specific, revision-pinned data files or check an existing local copy."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


def check(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA256 mismatch for {path}")


def get(root, source, check_only):
    for name, digest in source["files"].items():
        path = root / name
        if check_only or path.exists():
            check(path, digest)
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{source['id']}/resolve/{source['revision']}/{name}"
        print(f"Fetching {path}", flush=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            part = Path(tmp) / path.name
            with urlopen(url, timeout=180) as response, part.open("xb") as f:
                shutil.copyfileobj(response, f, length=1024 * 1024)
            check(part, digest)
            part.rename(path)
    print("Verified", source["id"], source["revision"])


if __name__ == "__main__":
    sources = json.loads(Path(__file__).with_suffix(".json").read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("sources", choices=list(sources), nargs="+")
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    for key in args.sources:
        get(args.directory / key, sources[key], args.check_only)
