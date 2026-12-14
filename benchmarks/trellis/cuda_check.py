"""Check that the gfx1201 specializations leave CUDA device instructions unchanged."""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

TARGETS = ("75", "80", "86", "89", "90", "100", "120")
UNITS = "exllamav3/exllamav3_ext/quant/comp_units"


def sections(path):
    data = path.read_bytes()
    assert data[:6] == b"\x7fELF\x02\x01"
    lines = subprocess.check_output(["readelf", "-SW", path], stderr=subprocess.DEVNULL, text=True)
    kernels = {}
    for line in lines.splitlines():
        match = re.match(
            r"\s*\[\s*\d+\]\s+\.(text|nv\.constant\d+)\.(\S+)\s+PROGBITS\s+\S+\s+(\w+)\s+(\w+)", line
        )
        if not match:
            continue
        kind, name, start, length = match.groups()
        # The integer template adds a trailing boolean. It must be false on CUDA.
        assert "ELb1E" not in name
        name = name.replace("ELb0EEv", "EEv")
        parts = kernels.setdefault(name, {})
        start, length = int(start, 16), int(length, 16)
        payload = data[start : start + length]
        assert len(payload) == length and kind not in parts
        parts[kind] = {"bytes": length, "sha": hashlib.sha256(payload).hexdigest()}
    assert all(k.get("text", {}).get("bytes") for k in kernels.values())
    return kernels


def compile_unit(source, flags, count):
    with tempfile.TemporaryDirectory() as directory:
        cmd = ["nvcc", *flags, "--keep", "--keep-dir", directory, "-c", source, "-o", "test.o"]
        subprocess.run(cmd, check=True, cwd=directory)
        records = {}
        for path in sorted(Path(directory).glob("*.cubin")):
            target = re.search(r"(?:sm|compute)_(\d+)\.cubin$", path.name)[1]
            assert target not in records
            records[target] = sections(path)
            assert len(records[target]) == count
        assert records.keys() == set(TARGETS)
        return records


def summarize(records):
    digest = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    return {"kernels": sum(map(len, records.values())), "sha256": digest}


def compare(root, unit, tags, expected, flags):
    result = {}
    for tag in tags:
        records = compile_unit(root / tag / UNITS / unit, flags, expected)
        if tag == tags[0]:
            baseline = records
        for arch, kernels in records.items():
            assert kernels.keys() == baseline[arch].keys()
            for name, parts in kernels.items():
                assert parts == baseline[arch][name], (unit, tag, arch, name)
        result[tag] = summarize(records)
        print(unit, tag, result[tag], flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path, help="Clean trees from prepare.py --export")
    p.add_argument("output", type=Path)
    p.add_argument(
        "-I", dest="include", type=Path, action="append", required=True, help="Torch or CUDA headers"
    )
    args = p.parse_args()
    flags = [
        "-DC10_CUDA_NO_CMAKE_CONFIGURE_FILE",
        "--std=c++20",
        "-O3",
        "--use_fast_math",
        "-diag-suppress=20012",
    ]
    for path in args.include:
        flags.extend(["-I", str(path.resolve(strict=True))])
    for arch in TARGETS:
        flags.extend(["-gencode", f"arch=compute_{arch},code=sm_{arch}"])
    flags.extend(["-gencode", "arch=compute_120,code=compute_120"])
    root = args.src.resolve(strict=True)
    units = {}
    frac = "quantize_tiles_frac_inst.cu"
    # The packing change affects CUDA. Compare each pair with the same history layout.
    units[frac] = compare(root, frac, ["vanilla", "half"], 3, flags)
    units[frac].update(compare(root, frac, ["guard", "fast"], 3, flags))
    for k in range(1, 9):
        unit = f"quantize_tiles_inst_k{k}.cu"
        units[unit] = compare(root, unit, ["vanilla", "whole", "fast"], 8, flags)
    with args.output.open("x") as out:
        json.dump(units, out, indent=2, sort_keys=True)
        out.write("\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require Python without -O")
    main()
