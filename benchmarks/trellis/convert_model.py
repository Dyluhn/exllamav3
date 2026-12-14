"""Time a stock convert.py invocation from its checkout and fingerprint the result."""

import argparse
import collections
import contextlib
import itertools
import os
import runpy
import sys
import threading
import time
from pathlib import Path

import torch
from safetensors import safe_open

from common import environment, file_digest, setup, tensor_digest, write_json


@contextlib.contextmanager
def power_samples():
    """Optionally sample the selected AMDGPU board's power1_average, in microwatts."""
    sensor = os.environ.get("AMDGPU_POWER")
    points = []
    if not sensor:
        yield points
        return
    path = Path(sensor)
    stop = threading.Event()

    def read():
        points.append((time.perf_counter(), int(path.read_text()) / 1e6))

    def sample():
        while not stop.wait(0.25):
            read()

    read()
    worker = threading.Thread(target=sample)
    worker.start()
    try:
        yield points
    finally:
        stop.set()
        worker.join()
        read()


def energy(points, start, end):
    seconds = [min(max(t, start), end) - start for t, _ in points]
    watts = [p for _, p in points]
    intervals = [b - a for a, b in itertools.pairwise(seconds)]
    if max(intervals) > 2:
        raise ValueError("Gap in power samples")
    joules = sum(dt * (a + b) / 2 for dt, a, b in zip(intervals, watts, watts[1:]))
    return {"watt_hours": joules / 3600, "samples": len(points), "max_gap_s": max(intervals)}


def outputs(path):
    tensors = {}
    rates = collections.Counter()
    for shard in sorted(path.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as f:
            for name in sorted(f.keys()):
                assert name not in tensors
                x = f.get_tensor(name)
                tensors[name] = [str(x.dtype), list(x.shape), tensor_digest(x)]
                if name.endswith(".trellis"):
                    assert x.ndim == 3 and x.element_size() == 2
                    rates[str(x.shape[-1] / 16)] += x.shape[0] * x.shape[1] * 256
    assert tensors and rates
    files = {f.name: file_digest(f) for f in path.iterdir() if f.is_file()}
    return files, tensors, rates


def convert(args):
    setup()
    exe = Path("convert.py").resolve(strict=True)
    source = args.model.resolve(strict=True)
    source_sha = (
        file_digest(source / "model.safetensors") if (source / "model.safetensors").is_file() else None
    )
    root = args.run.resolve()
    root.mkdir(parents=True)
    output = root / "output"
    opts = [
        "-d",
        "0",
        "-b",
        str(args.bits),
        "-cr",
        str(args.rows),
        "-cc",
        str(args.columns),
        "-cb",
        "mul1",
        "-cpi",
        "3600",
    ]
    if args.recipe:
        opts += ["--recipe", str(args.recipe.resolve(strict=True))]
    if args.max_module is not None:
        opts += ["--max_module", str(args.max_module)]
    sys.argv = [str(exe), "-i", str(source), "-o", str(output), "-w", str(root / "work")] + opts
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with power_samples() as points:
        start = time.perf_counter()
        try:
            runpy.run_path(str(exe), run_name="__main__")
        except SystemExit as exc:
            if exc.code not in (0, None):
                raise
        torch.cuda.synchronize()
        end = time.perf_counter()

    record = {
        "environment": environment(),
        "bits": args.bits,
        "rows": args.rows,
        "columns": args.columns,
        "recipe": file_digest(args.recipe) if args.recipe else None,
        "max_module": args.max_module,
        "elapsed_s": end - start,
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "converter": file_digest(exe),
        "source_config": file_digest(source / "config.json"),
        "source_weights": source_sha,
    }
    if points:
        record["board"] = energy(points, start, end)
        write_json(root / "power.json", [[t - start, p] for t, p in points])
    if args.max_module is not None:
        output = root / "work" / "qtensors"
    files, tensors, rates = outputs(output)
    record["rates"] = rates
    record["files"] = files
    record["tensor_count"] = len(tensors)
    write_json(root / "tensors.json", tensors)
    record["tensor_manifest"] = file_digest(root / "tensors.json")
    write_json(root / "result.json", record)
    print(f"Converted {len(tensors)} tensors in {end - start:.2f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--bits", type=float, default=3.5)
    parser.add_argument("--rows", type=int, default=250)
    parser.add_argument("--columns", type=int, default=2048)
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--max-module", type=int, help="Stop at this module index (partial conversion)")
    convert(parser.parse_args())
