"""Measure time and peak temporary storage for sample_scale_tiles on untuned inputs."""

import argparse
import statistics
from pathlib import Path

import torch

from bench import timed
from common import environment, setup, tensor_digest, write_json


@torch.inference_mode()
def run(args):
    setup()
    from exllamav3.modules.quant.exl3_lib.quantize import sample_scale_tiles

    results = {}
    for rows, cols in ((512, 512), (512, 2048), (2048, 2048), (4096, 16384), (896, 151936)):
        weight = torch.randn(rows, cols, device="cuda:0")
        sample_scale_tiles(weight)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        sample = sample_scale_tiles(weight)
        torch.cuda.synchronize()
        extra = torch.cuda.max_memory_allocated() - start
        digest = tensor_digest(sample)
        del sample
        inner = max(1, min(100, 100_000_000 // weight.numel()))
        _, _, times = timed(lambda weight=weight: sample_scale_tiles(weight), 9, inner)
        results[f"{rows}x{cols}"] = {"sample": digest, "bytes": extra, "ms": times, "inner": inner}
        print(rows, cols, round(statistics.median(times), 4), "ms", extra, "peak bytes")
        del weight
    write_json(args.output, {"environment": environment(), "cases": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args())
