"""Check whether different choices among equal-RMS tiles change fitted scales."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from common import environment, setup, tensor_digest, write_json


def weights(levels):
    rows, cols = 128, 32
    rng = torch.Generator().manual_seed(764)
    signs = 2 * torch.randint(2, (rows * cols, 256), generator=rng) - 1
    index = torch.arange(rows * cols)
    amplitude = 1 + (index * 71 + 3) % levels
    tiles = signs * amplitude[:, None].float() * (1 / (1 << (levels.bit_length() - 1)))
    return tiles.view(rows, cols, 16, 16).transpose(1, 2).reshape(rows * 16, cols * 16).cuda()


@torch.inference_mode()
def run(args):
    setup()
    from exllamav3.modules.quant.exl3_lib import quantize as q

    params = {"K": 3.5, "mul1": True, "devices": [torch.device("cuda:0")]}
    results = {}
    for levels in (4096, 7, 1):
        weight = weights(levels)
        calls = Counter()
        scales = {}
        for _ in range(args.repeats):
            tiles = q.sample_scale_tiles(weight)
            key = tensor_digest(tiles)
            calls[key] += 1
            if key not in scales:
                sample = tiles * q.ldlq_drift(params["K"])
                scale, _ = q.g_scale_search_batch([sample], params)[0]
                scales[key] = scale
        unique = len(set(scales.values()))
        results[levels] = {
            "weight": tensor_digest(weight),
            "sample_sequences": len(calls),
            "fitted_scales": unique,
            "min": min(scales.values()),
            "max": max(scales.values()),
        }
        print(levels, results[levels])
        if levels == 4096 or args.require_stable:
            assert len(calls) == unique == 1
    write_json(args.output, {"environment": environment(), "repeats": args.repeats, "cases": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeats", type=int, default=64)
    parser.add_argument("--require-stable", action="store_true")
    run(parser.parse_args())
