"""Independently solve two EXL3 sweeps on CPU, or compare GPU results with the CPU digests."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from testlib import trellis

from common import environment, setup, tensor_digest, write_json


def boundary(cost):
    # The terminal tie order is reversed warp bits, reversed lane bits, then the strip index.
    reverse = np.array([int(f"{i:05b}"[::-1], 2) for i in range(32)])
    candidates = np.flatnonzero(cost == cost.min())
    order = np.lexsort((candidates // 1024, reverse[candidates % 32], reverse[(candidates // 32) % 32]))
    return int(candidates[order[0]])


def solve(tile, widths, table):
    """Use a full 16-bit window per destination. Each transition examines all 65536 windows."""
    n = len(tile)
    initial = 65536 >> int(widths[0])
    path = np.empty(n, dtype=np.uint16)
    history = [None] * n
    start = None
    for roll in (n // 2, 0):
        if start is None:
            prev = np.zeros(initial, dtype=np.float16)
        else:
            prev = np.full(initial, np.inf, dtype=np.float16)
            prev[start] = 0
        for i in range(n):
            r = (i + roll) % n
            dests = 65536 >> int(widths[(r + 1) % n])
            # Round the residual first. Square it and add the path cost with just one more rounding.
            delta = (table - float(tile[r])).astype(np.float16).astype(np.float64)
            cost = (delta * delta + np.repeat(prev, 1 << int(widths[r]))).astype(np.float16)
            # argmin takes the earliest window on a tie, independent of the kernel's lane layout.
            winner = cost.reshape(-1, dests).astype(np.float32).argmin(axis=0)
            history[r] = (winner * dests + np.arange(dests)).astype(np.uint16)
            prev = cost[history[r]]
        state = boundary(prev) if start is None else start
        assert np.isfinite(prev[state])
        for r in reversed(range(n - roll)):
            path[r] = history[r][state]
            state = int(path[r]) >> int(widths[r])
        if roll:
            start = state
        else:
            assert state == start
    return path


def inputs():
    rng = np.random.default_rng(144)
    tiles = rng.standard_normal((5, 256)).astype(np.float32)
    tiles[0] = 0
    tiles[1] = np.rint(tiles[1])
    tiles[2, 128:] = tiles[2, :128]
    tiles[3] *= 1e-5
    return tiles


def cpu(tiles, k, book):
    widths = trellis.step_widths(k)
    table = trellis.decode(np.arange(65536), book).astype(np.float64)
    paths = np.stack([solve(tile, widths, table) for tile in tiles.astype(np.float16)])
    assert trellis.is_tail_biting(paths, k)
    return paths, trellis.decode(paths, book).astype(np.float32), trellis.pack(paths, k)


def gpu(tiles, k, book):
    from exllamav3.modules.quant.exl3_lib import quantize as q

    q.get_temp_buffers.cache_clear()
    q.get_temp_buffers_frac.cache_clear()
    params = {"K": k, "mul1": book == "mul1", "mcg": book == "mcg"}
    # Repeat the tiles to exercise the large-batch path on the R9700.
    x = torch.from_numpy(tiles).cuda().repeat(16, 1)
    y, windows = q.quantize_tiles(x, params)
    packed = q.pack_trellis(windows[None], params)[0]
    for a in (windows, y, packed):
        assert torch.equal(a, a[: len(tiles)].repeat(16, 1))
    return [a[: len(tiles)].cpu().numpy() for a in (windows, y, packed)]


def run(args):
    ref = json.loads(args.baseline.read_text()) if args.baseline else None
    tiles = inputs()
    result = {"input": tensor_digest(torch.from_numpy(tiles)), "tiles": len(tiles), "cases": {}}
    if ref:
        setup()
        assert result["input"] == ref["input"]
        result["environment"] = environment()
    for book in trellis.CODEBOOKS:
        rates = [*range(1, 9), 1.5, 2.5, 3.5] if book == "mul1" else range(1, 9)
        for k in rates:
            key = f"{k}-{book}"
            arrays = (gpu if ref else cpu)(tiles, k, book)
            summary = {
                name: tensor_digest(torch.from_numpy(a))
                for name, a in zip(("windows", "values", "packed"), arrays)
            }
            if ref:
                assert summary == ref["cases"][key], key
            result["cases"][key] = summary
            print(key, summary["windows"][:16], flush=True)
    assert len(result["cases"]) == 27
    write_json(args.output, result)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Checks require Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, help="Run on one GPU and compare with a CPU result")
    run(parser.parse_args())
