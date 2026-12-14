"""Measure cached integer scratch and compare the encoder with a stock build on the same GPU."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from testlib import trellis

from common import environment, setup, tensor_digest, write_json

DEVICE = torch.device("cuda:0")


def measure(q, ext, k, cb, length):
    q.get_temp_buffers.cache_clear()
    torch.cuda.empty_cache()
    params = {"K": k, "mcg": cb == 1, "mul1": cb == 2}
    optimized, wave = ext.quantize_tiles_scratch(0, k, params["mcg"], params["mul1"], length)
    torch.cuda.synchronize()
    start = torch.cuda.memory_allocated()
    costs, history = q.get_temp_buffers(DEVICE, k, length, cb)
    torch.cuda.synchronize()
    allocated = torch.cuda.memory_allocated() - start
    rows = history.shape[0]
    assert wave > 0 and rows > 0 and (optimized or costs.shape[0] == rows)
    assert allocated >= costs.nbytes + history.nbytes

    # Cross a wave boundary, then repeat the tail on its own to check scratch reuse.
    count = max(521, wave + 1)
    rng = np.random.default_rng(1967)
    x = rng.standard_normal((count, length), dtype=np.float32)
    x[0] = 0
    x[1:17] = np.rint(x[1:17])
    t = torch.from_numpy(x).to(DEVICE)
    y, indices = q.quantize_tiles(t, params)
    part, tail = q.quantize_tiles(t[-3:], params)
    assert torch.equal(part, y[-3:]) and torch.equal(tail, indices[-3:])
    words = indices.cpu().numpy().view(np.uint16)
    assert np.array_equal(words >> k, np.roll(words, 1, axis=1) & (0xFFFF >> k))
    assert np.array_equal(y.cpu().numpy(), trellis.decode(words, trellis.CODEBOOKS[cb]))
    hashes = {"input": tensor_digest(t), "values": tensor_digest(y), "indices": tensor_digest(indices)}
    if length == 256:
        packed = q.pack_trellis(indices[None], params)[0]
        assert np.array_equal(packed.cpu().numpy(), trellis.pack(words, k))
        hashes["packed"] = tensor_digest(packed)
    return {
        "optimized": optimized,
        "wave": wave,
        "rows": rows,
        "count": count,
        "scratch_bytes": costs.nbytes + history.nbytes,
        "allocated_bytes": allocated,
        "hashes": hashes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--generic", action="store_true", help="Force EXL3_QT_OPTIMIZED=0")
    parser.add_argument("--baseline", type=Path, help="Stock results for the same dispatch mode")
    args = parser.parse_args()
    if args.generic:
        os.environ["EXL3_QT_OPTIMIZED"] = "0"
    else:
        os.environ.pop("EXL3_QT_OPTIMIZED", None)
    setup()
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.quant.exl3_lib import quantize as q

    env = environment()
    previous = json.loads(args.baseline.read_text()) if args.baseline else None
    if previous:
        for key in ("device", "arch", "override", "torch", "hip", "cuda"):
            assert env[key] == previous["environment"][key], key
    configs = [(k, cb, 256) for k in range(1, 9) for cb in range(3)]
    configs += [(k, 2, 258) for k in range(1, 9)]
    configs += [(1, 2, 512), (3, 2, 1024), (6, 2, 4096), (7, 2, 4096)]
    cases = {}
    for k, cb, length in configs:
        key = f"{k}-{trellis.CODEBOOKS[cb]}-{length}"
        row = measure(q, ext, k, cb, length)
        if previous:
            ref = previous["cases"][key]
            for field in ("optimized", "wave", "count", "hashes"):
                assert row[field] == ref[field], (key, field)
            assert row["rows"] == min(ref["rows"], ref["wave"]), key
            assert row["scratch_bytes"] <= ref["scratch_bytes"], key
        print(key, row["rows"], "rows,", row["allocated_bytes"], "bytes", flush=True)
        cases[key] = row
    if previous:
        assert previous["cases"].keys() == cases.keys()
    write_json(args.output, {"environment": env, "cases": cases})


if __name__ == "__main__":
    main()
