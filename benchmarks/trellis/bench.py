"""Differential checks and warm timings for EXL3 tiles and Pythia projections."""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from common import environment, file_digest, setup, tensor_digest, write_json

DEVICE = torch.device("cuda:0")
MATRICES = ("attention.query_key_value", "mlp.dense_h_to_4h", "mlp.dense_4h_to_h")
BATCHES = (1, 17, 32, 33, 64, 96, 128, 131, 256, 513)


def timed(fn, repeats, inner=1):
    warm = fn()
    samples = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(inner):
            result = fn()
        torch.cuda.synchronize()
        samples.append(1000 * (time.perf_counter() - start) / inner)
    return warm, result, samples


def check_tiles(q, ref, params, book, count):
    k = params["K"]
    rng = np.random.default_rng(214382)
    x = rng.standard_normal((count, 256)).astype("float32")
    x[0] = 0
    x[1:8] = np.rint(x[1:8])
    x[8:24, 128:] = x[8:24, :128]
    x[24:40] *= 1e-6
    x[40:64] = ref.decode(ref.unpack(ref.random_packed(24, k, rng), k), book)
    t = torch.from_numpy(x).to(DEVICE)
    y, ids = q.quantize_tiles(t, params)
    assert torch.equal(y[40:64], t[40:64])
    raw = ids.cpu().numpy()
    assert ref.is_tail_biting(raw, k)
    assert np.array_equal(y.cpu().numpy(), ref.decode(raw, book))
    packed = q.pack_trellis(ids[None], params)[0]
    assert np.array_equal(packed.cpu().numpy(), ref.pack(raw, k))
    assert np.array_equal(raw.view(np.uint16), ref.unpack(packed.cpu().numpy(), k))
    for lo, hi in ((0, 1), (31, 34), (127, 130), (count - 3, count)):
        part, indices = q.quantize_tiles(t[lo:hi], params)
        assert torch.equal(y[lo:hi], part) and torch.equal(ids[lo:hi], indices)

    # No distortion or valid-path guarantee for these cases. Compare the exact
    # behavior of the two builds, including ties among infinite path costs.
    stress = rng.standard_normal((81, 256)).astype("float32")
    for i, value in enumerate((np.inf, -np.inf, np.nan, 65504, 1e-7, -1e5, 224, -300, 1e-16)):
        stress[9 * i] = value
        for j, pos in enumerate((0, 1, 127, 128, 191, 254, 255), 1):
            stress[9 * i + j, pos] = value
        stress[9 * i + 8, ::2] = value
    edge, words = q.quantize_tiles(torch.from_numpy(stress).to(DEVICE), params)
    assert np.array_equal(edge.cpu().numpy(), ref.decode(words.cpu().numpy(), book))
    hashes = {
        name: tensor_digest(v)
        for name, v in (
            ("input", t),
            ("y", y),
            ("ids", ids),
            ("packed", packed),
            ("stress_y", edge),
            ("stress_ids", words),
        )
    }
    times = {}
    for n in BATCHES:
        batch = t[:n]
        a, b, timings = timed(lambda batch=batch: q.quantize_tiles(batch, params), 5, max(1, 128 // n))
        for expected, first, last in zip((y, ids), a, b):
            assert torch.equal(expected[:n], first) and torch.equal(first, last)
        times[str(n)] = timings
    return hashes, times


def projection(q, ref, params, book, source, layer, repeats):
    with safe_open(source, framework="pt") as f:
        w = f.get_tensor(f"gpt_neox.layers.0.{layer}.weight").T.contiguous().float().to(DEVICE)
    rng = torch.Generator().manual_seed(6254461)
    x = torch.randn((3072, w.shape[0]), generator=rng)
    x += 0.25 * x.roll(1, dims=1)
    h = (x.T @ x).contiguous().to(DEVICE)

    def convert():
        hessian = {"H": h.clone(), "finalized": False, "count": len(x), "device": DEVICE}
        options = dict(params, seed=1729, devices=[DEVICE], scaled_hessian=True, apply_out_scales=None)
        result = q.quantize_exl3(w.clone(), hessian, options, True)
        assert not options["q_fallback"]
        return result

    warm, last, times = timed(convert, repeats)
    y, error, packed = last
    assert torch.equal(y, warm[0]) and error == warm[1] and packed.keys() == warm[2].keys()
    assert all(torch.equal(v, warm[2][k]) for k, v in packed.items())
    decoded = ref.dequant(packed["trellis"], packed["suh"], packed["svh"], params["K"], book)
    relative = torch.linalg.norm(decoded - y.cpu().double()) / torch.linalg.norm(decoded)
    assert relative < 0.003 and math.isfinite(error)
    return {
        "weight": tensor_digest(w),
        "hessian": tensor_digest(h),
        "reconstruction": tensor_digest(y),
        "reader": tensor_digest(decoded),
        "fields": {name: tensor_digest(value) for name, value in packed.items()},
        "error": float(error),
    }, times


@torch.inference_mode()
def run(args):
    setup()
    from exllamav3.modules.quant.exl3_lib import quantize as q
    from testlib import trellis as ref

    if args.pythia:
        assert file_digest(args.pythia) == "ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15"
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    rates = [1.5, 2.5, 3.5] if args.group == "fractional" else list(range(1, 9))
    cases = {}
    for k in rates:
        for cb, book in enumerate(ref.CODEBOOKS):
            if not isinstance(k, int) and book != "mul1":
                continue
            q.clear_temp_buffers()
            params = {"K": k, "mul1": book == "mul1", "mcg": book == "mcg"}
            buffers = (
                q.get_temp_buffers(DEVICE, k, 256, cb)
                if isinstance(k, int)
                else q.get_temp_buffers_frac(DEVICE, int(k))
            )
            scratch = sum(t.nbytes for t in buffers)
            del buffers
            checks, tile_ms = check_tiles(q, ref, params, book, args.tiles)
            matrix_ms = {}
            if args.pythia:
                for layer in MATRICES:
                    checks[layer], matrix_ms[layer] = projection(
                        q, ref, params, book, args.pythia, layer, args.repeats
                    )
            name = f"{k}-{book}"
            cases[name] = {"checks": checks, "scratch": scratch, "tile_ms": tile_ms, "matrix_ms": matrix_ms}
            if baseline:
                assert baseline["cases"][name]["checks"] == checks, f"Output changed for {name}"
            print(name, scratch // 2**20, "MiB", round(statistics.median(tile_ms["128"]), 3), "ms/128 tiles")
    write_json(args.output, {"environment": environment(), "tiles": args.tiles, "cases": cases})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("fractional", "integer"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--pythia", type=Path, help="EleutherAI/pythia-70m model.safetensors")
    parser.add_argument("--baseline", type=Path, help="Require exact agreement with this result")
    parser.add_argument("--tiles", type=int, default=4099)
    parser.add_argument("--repeats", type=int, default=3, help="Timed calls per projection after warmup")
    args = parser.parse_args()
    if args.tiles < max(BATCHES) or args.repeats < 1:
        parser.error("Need at least 513 tiles and one timed call")
    run(args)
