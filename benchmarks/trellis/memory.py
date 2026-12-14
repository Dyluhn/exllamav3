"""Measure incremental live CUDA/HIP allocations for an isolated Pythia MLP projection."""

import argparse
import gc
import json
from pathlib import Path

import torch
from safetensors import safe_open

from bench import DEVICE, MATRICES
from common import environment, file_digest, setup, tensor_digest, write_json


def clear(q):
    torch.cuda.synchronize()
    q.clear_temp_buffers()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return torch.cuda.memory_allocated()


@torch.inference_mode()
def run(args):
    setup()
    from exllamav3.modules.quant.exl3_lib import quantize as q

    assert file_digest(args.pythia) == "ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15"
    with safe_open(args.pythia, framework="pt") as f:
        w = f.get_tensor(f"gpt_neox.layers.0.{MATRICES[1]}.weight").T.contiguous().float().to(DEVICE)
    assert w.shape == (512, 2048)
    x = torch.randn((3072, len(w)), generator=torch.Generator().manual_seed(6254461))
    x += 0.25 * x.roll(1, dims=1)
    h = (x.T @ x).to(DEVICE)

    def convert(k):
        hessian = {"H": h.clone(), "finalized": False, "count": len(x), "device": DEVICE}
        qa = {
            "K": k,
            "mul1": True,
            "mcg": False,
            "seed": 1729,
            "devices": [DEVICE],
            "scaled_hessian": True,
            "apply_out_scales": None,
        }
        result = q.quantize_exl3(w.clone(), hessian, qa, True)
        assert not qa["q_fallback"]
        return result

    cases = {}
    for k in [1.5, 2.5, 3.5, *range(1, 9)]:
        clear(q)
        convert(k)
        start = clear(q)
        y, err, fields = convert(k)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - start
        checks = {
            "reconstruction": tensor_digest(y),
            "fields": {name: tensor_digest(v) for name, v in fields.items()},
            "error": float(err),
        }
        del fields, y
        torch.cuda.synchronize()
        cached = torch.cuda.memory_allocated()
        q.clear_temp_buffers()
        released = cached - torch.cuda.memory_allocated()
        assert 0 < released <= peak
        cases[str(k)] = {"peak": peak, "released": released, "checks": checks}
        print(k, "peak and released MiB", round(peak / 2**20, 2), round(released / 2**20, 2))
    write_json(args.output, {"environment": environment(), "cases": cases})
    if args.baseline:
        ref = json.loads(args.baseline.read_text())["cases"]
        assert cases.keys() == ref.keys()
        for k, data in cases.items():
            assert data["checks"] == ref[k]["checks"], k


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pythia", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--baseline", type=Path)
    run(p.parse_args())
