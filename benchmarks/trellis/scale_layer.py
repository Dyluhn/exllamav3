"""Check sampler reproducibility through the full LDLQ, refit and pack sequence."""

import argparse
from pathlib import Path

import torch

from common import environment, setup, tensor_digest, write_json


def permutation_weight():
    generator = torch.Generator().manual_seed(6133)
    weight = torch.zeros((2048, 512))
    columns = torch.randperm(2048, generator=generator) % weight.shape[1]
    weight[torch.arange(len(weight)), columns] = 1
    return weight


@torch.inference_mode()
def run(args):
    setup()
    from exllamav3.modules.quant.exl3_lib import quantize as q

    device = torch.device("cuda:0")
    w = permutation_weight().to(device)
    results = []
    for _ in range(args.repeats):
        # Identical input and calibration for each call. The converter mutates both.
        hessian = {
            "H": torch.eye(len(w), device=device),
            "count": len(w),
            "device": device,
            "finalized": False,
        }
        params = {"K": 3.5, "mul1": True, "devices": [device], "seed": 19, "apply_out_scales": True}
        y, proxy, fields = q.quantize_exl3(w.clone(), hessian, params, return_weight_q=True)
        assert not params["q_fallback"]
        results.append(
            {
                "g_scale": float(params["g_scale"]),
                "proxy_error": float(proxy),
                "reconstruction": tensor_digest(y),
                "fields": {k: tensor_digest(v) for k, v in fields.items()},
            }
        )
    data = {"environment": environment(), "weight": tensor_digest(w), "results": results}
    write_json(args.output, data)
    for k in ("g_scale", "reconstruction"):
        print(k, len({r[k] for r in results}), "distinct values in", len(results), "runs")
    print("trellis", len({r["fields"]["trellis"] for r in results}))
    if args.require_stable:
        assert all(r == results[0] for r in results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, default=16)
    p.add_argument("--require-stable", action="store_true")
    run(p.parse_args())
