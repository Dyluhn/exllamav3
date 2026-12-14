"""Compare every binary16 pattern, promoted to float, at selected trellis boundaries."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common import environment, setup, tensor_digest, write_json


def inputs():
    raw = np.arange(65536, dtype=np.uint16).view(np.float16)
    values = torch.from_numpy(raw.astype(np.float32)).cuda()
    yield "constant", values[:, None].expand(-1, 256).contiguous()
    g = torch.Generator().manual_seed(15485863)
    base = torch.randn(65536, 256, generator=g).cuda()
    for pos in (0, 127, 128, 255):
        x = base.clone()
        x[:, pos] = values
        yield str(pos), x


@torch.inference_mode()
def compare(args):
    setup()
    from exllamav3.modules.quant.exl3_lib import quantize as q
    from testlib import trellis as ref

    rates = [1.5, 2.5, 3.5] if args.group == "fractional" else list(range(1, 9))
    reference = json.loads(args.baseline.read_text()) if args.baseline else None
    cases = {}
    for position, x in inputs():
        cases[position] = {"input": tensor_digest(x)}
        for k in rates:
            for book in ref.CODEBOOKS:
                if args.group == "fractional" and book != "mul1":
                    continue
                name = f"{k}-{book}"
                q.clear_temp_buffers()
                params = {"K": k, "mcg": book == "mcg", "mul1": book == "mul1"}
                y, ids = q.quantize_tiles(x, params)
                cases[position][name] = {"values": tensor_digest(y), "indices": tensor_digest(ids)}
                del y, ids
        print(position, len(cases[position]) - 1, "configurations")
    write_json(args.output, {"environment": environment(), "cases": cases})
    if reference:
        mismatches = [
            (pos, name)
            for pos, data in cases.items()
            for name, result in data.items()
            if result != reference["cases"][pos][name]
        ]
        assert not mismatches, mismatches
        assert cases == reference["cases"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("fractional", "integer"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    compare(parser.parse_args())
