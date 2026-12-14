"""Check integer fan-out and fractional primary-only dispatch with two visible GPUs."""

import argparse
import json
from pathlib import Path

import torch

from common import environment, tensor_digest, write_json


@torch.inference_mode()
def run(args):
    from exllamav3.modules.quant.exl3_lib import quantize as q

    assert __debug__ and torch.cuda.device_count() == 2
    cards = [torch.device("cuda", i) for i in range(2)]
    signals = {}
    for k in (*range(1, 9), 1.5, 2.5, 3.5):
        books = ("3inst", "mcg", "mul1") if isinstance(k, int) else ("mul1",)
        for book in books:
            q.clear_temp_buffers()
            params = {"K": k, "mcg": book == "mcg", "mul1": book == "mul1"}
            x = torch.randn(517, 256, generator=torch.Generator().manual_seed(int(2 * k)))
            x[:12].round_()
            x[260] = 0
            for devices in (cards, cards[::-1]):
                primary = devices[0]
                with torch.cuda.device(primary), torch.cuda.stream(torch.cuda.Stream(device=primary)):
                    batch = x.to(primary)
                    gold = q.quantize_tiles(batch, params)
                    for count, ratio in ((1, None), (65, None), (513, [1, 3]), (517, [3, 2])):
                        options = dict(params, devices=devices, device_ratios=ratio)
                        actual = q.quantize_tiles_multigpu(batch[:count], options)
                        assert all(torch.equal(a, b[:count]) for a, b in zip(actual, gold)), (k, book, count)
                    key = f"{k}-{book}-{primary.index}"
                    signals[key] = [tensor_digest(v) for v in gold]
        print(f"K={k} passed on both primary devices")
    assert len(signals) == 54
    if args.baseline:
        assert json.loads(args.baseline.read_text())["signals"] == signals
    write_json(args.output, {"environment": environment(), "signals": signals})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path)
    run(parser.parse_args())
