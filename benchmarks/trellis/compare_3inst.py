"""Compare both gfx1201 encoder paths on each live tile batch of one Qwen conversion."""

import argparse
import os
import runpy
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from exllamav3.modules.quant.exl3_lib import quantize

from common import environment, file_digest, write_json
from convert_model import outputs


def compare(model, directory):
    if not __debug__ or torch.cuda.device_count() != 1:
        raise RuntimeError("Run without -O and select exactly one gfx1201 device")
    env = environment()
    assert env["arch"].split(":")[0] == "gfx1201" and env["override"] is None
    assert not any(
        key in os.environ
        for key in ("ROCBLAS_USE_HIPBLASLT", "ROCBLAS_DEFAULT_ATOMICS_MODE", "PYTHONHASHSEED")
    )
    directory.mkdir(parents=True)
    original = quantize.ext.quantize_tiles
    scratch = {}
    calls, tiles = Counter(), Counter()

    def checked(x, values, indices, costs, history, k, mcg, mul1):
        assert x.shape[1] == 256 and k in (4, 6) and not mcg and not mul1
        original(x, values, indices, costs, history, k, mcg, mul1)
        # The old gfx1201 dispatch uses the dense path at K=4 and the generic path at K=6.
        # Allocate separate scratch without touching the converter's cached buffers.
        os.environ["EXL3_QT_OPTIMIZED"] = "1" if k == 4 else "0"
        try:
            if k not in scratch:
                scratch[k] = quantize.get_temp_buffers.__wrapped__(x.device, k, 256, 0)
            other = torch.empty_like(values)
            ids = torch.empty_like(indices)
            original(x, other, ids, *scratch[k], k, mcg, mul1)
        finally:
            del os.environ["EXL3_QT_OPTIMIZED"]
        assert torch.equal(indices, ids), ("indices", k, calls[k])
        assert torch.equal(values.view(torch.int32), other.view(torch.int32)), ("values", k, calls[k])
        # Also check repeatability on the same input after reusing the candidate scratch.
        other.fill_(float("nan"))
        ids.zero_()
        original(x, other, ids, costs, history, k, mcg, mul1)
        assert torch.equal(indices, ids), ("repeat indices", k, calls[k])
        assert torch.equal(values.view(torch.int32), other.view(torch.int32)), ("repeat values", k, calls[k])
        calls[k] += 1
        tiles[k] += len(x)

    output = directory / "output"
    cmd = ["convert.py", "-i", str(model), "-w", str(directory / "work"), "-o", str(output)]
    cmd += ["-b", "4", "-cb", "3inst"]
    with patch.object(quantize.ext, "quantize_tiles", checked), patch.object(sys, "argv", cmd):
        runpy.run_path("convert.py", run_name="__main__")
    files, tensors, rates = outputs(output)
    assert len(tensors) == 629 and set(calls) == {4, 6}
    write_json(
        directory / "comparison.json",
        {
            "environment": env,
            "source": file_digest(model / "model.safetensors"),
            "files": files,
            "rates": rates,
            "calls": calls,
            "tiles": tiles,
            "script": file_digest(__file__),
        },
    )
    print("All indices and float bit patterns match", calls, tiles)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    compare(args.model, args.directory)
