"""Shared setup for single-GPU EXL3 comparisons."""

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch


def file_digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def tensor_digest(x):
    raw = x.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
    return hashlib.sha256(raw).hexdigest()


def write_json(path, data):
    with Path(path).open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def setup():
    if not __debug__:
        raise RuntimeError("Run Python without -O so all comparison checks run")
    if torch.cuda.device_count() != 1:
        raise ValueError("Select exactly one device before launching Python")
    if torch.version.hip:
        assert os.environ["ROCBLAS_USE_HIPBLASLT"] == "0"
        assert os.environ["ROCBLAS_DEFAULT_ATOMICS_MODE"] == "0"
        torch.backends.cuda.preferred_blas_library("hipblas")
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(1)
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)


def environment():
    from exllamav3.ext import exllamav3_ext
    from exllamav3.modules.quant.exl3_lib import quantize

    props = torch.cuda.get_device_properties(0)
    return {
        "device": props.name,
        "arch": getattr(props, "gcnArchName", None),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "hip": torch.version.hip,
        "extension": file_digest(exllamav3_ext.__file__),
        "quantize_py": file_digest(quantize.__file__),
        "override": os.getenv("EXL3_QT_OPTIMIZED"),
    }
