"""Score two stock/candidate pairs against the source model in upstream eval/qbench.py."""

import argparse
import json
import math
import runpy
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from common import environment, file_digest, setup, tensor_digest, write_json
from quality import checkpoint


def run(args):
    setup()
    from exllamav3 import Config, Tokenizer

    root = args.root.resolve()
    root.mkdir(parents=True)
    assert file_digest(args.wiki) == "696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83"
    tokenizer = Tokenizer.from_config(Config.from_directory(str(args.source)))
    tokens = tokenizer.encode(args.wiki.read_text(encoding="utf-8"))
    ids = tokens.unfold(1, 2048, 2048)[0, :10].contiguous()
    assert ids.shape == (10, 2048)

    # qbench accepts token IDs through its trace interface. Shift by one token to score
    # all 2,047 predictions and all 2,048 next-token distributions in each held-out row.
    rows = [{"input_ids": row[:1], "response_ids": row[1:]} for row in ids.tolist()]
    write_json(root / "tokens.json", {"vocab_size": tokenizer.actual_vocab_size, "rows": rows})
    inputs = {
        "source": args.source.resolve(),
        "stock35": args.stock35.resolve(),
        "half35": args.half35.resolve(),
        "stock40": args.stock40.resolve(),
        "whole40": args.whole40.resolve(),
    }
    assert len(set(inputs.values())) == len(inputs)
    models = [
        {
            "label": name,
            "group": "reference" if name == "source" else "EXL3",
            "engine": "exllamav3",
            "source": str(path),
        }
        for name, path in inputs.items()
    ]
    project = {
        "test_trace": "tokens.json",
        "logit_cache": {"dir": "cache", "max_size_gb": 8},
        "noise_floor": False,
        "models": models,
        "output": {"results": "scores.json"},
    }
    write_json(root / "project.json", project)
    script = Path("eval/qbench.py").resolve(strict=True)
    sys.argv = [str(script), str(root / "project.json")]
    runpy.run_path(str(script), run_name="__main__")

    scores = json.loads((root / "scores.json").read_text())
    assert [row["label"] for row in scores] == list(inputs)
    result = {
        "reader": environment(),
        "qbench": file_digest(script),
        "source": file_digest(args.source / "model.safetensors"),
        "files": {key: checkpoint(path) for key, path in inputs.items() if key != "source"},
        "predictions": ids.shape[0] * (ids.shape[1] - 1),
        "distributions": ids.numel(),
        "tokens": tensor_digest(ids),
        "vocab": tokenizer.actual_vocab_size,
        "scores": {},
    }
    for row in scores:
        name = row.pop("label")
        row.pop("group")
        assert math.isfinite(row["ppl"]) and not row.get("nonfinite_share")
        result["scores"][name] = row

    # A fresh cache must contain a separate KL vector for every quantized checkpoint.
    cache = root / "cache" / "qbench"
    vectors = sorted(cache.glob("kl_*.safetensors"))
    assert len(vectors) == 4
    for vector in vectors:
        values = load_file(vector)["kl"]
        assert values.shape == (ids.numel(),) and torch.isfinite(values).all()
        key = vector.stem.removeprefix("kl_")
        stats = json.loads((cache / f"results_{key}.json").read_text())
        assert abs(values.mean().item() - stats["kld"]) < 1e-6
        matches = [k for k, v in result["scores"].items() if v == stats]
        assert matches in (["stock35", "half35"], ["stock40", "whole40"])
        result.setdefault("vectors", {}).setdefault(matches[0], []).append(tensor_digest(values))
    for a, b in (("stock35", "half35"), ("stock40", "whole40")):
        assert result["files"][a] == result["files"][b]
        assert result["scores"][a] == result["scores"][b]
        x, y = result["vectors"][a]
        assert x == y
    write_json(root / "comparison.json", result)
    print("Both pairs agree on every file, metric and KL value")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "wiki", "source", "stock35", "half35", "stock40", "whole40"):
        p.add_argument(arg, type=Path)
    run(p.parse_args())
