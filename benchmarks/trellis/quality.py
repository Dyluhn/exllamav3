"""Compare two conversions under one unmodified reader, following eval/ppl.py."""

import argparse
import math
from contextlib import ExitStack
from pathlib import Path

import torch

from common import environment, file_digest, setup, tensor_digest, write_json


def checkpoint(path):
    return {f.name: file_digest(f) for f in path.iterdir() if f.is_file()}


@torch.inference_mode()
def run(args):
    setup()
    from exllamav3 import Config, Model, Tokenizer
    from exllamav3.util.measures import compute_target_log_probs

    assert file_digest(args.wiki) == "696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83"
    snapshots = [checkpoint(path) for path in (args.baseline, args.candidate)]
    configs = [Config.from_directory(str(path)) for path in (args.baseline, args.candidate)]
    tokenizer = Tokenizer.from_config(configs[0])
    vocab = tokenizer.actual_vocab_size
    tokens = tokenizer.encode(args.wiki.read_text(encoding="utf-8"))
    length = 2048
    rows = tokens.unfold(1, length, length)[0, : args.rows].contiguous()
    assert 0 < len(rows) == args.rows, f"Only {len(rows)} full rows available"

    stats = []
    differences = []
    with ExitStack() as stack:
        models = [Model.from_config(config) for config in configs]
        for model in models:
            model.load(device="cuda:0", max_output_size=length)
            stack.callback(model.unload)
        scores = [[], []]
        for i, row in enumerate(rows):
            ids = row[None]
            reference = None
            for model, result in zip(models, scores):
                output = model.forward(input_ids=ids, params={"attn_mode": "flash_attn_nc"})
                targets = ids[:, 1:].to(output.device)
                lp = compute_target_log_probs(output[:, :-1], targets, vocab)
                assert lp.numel() == length - 1 and torch.isfinite(lp).all()
                result.append(lp.cpu())
                logits = output[:, :, :vocab].contiguous()
                if reference is None:
                    reference = logits.clone()
                elif not torch.equal(reference.view(torch.uint8), logits.view(torch.uint8)):
                    differences.append(i)
                del output, logits
            del reference
            if i % 20 == 19:
                print(f"Scored {i + 1}/{len(rows)} rows")

    count = len(rows) * (length - 1)
    for values in scores:
        nll = -sum(row.sum().item() for row in values) / count
        stats.append(
            {"nll": nll, "perplexity": math.exp(nll), "target_log_probs": tensor_digest(torch.cat(values))}
        )
    data = {
        "reader": environment(),
        "tokens": tensor_digest(rows),
        "rows": len(rows),
        "length": length,
        "predictions": count,
        "vocab": vocab,
        "logits_checked": rows.numel() * vocab,
        "different_logit_rows": differences,
        "files": snapshots,
        "baseline": stats[0],
        "candidate": stats[1],
    }
    write_json(args.output, data)
    print(count, "predictions", stats, "rows with logit differences", len(differences))
    if not args.allow_differences:
        assert snapshots[0] == snapshots[1], "Checkpoint file hashes differ"
        assert not differences, "At least one logit differs"
        assert stats[0] == stats[1], "Target log probabilities differ"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("wiki", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, default=100)
    parser.add_argument("--allow-differences", action="store_true")
    run(parser.parse_args())
