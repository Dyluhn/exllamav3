"""Measure a stock EXL3 checkpoint against its source on identical WikiText rows."""

import argparse
import json
import math
from contextlib import ExitStack
from pathlib import Path

import torch

from common import environment, file_digest, setup, tensor_digest, write_json
from quality import checkpoint


def summarize(logp, hits):
    scores = torch.stack(logp).reshape(len(logp), -1)
    count = scores.numel()
    assert scores.shape == (len(logp), 2047) and torch.isfinite(scores).all()
    losses = [-row.sum().item() for row in scores]
    nll = sum(losses) / count
    return {
        "nll": nll,
        "perplexity": math.exp(nll),
        "hits": sum(hits),
        "predictions": count,
        "row_loss": losses,
        "row_hits": hits,
        "target_log_probs": tensor_digest(scores),
    }


@torch.inference_mode()
def score(args):
    setup()
    from exllamav3 import Config, Model, Tokenizer
    from exllamav3.util.measures import compute_kl_div, compute_target_log_probs

    manifest = json.loads(Path(__file__).with_name("inputs.json").read_text())[args.model]
    for name, expected in manifest["files"].items():
        assert file_digest(args.source / name) == expected, name
    assert file_digest(args.wiki) == "696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83"
    record = json.loads(args.record.read_text())
    files = checkpoint(args.quant)
    assert files == record["files"]
    cfg = [Config.from_directory(str(path)) for path in (args.source, args.quant)]
    encoded = []
    for config in cfg:
        tokenizer = Tokenizer.from_config(config)
        tokens = tokenizer.encode(args.wiki.read_text(encoding="utf-8"))
        encoded.append(
            (tokenizer.actual_vocab_size, tokens.unfold(1, 2048, 2048)[0, : args.rows].contiguous())
        )
    vocab, rows = encoded[0]
    assert encoded[1][0] == vocab and torch.equal(encoded[1][1], rows)
    assert rows.shape == (args.rows, 2048) and args.rows > 0

    probs, hits, divergences, matches = [[], []], [[], []], [], []
    with ExitStack() as stack:
        models = [Model.from_config(config) for config in cfg]
        for m in models:
            m.load(device="cuda:0", max_output_size=2048)
            stack.callback(m.unload)
        for i, row in enumerate(rows):
            logits = []
            best = []
            targets = row[None, 1:].cuda()
            for j, model in enumerate(models):
                y = model.forward(input_ids=row[None], params={"attn_mode": "flash_attn_nc"})
                logits.append(y)
                lp = compute_target_log_probs(y[:, :-1], targets, vocab)
                probs[j].append(lp.cpu())
                choice = y[:, :-1, :vocab].argmax(-1)
                hits[j].append((choice == targets).sum().item())
                best.append(choice)
                del y
            kl = compute_kl_div(logits[1], logits[0], vocab)
            assert kl.numel() == 2048 and torch.isfinite(kl).all()
            divergences.append(kl.cpu())
            matches.append((best[0] == best[1]).sum().item())
            del logits
            if i % 10 == 9:
                print(i + 1, "rows")
    kld = torch.stack(divergences).reshape(len(rows), -1)
    results = {
        "model": args.model,
        "input_revision": manifest["revision"],
        "files": files,
        "rates": record["rates"],
        "reader": environment(),
        "vocab": vocab,
        "tokens": tensor_digest(rows),
        "source": summarize(probs[0], hits[0]),
        "quant": summarize(probs[1], hits[1]),
        "kl_source_to_quant": kld.double().mean().item(),
        "first_ten_kl": kld[:10].mean().item(),
        "kl_digest": tensor_digest(kld),
        "kl_rows": kld.double().mean(dim=1).tolist(),
        "argmax_matches": matches,
        "argmax_share": sum(matches) / (len(rows) * 2047),
    }
    write_json(args.output, results)
    print(
        results["source"]["perplexity"],
        results["quant"]["perplexity"],
        results["kl_source_to_quant"],
        results["argmax_share"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["qwen", "tiny"])
    for name in ("source", "quant", "record", "wiki", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--rows", type=int, default=100)
    score(p.parse_args())
