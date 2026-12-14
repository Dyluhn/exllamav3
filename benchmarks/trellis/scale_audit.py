"""Count tied scores in the two sampled tails during an untimed conversion."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch

from common import setup, tensor_digest, write_json
from convert_model import convert


def run(args):
    setup()
    from exllamav3.modules.quant.exl3_lib import quantize as q

    original = q.sample_scale_tiles
    counts = Counter()
    examples = []

    def observe(w, width=3):
        sample = original(w, width)
        m, n = w.shape[0] // 16, w.shape[1] // 16
        blocks = w.view(m, 16, n, 16)
        scores = blocks.square().mean(dim=(1, 3)).flatten()
        assert torch.isfinite(scores).all()
        r = min(max(8, max(m, n) * width // 16), (m * n + 1) // 2)
        order = torch.argsort(scores, stable=True)
        sorted_scores = scores[order]
        tied = sorted_scores[1:] == sorted_scores[:-1]
        counts["calls"] += 1
        counts["tiles"] += m * n
        counts["tail_slots"] += 2 * r
        # Include ties at the selection boundary as well as ties within either tail.
        if not (tied[:r].any() | tied[-r:].any()):
            return sample
        counts["with_ties"] += 1
        if r < m * n and (tied[r - 1] | tied[-r]):
            counts["at_cutoff"] += 1
        ids = torch.cat((order[-r:].flip(0), order[:r]))
        ranked = blocks[ids // n, :, ids % n, :].reshape(-1, 256)
        expected = ranked[:, q.tensor_core_perm(w.device)]
        actual = sample[-2 * r :]
        if not torch.equal(actual, expected):
            counts["different_samples"] += 1
        repeats = {tensor_digest(actual)}
        for _ in range(7):
            repeats.add(tensor_digest(original(w, width)[-2 * r :]))
        counts["vary_across_calls"] += len(repeats) > 1
        examples.append(
            {
                "position": counts["calls"],
                "shape": list(w.shape),
                "distinct_tails": len(repeats),
                "sampled": tensor_digest(actual),
                "ranked": tensor_digest(expected),
            }
        )
        return sample

    with patch.object(q, "sample_scale_tiles", observe):
        convert(args)
    assert counts["calls"] > 0
    write_json(args.run / "ties.json", {"counts": dict(counts), "ties": examples})
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--bits", type=float, default=3.5)
    p.set_defaults(max_module=None, recipe=None, rows=250, columns=2048)
    run(p.parse_args())
