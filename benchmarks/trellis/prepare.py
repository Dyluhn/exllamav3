"""Verify the five topics from local Git objects. Optionally export clean source trees."""

import argparse
import io
import itertools
import json
import os
import re
import subprocess
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TOPICS = ("guard", "half", "whole", "stable", "capacity")


def git(*args, env=None):
    return subprocess.check_output(["git", "-C", REPO, *args], env=env, text=True).strip()


def verify(plan, env):
    commits = plan["revisions"]
    for name in TOPICS:
        assert git("rev-parse", commits[name] + "^") == commits["vanilla"]
        git("diff", "--check", commits["vanilla"], commits[name])
    refs = {}
    orders = Counter()
    for length in range(1, len(TOPICS) + 1):
        for order in itertools.permutations(TOPICS, length):
            tip = commits[order[-1]]
            if length == 1:
                tree = git("rev-parse", tip + "^{tree}")
            else:
                base = refs[order[:-1]]
                tree = git("merge-tree", "--write-tree", base, tip, env=env)
                tip = git("commit-tree", tree, "-p", base, "-p", tip, "-m", " ".join(order), env=env)
            refs[order] = tip
            names = "+".join(sorted(order))
            assert tree == plan["trees"][names], order
            orders[names] += 1
    assert orders == plan["orders"] and len(orders) == 31 and sum(orders.values()) == 325
    # When both fractional changes land, each gfx1201 thread must fit its word in a packed row.
    instances = "exllamav3/exllamav3_ext/quant/comp_units/quantize_tiles_instances.cuh"
    header = git("show", f"{refs[TOPICS[:2]]}:{instances}", env=env)
    sizes = dict(re.findall(r"constexpr int (QTF_\w+) = (\d+);", header))
    assert int(sizes["QTF_RDNA_THREADS"]) * 4 <= int(sizes["QTF_HISTORY_WORDS"]) * 2
    print("All 325 merge orders matched the 31 recorded trees.")
    return dict(commits, fast=refs[TOPICS[:3]], all=refs[TOPICS[:4]], suite=refs[TOPICS])


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O to enable checks")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", type=Path, help="New directory for standalone source trees")
    p.add_argument("--builds", nargs="+", choices=["vanilla", *TOPICS, "fast", "all", "suite"])
    args = p.parse_args()
    record = json.loads((HERE / "results" / "builds.json").read_text())
    plan = record["integration"]
    for tag, sha in plan["revisions"].items():
        assert record["binaries"][tag]["commit"] == sha
        assert record["binaries"][tag]["tree"] == git("rev-parse", sha + "^{tree}")
    objects = git("rev-parse", "--path-format=absolute", "--git-path", "objects")
    # All synthetic merge objects are temporary. Leave the user's index, branches and worktree alone.
    with tempfile.TemporaryDirectory() as temp:
        env = dict(os.environ, GIT_OBJECT_DIRECTORY=temp, GIT_ALTERNATE_OBJECT_DIRECTORIES=objects)
        for role in ("AUTHOR", "COMMITTER"):
            env["GIT_" + role + "_NAME"] = "Local merge check"
            env["GIT_" + role + "_EMAIL"] = "local@example.invalid"
        refs = verify(plan, env)
        for tag in ("fast", "all", "suite"):
            assert git("rev-parse", refs[tag] + "^{tree}", env=env) == record["binaries"][tag]["tree"]
        assert record["binaries"]["all"]["tree"] == record["binaries"]["familyfinal"]["tree"]
        if args.export:
            args.export.mkdir(parents=True)
            for name in args.builds or refs:
                data = subprocess.check_output(["git", "-C", REPO, "archive", refs[name]], env=env)
                with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                    archive.extractall(args.export / name, filter="data")
                print("Exported", args.export / name)


if __name__ == "__main__":
    main()
