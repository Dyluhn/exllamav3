"""Export the WikiText-2 test text used by eval/ppl.py, with no dataset cache."""

import argparse
import hashlib
from pathlib import Path

import pyarrow.parquet as pq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    digest = hashlib.sha256(args.parquet.read_bytes()).hexdigest()
    if digest != "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91":
        raise ValueError(f"Unexpected WikiText-2 test file ({digest})")
    lines = pq.read_table(args.parquet, columns=["text"])["text"].to_pylist()
    with args.output.open("xb") as f:
        f.write("\n\n".join(lines).encode())


if __name__ == "__main__":
    main()
