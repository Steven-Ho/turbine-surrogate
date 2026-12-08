"""Prepare a versioned Data_TH fluid mesh and five-field cache from local CGNS."""
import argparse
from pathlib import Path

from tfai.benchmarks.data_th import SCHEMES, prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--schemes", nargs="+", choices=SCHEMES, default=["ORI"])
    args = parser.parse_args()
    prepare(args.root.resolve(), args.output.resolve(), list(dict.fromkeys(args.schemes)))


if __name__ == "__main__":
    main()
