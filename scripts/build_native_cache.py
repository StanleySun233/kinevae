import argparse
import json
from pathlib import Path

import torch

from ais_rvae.data.native_cache import build_native_cache
from ais_rvae.data.splits import build_split_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/ais_native_v1.pt"))
    parser.add_argument("--manifest", type=Path, default=Path("research/manifests/data_native_v1.json"))
    parser.add_argument("--split-manifest", type=Path, default=Path("research/manifests/split_v1.json"))
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    summary = build_native_cache(
        args.raw_root,
        args.output,
        args.manifest,
        workers=args.workers,
        expected_files=31,
    )
    cache = torch.load(args.output, map_location="cpu", mmap=True, weights_only=False)
    build_split_manifest(cache, args.split_manifest)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
