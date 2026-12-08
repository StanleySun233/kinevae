import argparse
import json
from pathlib import Path

import torch

from ais_rvae.data.windows import build_window_cache, write_window_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=Path, default=Path("data/processed/ais_native_v1.pt"))
    parser.add_argument("--output", type=Path, default=Path("data/processed/windows_60x30_v1.pt"))
    parser.add_argument("--manifest", type=Path, default=Path("research/manifests/windows_60x30_v1.json"))
    parser.add_argument("--stride", type=int, default=10)
    args = parser.parse_args()
    native = torch.load(args.native, map_location="cpu", mmap=True, weights_only=False)
    cache = build_window_cache(native, args.output, stride=args.stride)
    manifest = write_window_manifest(cache, args.output, args.native, args.manifest)
    print(json.dumps({"windows": int(cache["context_features"].shape[0]), "output": str(args.output), "cache_sha256": manifest["cache_sha256"]}))


if __name__ == "__main__":
    main()
