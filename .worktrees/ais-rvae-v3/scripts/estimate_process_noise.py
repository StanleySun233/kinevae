import argparse
import json
from pathlib import Path

import torch

from ais_rvae.config import sha256_file
from ais_rvae.models.process import estimate_acceleration_scale_from_cache


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--native", type=Path, default=Path("data/processed/ais_native_v1.pt"))
    parser.add_argument("--output", type=Path, default=Path("research/manifests/process_noise_v1.json"))
    args = parser.parse_args()
    cache = torch.load(args.native, map_location="cpu", mmap=True, weights_only=False)
    estimate = estimate_acceleration_scale_from_cache(cache)
    manifest = {
        "schema_version": 1,
        "native_cache_path": str(args.native),
        "native_cache_sha256": sha256_file(args.native),
        "estimator_split": "training_days_1_21_only",
        "source": "native_unperturbed_reported_velocity",
        "valid_delta_seconds": {"minimum_exclusive": 0, "maximum_inclusive": 30},
        "component_center_m_per_s2": estimate.center.tolist(),
        "component_scale_m_per_s2": estimate.component_scale.tolist(),
        "isotropic_scale_m_per_s2": estimate.scale,
        "sample_count": estimate.samples,
        "sensitivity_multipliers": [0.5, 1.0, 2.0],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
