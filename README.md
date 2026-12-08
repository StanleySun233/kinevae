# KineVAE

Review release for ICASSP paper 10469. This snapshot contains the KineVAE source, baseline adapters, preprocessing and evaluation scripts, and recorded run configurations.

- KineVAE and the same-anchor Student-t control are in `scripts/kine_channel_state.py` and `scripts/kine_matched.py`.
- Use `scripts/run_kine_matched.py` for matched distribution controls and `scripts/run_motion_controls.py` for the kinematic controls.
- The reported training and evaluation protocol is in `research/manifests/icassp2027_matched.json` and `research/manifests/pilot_v1.yaml`. The saved full-model and same-anchor run settings are in `configurations/`.
- For data available to the user, `scripts/build_native_cache.py` and `scripts/build_windows.py` regenerate the cache and split manifests. Raw AIS observations, generated caches, and trained weights are not bundled.
- Third-party baseline provenance is recorded in the corresponding manifests. The TARFVAE upstream source is obtained separately at the revision specified in `research/manifests/tarfvae_ais.json`.
