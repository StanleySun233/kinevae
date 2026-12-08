# NATRA protocol contract

- Primary source: Li et al., ICCV 2025, “NATRA: Noise-Agnostic Framework for Trajectory Prediction with Noisy Observations”.
- Input under this scene: the same 60-message AIS-RVAE prefix in local ENU coordinates; no coastline, map, or vessel metadata is added.
- Retained idea: noisy-observation denoising representation with the common trajectory prediction output interface.
- Adaptation: the published implementation and vessel preprocessing are not available in this workspace; the adapter uses the shared GRU-CVAE backbone and the frozen corruption augmentation.
- Comparison status: GRU-CVAE interface proxy only; NATRA objective and official pipeline are not reproduced.
