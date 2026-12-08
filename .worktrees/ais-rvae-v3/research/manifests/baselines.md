# Baseline Reproducibility Manifest

This manifest records whether a comparison can be executed under the shared AIS protocol. Original-paper numbers are never entered into result tables.

| Method | Year | Role | Public implementation evidence | Common-protocol status |
|---|---:|---|---|---|
| Constant velocity | - | Kinematic floor | Local implementation required | Required |
| Adaptive and switching Kalman filters | 2024 reference included | Robust filtering control | Local matched implementation required | Required |
| GRU and GRU-CVAE | - | Shared-backbone controls | Local matched implementation required | Required |
| Student-t GRU-CVAE | - | Heavy-tailed likelihood control | Local matched implementation required | Required |
| Generic learned-gate GRU-CVAE | - | Unconstrained quality control | Local matched implementation required | Required |
| [NATRA](https://www.openaccess.thecvf.com/content/ICCV2025/html/Li_NATRA_Noise-Agnostic_Framework_for_Trajectory_Prediction_with_Noisy_Observations_ICCV_2025_paper.html) | 2025 | Noisy-observation trajectory baseline | ICCV paper verified; no executable official vessel pipeline located | NATRA-inspired local approximation under `v4_recent_v9`; omits the denoised/noisy mutual-information penalty and is excluded from official paper-main evidence |
| [Multiple Variational Kalman-GRU](https://doi.org/10.1109/TAES.2024.3491053) | 2025 | Closest maritime probabilistic filter | [Author repository](https://github.com/Chengfeng-Jia/ship-trajectory-prediction-MKGRU) exposes a Lorenz demo and withholds vessel data and the paper training pipeline | MKGRU-inspired local approximation under `v4_recent_v9`; corrected mixture density and per-sample mode loss, excluded from official paper-main evidence |
| [K²VAE](https://github.com/decisionintelligence/K2VAE) | 2025 | Recent probabilistic VAE baseline | Official paper and repository verified | K²VAE-inspired local AIS approximation under `v4_recent_v9`; local future-GRU posterior differs from published KalmanNet posterior, excluded from official paper-main evidence |
| SGlow | 2026 | Recent maritime flow baseline | Formal publication verified; no public implementation verified | Excluded until source or faithful protocol implementation is available |
| Dual-Attention Diffusion | 2025 | Recent maritime diffusion baseline | Formal publication verified; no public implementation verified | Excluded until source or faithful protocol implementation is available |
| [TrAISformer](https://github.com/CIA-Oceanix/TrAISformer) | 2021 | Reproducible maritime sequence baseline | Official repository verified | Optional adapter |
| [SKETCH](https://github.com/LinyongGAN/SKETCH) | 2026 | Recent long-horizon maritime baseline | Official repository verified | Conditional: AIS-only inputs and no privileged coastline or manual key points |

## Minimum main-table set

The paper-main table currently contains only the kinematic floor, robust filter, matched GRU-CVAE, Student-t GRU-CVAE, and AIS-RVAE. NATRA, K²VAE, Multiple Variational Kalman-GRU, SGlow, and diffusion rows remain absent from official-SOTA claims; v9 inspired local approximations are transparent diagnostics only.

## Fairness gates

Every learned method uses the same tensor cache, target windows, data split, corruption augmentation, fixed training seed 17, early-stopping rule, model-selection metric, and search budget. The seed is a reproducibility control, not an experimental factor; no multi-seed training repeats are required. Paired cluster bootstrap remains an uncertainty estimator, not a repeated training experiment. External code is adapted only at the dataset and output interfaces. A materially changed architecture is labeled as a protocol implementation rather than an official reproduction.
