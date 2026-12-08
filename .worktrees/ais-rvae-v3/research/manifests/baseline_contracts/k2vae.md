# K²VAE protocol contract

- Primary source: Wu et al., ICML 2025, “K²VAE: A Koopman-Kalman Variational Autoencoder for Probabilistic Time Series Forecasting”.
- Input under this scene: the same tensorized AIS prefix and query grid as AIS-RVAE.
- Retained idea: variational latent state with a learned linear Koopman transition and Kalman-style latent refinement interface.
- Adaptation: the official repository does not expose an AIS vessel pipeline; the adapter reimplements the latent linear transition and uses the common local-ENU decoder.
- Comparison status: minimal Koopman interface proxy; published Kalman/variational objective is not reproduced and original paper numbers are never copied.
