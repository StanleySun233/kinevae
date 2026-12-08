# Multiple Variational Kalman-GRU protocol contract

- Primary source: Jia et al., IEEE TAES 2025, “Multiple Variational Kalman-GRU”.
- Input under this scene: the same AIS prefix, target horizon, corruption augmentation, seeds, and validation selection rule.
- Retained idea: multiple variational recurrent motion modes with Kalman-style state refinement.
- Adaptation: the public source does not include the vessel data pipeline; the adapter exposes the multiple-mode predictive interface and is trained from the shared tensors.
- Comparison status: multi-mode GRU interface proxy with no Kalman update or trained mode head; not a claim of method reimplementation or exact reproduction.
