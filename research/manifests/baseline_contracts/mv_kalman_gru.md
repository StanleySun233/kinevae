# Multiple Variational Kalman-GRU protocol contract

- Primary source: Jia et al., IEEE TAES 2025, “Multiple Variational Kalman-GRU”.
- Input under this scene: the same AIS prefix, target horizon, corruption augmentation, seeds, and validation selection rule.
- Retained idea: multiple variational recurrent motion modes with Kalman-style state refinement.
- Adaptation: the public source does not include the vessel data pipeline; the adapter exposes the multiple-mode predictive interface and is trained from the shared tensors.
- Comparison status: method reimplementation/adaptation, not a claim of exact reproduction of the reported dataset result.
