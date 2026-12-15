# KineVAE

## Environment

Python 3.11, PyTorch 2.8, NumPy 2.4, and PyYAML 6. The paper runs use CUDA. The commands below run from the repository root.

## Data

The bundled NumPy arrays contain 100,000 training windows, 4,096 validation windows, and 4,096 test windows. SocialVAE uses `data/social/` for same-split neighbors.

```bash
git lfs pull
```

## Training, validation, and test

```bash
python train.py --device 0 --output runs/full
python valid.py --device 0 --checkpoint runs/full/best.pt --output runs/validation
python test.py --device 0 --checkpoint runs/full/best.pt --output runs/test
```

Training selects `best.pt` by clean validation energy score. The test runner reports per-condition metrics for the common protocol, unseen corruption, natural regimes, and temporal/region slices.

## Comparisons

```bash
script/fetch_tarfvae.sh
for model in student_t gru_cvae socialvae t3vae seneva tarfvae k2vae cofe; do
  python -m script.compare --device 0 --model "$model"
done

python train.py --device 0 --model anchor_student_t --output runs/anchor_student_t
python test.py --device 0 --model anchor_student_t --checkpoint runs/anchor_student_t/best.pt --output runs/anchor_student_t_test
python -m script.motion_controls --device 0 --model constant_velocity_elapsed
python -m script.motion_controls --device 0 --model adaptive_filter
python -m script.kalman --output runs/kalman
python -m script.kalman_gru --output runs/kalman_gru
```

## Ablations

```bash
for variant in full no_state_anchoring shared_state_update no_maneuver_response no_track_spread no_report_tolerance; do
  python ablation.py --device 0 --variant "$variant"
done

python -m script.paired runs/ablation/full runs/ablation/shared_state_update --output runs/shared_state_update.json
```
