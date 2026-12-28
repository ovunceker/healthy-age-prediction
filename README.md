# ecg
Age prediction from ECG/BP via unsupervised representation learning

## Layout

| Folder | Contents |
|---|---|
| `data/` | Segmentation, datasets (`beat_dataset.py`), split scripts (`make_splits.py`, `make_split_Ott.py`), Kaggle training notebook (`kaggle_code/`). Raw and processed data are not in git. |
| `models/` | SIREN decoder and encoder-decoder models (v2, v4, v5, v7) |
| `training/` | Training scripts `train_v2.py` … `train_v7.py` and the grid searches |
| `analysis/` | Latent probes: `probe.py`, `probe_hrv_only.py` (HRV-only vs v7 ablation) |
| `notebooks/` | Report, interpretability, architecture and further-analysis notebooks; all saved figures in `notebooks/figures/` |
| `results/` | Saved analysis outputs (e.g. `results/hrv_only/`) |
| `docs/` | Setup notes and older write-ups |
| `checkpoints/` | Trained models and latents (not in git) |

Run every script from the repository root, e.g. `python training/train_v7.py` or `python analysis/probe_hrv_only.py`.
