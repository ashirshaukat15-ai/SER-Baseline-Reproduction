# Speech Emotion Recognition — Baseline & Improved (Assignments 02 & 03)

## Assignment 02 — Baseline Reproduction
Reproduces Chowdhury, Ramanna & Kotecha (2025), Scientific Reports 15:11824.
- 1D CNN + CNN-BiLSTM ensemble on hand-crafted features (ZCR, RMSE, Chroma, MFCC).
- Result (random split): **64.58% accuracy**, Macro-F1 0.6223, AUC-ROC 0.9273.

## Assignment 03 — Proposed Improvement
Two changes:
1. **Speaker-independent 5-fold GroupKFold** (grouping by RAVDESS actor ID) — removes speaker leakage.
2. **Frozen Wav2Vec 2.0 base embeddings** (768-d) + MLP classifier — restores temporal/contextual information lost by averaging.

## How to run
### Baseline (Assignment 02)
Open `assignment02/baseline_1dcnn_bilstm.ipynb` in Colab and run all cells.

### Strict baseline (GroupKFold, same 1D features)
Run `assignment03/strict_baseline_groupkfold.py`

### Improved model
1. Run `assignment03/extract_wav2vec2_embeddings.py` (saves `wav2vec2_embeddings.npy` + `labels.npy` + `actors.npy`).
2. Open `assignment03/improved_wav2vec2_groupkfold.ipynb` and run all cells.

## Dataset
RAVDESS (Livingstone & Russo, 2018) — 1,440 speech-only WAV files, 24 actors, 8 emotion classes.
Download: https://zenodo.org/record/1188976

## Dependencies
tensorflow>=2.12
torch>=2.0
transformers>=4.35
librosa>=0.10
scikit-learn>=1.3
numpy
pandas
matplotlib
seaborn


## Reproducibility note
The GroupKFold splits are deterministic (`GroupKFold(n_splits=5)` on actor IDs). Wav2Vec 2.0 weights are frozen (`facebook/wav2vec2-base`, not fine-tuned). All randomness seeded with `SEED=42`.
