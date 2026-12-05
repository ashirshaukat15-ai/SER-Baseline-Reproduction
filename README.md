# Speech Emotion Recognition (SER) - Baseline & Improved
**Assignment 03: Speaker-Independent Evaluation with Wav2Vec 2.0**

## Overview
This repository contains the reproduction and improvement of a lightweight SER model. 
- **Baseline (Assignment 02):** 1D CNN + BiLSTM on averaged hand-crafted features (ZCR, RMSE, Chroma, MFCC). Achieved 64.58% accuracy using a random split.
- **Improved (Assignment 03):** Frozen Wav2Vec 2.0 embeddings + MLP classifier, evaluated using strict 5-fold Speaker-Independent GroupKFold. Achieved 50.90% accuracy.

## How to Run
1. **Extract Features:** Run `assignment03/extract_wav2vec2_embeddings.ipynb`. This downloads `facebook/wav2vec2-base`, extracts 768-d embeddings for all 1,440 RAVDESS files, and saves them as `.npy` arrays.
2. **Strict Baseline:** Run `assignment03/strict_baseline_groupkfold.ipynb` to evaluate the 1D CNN under speaker-independent conditions (GroupKFold by Actor ID).
3. **Improved Model:** Run `assignment03/improved_wav2vec2_groupkfold.ipynb` to train the MLP on the Wav2Vec 2.0 features and evaluate using the same GroupKFold splits.

## Dataset
RAVDESS (Livingstone & Russo, 2018). 1,440 speech-only WAV files. 8 emotion classes, 24 actors.

## Key Results
| Model | Split Type | Accuracy | Macro F1 |
|---|---|---|---|
| Baseline (1D CNN) | Random (Leaky) | 64.58% | 0.6223 |
| Baseline (1D CNN) | GroupKFold | 31.07% | 0.2866 |
| **Improved (Wav2Vec2)** | **GroupKFold** | **50.90%** | **0.4900** |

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
