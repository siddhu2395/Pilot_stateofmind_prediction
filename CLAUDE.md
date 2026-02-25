# CLAUDE.md — AI Assistant Guide for Pilot State of Mind Prediction

## Project Overview

This is an **experimental machine learning research project** that predicts a pilot's mental/psychological state during aviation tasks using physiological time-series data and LSTM (Long Short-Term Memory) neural networks.

- **Domain**: Cognitive load / situational awareness classification in aviation
- **Goal**: Classify pilot mental states into discrete categories (A/B/C/D) from biosignal recordings
- **Team**: Paule Carelle, Koffi, Siddhu2395 (circa April 2019)
- **Status**: Academic/research prototype — no production infrastructure

---

## Repository Structure

```
Pilot_stateofmind_prediction/
├── Air Pilot-LSTM.py               # First LSTM approach (binary classification)
├── Air Pilot-2ndapproach (2).py    # Second approach (multivariate sequences, 40% sample)
├── Trial-LSTM-CA_1_0.py            # Most refined LSTM approach (20% sample, CA condition)
├── Koffi-Air Pilot Project.py      # Stub/placeholder (imports only, no implementation)
├── Koffi-Air Pilot Project.R       # R: EDA, PCA dimensionality reduction
├── Sprint2_sid_code.R              # R: Alternative PCA with FactoMineR (incomplete)
└── CLAUDE.md                       # This file
```

> **Note**: All code files are in the root directory — there are no subdirectories.

---

## Data

Data files are **not stored in this repository** and must be loaded from an external source. The following CSV datasets are referenced by the scripts:

| File | Used In | Description |
|------|---------|-------------|
| `crew1_leftSeat_DA.csv` | `Air Pilot-LSTM.py` | Left pilot seat data, DA (Default Approach) condition |
| `Train_withoutoutliers.csv` | `Air Pilot-2ndapproach (2).py` | Training set with outliers removed |
| `CA_crew1_0.csv` | `Trial-LSTM-CA_1_0.py` | Crew 1, CA (Cruise/Approach) condition |
| `test.csv` | `Trial-LSTM-CA_1_0.py` | External test data for final predictions |
| `train.csv` | Both R scripts | Full training set for EDA/PCA |

### Data Characteristics

- **Format**: CSV with physiological sensor readings
- **Rows**: Time-series samples (variable length, ~44 Hz or ~256 Hz sampling rate)
- **Feature columns**: 24–26 biosignal channels (EEG, ECG, GSR, respiration, etc.)
- **Categorical columns**:
  - `experiment` — condition code: `CA` (Cruise/Approach), `DA` (Default Approach), `SS`
  - `crew` — crew member identifier
  - `event` / target — pilot mental state class: `A`, `B`, `C`, `D`
- **Target**: 4-class mental state label (`A/B/C/D`), encoded as integers `0–3`

---

## Codebase Walkthrough

### Python Scripts

#### `Air Pilot-LSTM.py` — Baseline LSTM
- Loads `crew1_leftSeat_DA.csv`
- Drops `crew` and `experiment` columns
- Encodes target with `LabelEncoder`
- Scales features with `MinMaxScaler(feature_range=(0,1))`
- 70/30 train-test split
- 3-layer LSTM (100 units each) + Dropout(0.2) between layers
- Loss: binary cross-entropy, Optimizer: Adam
- Outputs confusion matrix

#### `Air Pilot-2ndapproach (2).py` — Sequence-Aware LSTM
- Loads `Train_withoutoutliers.csv`, samples 40%
- Introduces `split_sequences(sequences, n_steps)` for sliding-window sequencing
- Window size: `n_steps = 256 * 35` ≈ 35 seconds at 256 Hz
- 4-layer LSTM with categorical cross-entropy
- Outputs accuracy and confusion matrix

#### `Trial-LSTM-CA_1_0.py` — Most Refined Approach
- Loads `CA_crew1_0.csv`, samples 20%, sorts chronologically
- Drops `crew` and `experiment`; keeps 24 biosignal features
- Window size: `n_steps = 44 * 35` ≈ 35 seconds at 44 Hz
- 4-layer LSTM, categorical cross-entropy
- Saves train/validation loss plots
- Attempts prediction on `test.csv` (section has known bugs — incomplete)
- Outputs probability predictions to a CSV

#### `Koffi-Air Pilot Project.py` — Placeholder
- Only contains imports (`pandas`, `numpy`, `matplotlib`)
- No implementation — treat as a stub

### R Scripts

#### `Koffi-Air Pilot Project.R` — EDA and PCA
- Loads `train.csv`
- Computes and visualizes correlation matrix (`corrplot`)
- Applies PCA on scaled numeric columns
- Selects first 16 principal components (explains majority of variance)
- Encodes `experiment` (CA/DA/SS → 1/2/3) and `event` (A/B/C/D → 1/2/3/4)
- Final feature set: 16 PCs + experiment + event target

#### `Sprint2_sid_code.R` — Alternative PCA
- Loads `train.csv`
- PCA on columns 1–26 with centering and scaling
- Uses `FactoMineR` for advanced visualization and eigenvalue analysis
- **Incomplete** — script cuts off during exploration

---

## ML Architecture Summary

### LSTM Architecture (evolved across scripts)

| Layer | Type | Units | Regularization |
|-------|------|-------|----------------|
| 1 | LSTM (return_sequences=True) | 100 | Dropout(0.2) |
| 2 | LSTM (return_sequences=True) | 100 | Dropout(0.2) |
| 3 | LSTM (return_sequences=True) | 100 | Dropout(0.2) |
| 4 | LSTM (return_sequences=False) | 100 | Dropout(0.2) |
| Output | Dense + softmax | num_classes | — |

### Data Preprocessing Pipeline

```
Load CSV
  → Drop metadata columns (crew, experiment)
  → Encode categorical target (LabelEncoder)
  → Scale features to [0, 1] (MinMaxScaler)
  → Build sliding-window sequences (split_sequences)
  → One-hot encode target (to_categorical)
  → 70/30 train/test split
  → Train LSTM
  → Evaluate (accuracy, confusion matrix)
```

### Key Hyperparameters

- **Optimizer**: Adam (default learning rate)
- **Loss**: `categorical_crossentropy` (multi-class), `binary_crossentropy` (first script)
- **Epochs**: 100 (default, some scripts vary)
- **Batch size**: 32
- **Window (n_steps)**: 35 seconds × sampling rate (44 or 256 Hz)
- **Dropout rate**: 0.2 (all LSTM layers)

---

## Dependencies

There is no `requirements.txt` or `environment.yml`. Based on import statements in the code:

### Python
```
pandas
numpy
matplotlib
scikit-learn       # LabelEncoder, MinMaxScaler, confusion_matrix
keras              # Sequential, LSTM, Dense, Dropout, to_categorical
tensorflow         # Keras backend
```

To install:
```bash
pip install pandas numpy matplotlib scikit-learn keras tensorflow
```

> **Note**: Scripts were written with Keras 2.x standalone API. With TensorFlow 2.x, use `from tensorflow import keras` or `from tensorflow.keras.layers import LSTM`.

### R
```r
install.packages(c("ggplot2", "dplyr", "caTools", "caret", "e1071",
                   "AppliedPredictiveModeling", "corrplot", "FactoMineR"))
```

---

## Development Conventions

### Code Style

- **Line endings**: CRLF (Windows-style) — do not normalize unless agreed upon
- **Naming**:
  - DataFrames: PascalCase (`Dataset`, `Final`, `Train`)
  - Arrays/matrices: lowercase or single-letter (`X`, `y`, `X_train`)
- **No formal style guide** — code follows implicit ML scripting conventions
- **Comments**: Minimal inline comments marking pipeline stages (e.g., `# Data Preprocessing`, `# Building the RNN`)

### File Naming

- Files with spaces in names (`Air Pilot-LSTM.py`) — quote or escape when running from shell:
  ```bash
  python "Air Pilot-LSTM.py"
  python "Air Pilot-2ndapproach (2).py"
  ```

### Running Scripts

Each script is standalone and runs end-to-end. Place the required CSV files in the same directory before running:

```bash
# Baseline LSTM
python "Air Pilot-LSTM.py"

# Sequence-aware LSTM
python "Air Pilot-2ndapproach (2).py"

# Most refined LSTM
python "Trial-LSTM-CA_1_0.py"
```

For R scripts:
```r
source("Koffi-Air Pilot Project.R")
source("Sprint2_sid_code.R")
```

---

## Known Issues and Limitations

1. **`Trial-LSTM-CA_1_0.py`** — The test prediction section at the end of the file is unfinished and contains bugs. Do not rely on it for inference.

2. **`Koffi-Air Pilot Project.py`** — Is a stub with only imports. It has no runnable logic.

3. **`Sprint2_sid_code.R`** — Incomplete; cuts off during PCA exploration.

4. **No `requirements.txt`** — Dependencies must be installed manually.

5. **No `.gitignore`** — Data files (CSV) should not be committed to the repo; add them to `.gitignore`.

6. **Memory usage** — `Air Pilot-2ndapproach (2).py` uses `n_steps = 256 * 35 = 8960`, which creates very large sequence arrays. Ensure adequate RAM (16GB+ recommended).

7. **Keras API compatibility** — Scripts use standalone Keras (`from keras.models import Sequential`). For TensorFlow 2.x+, update imports to `from tensorflow.keras.models import Sequential`.

---

## Suggested Improvements (for future work)

- Add `requirements.txt` with pinned versions
- Add `.gitignore` to exclude data files and model checkpoints
- Refactor scripts into reusable functions/modules
- Add a `README.md` with dataset acquisition instructions
- Replace standalone Keras with `tensorflow.keras`
- Add proper logging and model checkpointing (`ModelCheckpoint` callback)
- Add unit tests for `split_sequences()` and preprocessing utilities
- Parametrize hyperparameters (argparse or config file)

---

## Git Workflow

- **Default branch**: `master`
- **Development branches**: Use `claude/` prefix for AI-assisted work
- Commit messages have historically been minimal (`"Add files via upload"`) — prefer descriptive messages going forward

---

*This file was auto-generated by Claude Code on 2026-02-25 based on static analysis of the repository.*
