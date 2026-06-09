# Fitness Tracker — Exercise Classification & Rep Counting

A machine learning pipeline that processes raw IMU (accelerometer + gyroscope) data from a wrist-worn sensor to **classify gym exercises** and **count repetitions** automatically.

> **Attribution:** This project was built while following a YouTube tutorial by [Dave Ebbelaar](https://www.youtube.com/@daveebbelaar). Some utility classes (`DataTransformation.py`, `FrequencyAbstraction.py`, `TemporalAbstraction.py`) are adapted from *"Machine Learning for the Quantified Self"* by Hoogendoorn & Funk (2017).

---

## What It Does

The pipeline takes raw CSV sensor recordings of five barbell exercises and walks through every step from raw data to a trained classifier:

- **Bench press**, **Overhead press (OHP)**, **Squat**, **Deadlift**, **Barbell row**
- Sensors worn on the wrist, recording at 200 ms intervals
- Exercises performed at two intensities: *heavy* (5 reps) and *medium* (10 reps)

---

## Project Structure

```
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   └── make_dataset.py          # Load raw CSVs, merge acc + gyr, resample to 200ms
│   ├── features/
│   │   ├── count_repetitions.py     # Count repetitions of each excercise
│   │   ├── remove_outliers.py       # Chauvenet's criterion for outlier removal
│   │   ├── build_features.py        # Low-pass filter, PCA, temporal & frequency features, clustering
│   │   ├── DataTransformation.py    # Low-pass filter + PCA classes (Hoogendoorn & Funk)
│   │   ├── TemporalAbstraction.py   # Rolling window aggregations (Hoogendoorn & Funk)
│   │   └── FrequencyAbstraction.py  # Fourier transformation features (Hoogendoorn & Funk)
│   ├── models/
│   │   ├── train_model.py           # Train & compare 5 classifiers across feature sets
│   │   ├── predict_model.py         # (in progress)
│   │   └── LearningAlgorithms.py    # Classifier wrappers (NN, RF, KNN, DT, NB)
│   └── visualization/
│       ├── visualize.py             # Plot acc/gyr signals per exercise and participant
│       └── plot_settings.py         # Shared matplotlib style settings
```

---

## Pipeline Overview

```
Raw CSVs  →  make_dataset  →  remove_outliers  →  build_features  →  train_model
                ↓                   ↓                    ↓                ↓
         01_data_processed   02_outliers_removed   03_data_features   Results
```

**Step 1 — make_dataset.py**
Reads MetaMotion CSVs, extracts participant/label/category from filenames, merges accelerometer and gyroscope data, and resamples to a uniform 200 ms grid.

**Step 2 — remove_outliers.py**
Applies Chauvenet's criterion per exercise label to flag and remove statistical outliers from the six raw sensor columns.

**Step 3 — build_features.py**
Applies a low-pass filter, computes 3-component PCA, adds resultant magnitude features (`acc_r`, `gyr_r`), rolling mean/std windows, Fourier frequency features, and K-Means cluster labels.

**Step 4 — train_model.py**
Trains five classifiers (Neural Network, Random Forest, KNN, Decision Tree, Naive Bayes) across four feature sets plus a forward-selected set. Evaluates per model and generates a confusion matrix for a held-out participant.

**Step 5 — count_repetitions.py**
Uses a low-pass filter + local extrema detection to count repetitions per set. Optimised cutoff frequencies per exercise type, evaluated with mean absolute error.

---

## Feature Sets Used in Training

| Set | Features |
|-----|----------|
| Feature Set 1 | Raw acc + gyr (6 features) |
| Feature Set 2 | + magnitude (`acc_r`, `gyr_r`) + PCA |
| Feature Set 3 | + temporal rolling windows |
| Feature Set 4 | + frequency domain + cluster label |
| Selected | 10 features chosen by forward selection |

---

## Requirements

```
pandas
numpy
scikit-learn
scipy
matplotlib
seaborn
```

Install with:
```bash
pip install -r requirements.txt
```

---

## Data

Raw data is not included in this repository. The dataset consists of MetaMotion sensor recordings (`.csv`) and should be placed at `data/raw/MetaMotion/`.

---

## Credits

- Tutorial: [Dave Ebbelaar on YouTube](https://www.youtube.com/@daveebbelaar)
- Utility classes adapted from: Hoogendoorn, M. & Funk, B. (2017). *Machine Learning for the Quantified Self*. Springer.
