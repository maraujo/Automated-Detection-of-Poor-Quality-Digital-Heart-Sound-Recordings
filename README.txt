CICOR VS NOISE MODEL EVALUATION
================================

DESCRIPTION
-----------
This code evaluates pre-trained heart sound quality detection models using 
10-fold cross-validation. It loads 10 saved models (model_fold_0.pt through 
model_fold_9.pt) and tests each on its corresponding validation fold from the 
CiCor vs Noise dataset.

The models classify heart sound recordings as either clean (cicor) or noisy 
using audio spectrograms generated via STFT transformation.


REQUIREMENTS
------------
Python 3.8 or higher
CUDA-enabled GPU (optional, but recommended)
Dataset

Install dependencies:
  pip install -r requirements.txt

Download dataset from Zenodo link: []


DATASET STRUCTURE
-----------------
The dataset folder must contain:
  dataset/cicorvsnoise/10s/
    - train.csv (metadata with uuid and label columns)
    - test.csv (metadata with uuid and label columns)
    - {uuid}.wav (clean heart sound files, label=1)
    - {uuid}_mix.wav (noisy heart sound files, label=0)


HOW TO RUN
----------
  python load_model_and_test.py

The script will:
1. Load each of the 10 pre-trained models
2. Evaluate on the corresponding test fold
3. Calculate metrics: AUROC, F1, Specificity, Sensitivity, Confusion Matrix
4. Save results to: results_all_folds_YYYY-MM-DD.csv


OUTPUT
------
- Console output showing metrics for each fold
- CSV file (results_all_folds_YYYY-MM-DD.csv) containing:
  * auroc: Area Under ROC Curve (%)
  * f1: F1 Score (%)
  * specificity: Specificity (%)
  * sensitivity: Sensitivity (%)
  * true_positive, true_negative, false_positive, false_negative counts
  * fold: Fold number (0-9)
