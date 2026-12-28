# Calibrated Selective Prediction for Breast Cancer Diagnosis

Leakage-free evaluation and conformal deferral on the Wisconsin Diagnostic Breast Cancer (WDBC) benchmark.

Maanya Tyagi, Vishant Bhardwaj, Amit Kukker, Sudhir Dawra
Department of Computer Science and Engineering, SRM Institute of Science and Technology, Delhi-NCR Campus

## Main results (5 x 5 repeated nested cross-validation)

| Finding | Result |
|---|---|
| Calibrated stack accuracy / AUC | 97.3% / 0.996, not significantly different from a tuned RBF-SVM (97.3%) |
| Scaling the test set with its own statistics | accuracy 92.2%, false alarms 39 vs 5 per 569 patients |
| Sensitivity threshold with 98% target | 98.0% observed |
| Conformal deferral, alpha = 0.05 | 2.8% of patients deferred; missed malignant 5.0 vs 8.6 (p = 0.06, not significant) |

Consensus feature ranking and stacking gave no significant gain over simpler alternatives.

## Run

Python 3.12. The dataset ships with scikit-learn, so no download is needed.

```bash
pip install -r requirements.txt
sh run_all.sh        # about 8 minutes on one CPU core
```

## Files

| File | Purpose |
|---|---|
| `cfrp.py` | Model (Yeo-Johnson, CFR-P ranking and pruning, six-model stack, Platt calibration, thresholds), SVM baselines, nested CV |
| `holdout.py` | 200 random 80/20 splits with two scaling choices |
| `analyze.py` | Tables, significance tests, figures |
| `conformal.py` | Class-conditional conformal deferral, naive band baseline, conformal figure |
| `verify_against_paper.py` | Checks 280 numbers in the paper's tables and p-values against the run |
| `figures/`, `results/` | Figures and result files from the reported run |

A new run writes its outputs to the repository root; `figures/` and `results/` keep the reference copies.

## Reproducibility

All random seeds are fixed. Small last-digit differences can occur on other hardware or library versions.

## Acknowledgement and scope

The SVM baselines re-implement the scaling and tuning choices of
[gscdit/Breast-Cancer-Detection](https://github.com/gscdit/Breast-Cancer-Detection); they are not reruns of its notebook.
This is a methodological study, not a clinical validation or a tool for patient care.
