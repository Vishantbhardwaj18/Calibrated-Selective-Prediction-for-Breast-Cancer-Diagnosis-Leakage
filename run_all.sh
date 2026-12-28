#!/bin/sh
# Reproduces every number and figure in the paper (about 8 minutes on one CPU core).
set -e
python3 cfrp.py 0 results.pkl     # 5x5 nested CV: CFR-P Stack, ablations, SVM baselines
python3 holdout.py                # 200 random 80/20 splits, two scaling choices
python3 analyze.py                # tables (analysis.json), tests, figures (fig_*.png)
python3 conformal.py              # class-conditional conformal deferral (Table VI), naive band baseline, paired tests
python3 verify_against_paper.py   # compares every printed number in the paper with this run
