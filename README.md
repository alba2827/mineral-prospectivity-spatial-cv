\# Mineral Prospectivity \& Spatial Cross-Validation Benchmark



A Python benchmark demonstrating \*\*spatial data leakage\*\* in geophysical mineral exploration. On spatially autocorrelated survey data (radiometric, magnetic, and gravity layers) with rare positive deposit zones (\~5%), standard random K-Fold cross-validation severely overestimates model performance compared to leak-free \*\*Spatial Block Cross-Validation\*\* (`StratifiedGroupKFold`).



\## Why This Matters

In mineral exploration, adjacent survey cells share underlying geological trends. Randomly splitting rows into train and test sets allows tree-based models to interpolate neighboring coordinates and memorize local noise rather than learning transferable geophysical signatures. Enforcing \*\*10×10 spatial block splits\*\* evaluates true out-of-region generalization.



\## Benchmark Results (5-Fold CV, Random Forest)



| Validation Strategy | PR-AUC | ROC-AUC | F1 |

| :--- | :---: | :---: | :---: |

| \*\*Random Stratified 5-Fold (Leaky)\*\* | 0.543 | 0.943 | 0.439 |

| \*\*Spatial Block 5-Fold (Leak-Free)\*\* | 0.241 | 0.833 | 0.262 |

| \*\*Spatial Leakage Inflation\*\* | \*\*+0.302\*\* | \*\*+0.110\*\* | \*\*+0.177\*\* |



\### Key Takeaways

\* \*\*The PR-AUC Illusion:\*\* Random K-Fold more than \*\*doubles\*\* the apparent PR-AUC (`0.543` vs. `0.241`), which would lead an exploration team to drastically overestimate drill-target precision in new regions.

\* \*\*Why ROC-AUC Hides Imbalance:\*\* Even under leak-free Spatial Block CV, ROC-AUC looks deceptively strong (`0.833`) because true negatives dominate the 95% background grid. \*\*PR-AUC\*\* (`0.241`) gives a much more honest signal for rare deposit discovery.



\## Diagnostic Plot

!\[Spatial CV Plot](spatial\_cv\_plot.png)



\## Quickstart

```bash

pip install -r requirements.txt

python spatial\_cv\_benchmark.py

