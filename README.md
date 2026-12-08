# Imbalanced Fraud Detection with Random Forest & Threshold Tuning

A machine learning classification project tackling severe class imbalance (~1.08% fraud) on a synthetic transaction dataset using **Random Forest**, hyperparameter tuning, and decision threshold optimization, followed by an introduction to non-linear datasets (`make_moons` and `make_circles`).

## Key Steps
- **Data Generation & Split:** Created 30,000 synthetic transactions (20 features, 323 fraud cases) using `make_classification`, followed by a stratified 75/25 train-test split.
- **Baseline & Class Weighting:** Demonstrated the accuracy trap with `DummyClassifier` (98.92% accuracy), then compared a default `RandomForestClassifier` against a balanced-subsample version.
- **Hyperparameter & Threshold Tuning:** Used `RandomizedSearchCV` (3-fold `StratifiedKFold`, scoring by PR-AUC) to tune the Random Forest, and optimized the classification threshold (`0.148`) on out-of-fold training probabilities to maximize F1 score.
- **Evaluation & Visualization:** Plotted class distributions, CV configuration scores, Precision/Recall/F1 vs. threshold curves, PR curves, a confusion matrix, Top 10 feature importances, and non-linear scatter plots (`make_moons`, `make_circles`).

## Results (Test Set)
- **RF Baseline:** Precision: 91.30% | Recall: 25.93% | F1: 40.38% | PR-AUC: 60.87% | ROC-AUC: 95.33%
- **RF Balanced:** Precision: 79.31% | Recall: 28.40% | F1: 41.82% | PR-AUC: 58.59% | ROC-AUC: 96.35%
- **RF Tuned (default 0.50):** Precision: 90.00% | Recall: 11.11% | F1: 19.78% | PR-AUC: 53.50% | ROC-AUC: 95.54%
- **RF Tuned + Threshold (0.148):** Precision: 57.89% | Recall: 54.32% | **F1: 56.05%** | PR-AUC: 53.50% | ROC-AUC: 95.54%

## Tech Stack
Python, NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn

## Run
Open and run the notebook in Jupyter Notebook or Google Colab—no external CSV is required since all datasets are generated directly with `sklearn.datasets`.
```[cite: 8]
