# Predicting California Housing Prices

This project explores census-derived California district data and compares
Ridge Regression, an early-stopped multilayer perceptron, and
HistGradientBoosting for predicting median house values. Preprocessing and
hyperparameter tuning are fit using training data only; the validation set
selects model configurations, and the test set is reserved for final evaluation.

## Dataset

The project uses scikit-learn's
[`fetch_california_housing`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html)
dataset, based on the 1990 California census. scikit-learn downloads and caches
the dataset when it is first loaded.

## Environment setup and reproduction

Use Python 3.9 or newer. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run_all.py
```

`python run_all.py` runs the data audit, exploratory analysis, cross-validated
model selection, holdout evaluation, and figure generation. The completed
walkthrough notebook is [notebooks/california_housing_analysis.ipynb](notebooks/california_housing_analysis.ipynb).

## Results

The final held-out results are copied from
[outputs/tables/model_comparison.md](outputs/tables/model_comparison.md).
Values are in dataset target units; `MedHouseVal` is measured in $100,000s.

| Model | Validation RMSE | Test RMSE | Test MAE | Test R^2 | Uncapped Test RMSE | Capped Test RMSE | Training Time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Ridge | 0.6839 | 0.6609 | 0.4805 | 0.6697 | 0.5899 | 1.5161 | 0.0021 |
| MLPRegressor | 0.5404 | 0.5049 | 0.3476 | 0.8072 | 0.4663 | 1.0202 | 1.7593 |
| HistGradientBoostingRegressor | 0.4622 | 0.4348 | 0.2953 | 0.8571 | 0.4029 | 0.8649 | 4.3305 |

HistGradientBoosting achieved the lowest validation and test errors
(test RMSE 0.4348, or about $43,480 in target units) and the highest test
R² (0.8571). All models have higher error on capped targets (`MedHouseVal >=
5.0`); the capped test subset is small and target values are censored at the
dataset ceiling. In the Ridge ablation, log1p transforms improved validation
RMSE from 0.7354 to 0.6839. Median income had the strongest linear association
with the target (Pearson r = 0.688); average occupancy was highly right-skewed
(skewness 97.64).

See [outputs/tables/best_hyperparameters.json](outputs/tables/best_hyperparameters.json)
for selected settings and [outputs/figures/](outputs/figures/) for the EDA and
model diagnostic plots.

## Project structure

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── run_all.py
├── notebooks/
│   └── california_housing_analysis.ipynb
├── outputs/
│   ├── figures/
│   │   ├── 01_target_and_feature_distributions.png
│   │   ├── 02_california_geospatial_map.png
│   │   ├── 03_correlation_heatmap.png
│   │   ├── 04_medinc_vs_target_and_outliers.png
│   │   ├── 05_model_comparison_metrics.png
│   │   ├── 06_predicted_vs_actual.png
│   │   ├── 07_residual_diagnostics.png
│   │   ├── 08_learning_curves.png
│   │   ├── 09_feature_importance.png
│   │   └── 10_spatial_error_map.png
│   └── tables/
│       ├── baseline_ablation.csv
│       ├── best_hyperparameters.json
│       ├── eda_summary.csv
│       ├── eda_summary.md
│       ├── model_comparison.csv
│       └── model_comparison.md
└── src/
    ├── __init__.py
    ├── data_loader.py
    ├── eda.py
    ├── preprocessing.py
    └── train_evaluate.py
```
