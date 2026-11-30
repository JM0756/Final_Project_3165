# Predicting California Housing Prices

This project will develop a reproducible machine learning workflow to predict
California district-level median house values from census-derived features.

## Dataset

The project uses the California Housing dataset provided by
[`fetch_california_housing`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html)
in scikit-learn. The data are based on the 1990 California census and are
downloaded and cached by scikit-learn when first loaded.

## Environment setup

Use Python 3.9 or newer. From the project root, create and activate a virtual
environment, then install the project dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the initial data audit and verify the train, validation, and test splits:

```bash
python -m src.data_loader
```
