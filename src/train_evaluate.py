"""Tune and evaluate the initial Ridge Regression baseline."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline

from src.data_loader import load_splits
from src.preprocessing import (
    build_linear_preprocessor,
    build_raw_linear_preprocessor,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
ALPHA_VALUES = np.logspace(-3, 3, 13)


def _regression_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> dict[str, float]:
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _rmse(y_true: pd.Series, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def run_baseline() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the log1p ablation, select by validation RMSE, and evaluate Ridge."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    X_trn, y_trn, X_vld, y_vld, X_tst, y_tst = load_splits(random_state=42)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    candidates = [
        ("raw_standardized", build_raw_linear_preprocessor()),
        ("log1p_standardized", build_linear_preprocessor()),
    ]
    ablation_rows: list[dict[str, object]] = []
    fitted_models: dict[str, Pipeline] = {}
    validation_predictions: dict[str, np.ndarray] = {}

    for preprocessing_name, preprocessor in candidates:
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", Ridge()),
            ]
        )
        search = GridSearchCV(
            estimator=pipeline,
            param_grid={"model__alpha": ALPHA_VALUES},
            scoring="neg_root_mean_squared_error",
            cv=cv,
            refit=False,
            error_score="raise",
        )
        search_start = perf_counter()
        search.fit(X_trn, y_trn)
        tuning_time = perf_counter() - search_start

        best_alpha = float(search.best_params_["model__alpha"])
        fitted_pipeline = clone(pipeline).set_params(model__alpha=best_alpha)
        fit_start = perf_counter()
        fitted_pipeline.fit(X_trn, y_trn)
        training_time = perf_counter() - fit_start

        y_vld_pred = fitted_pipeline.predict(X_vld)
        validation_rmse = _rmse(y_vld, y_vld_pred)
        ablation_rows.append(
            {
                "preprocessing": preprocessing_name,
                "best_alpha": best_alpha,
                "best_cv_rmse": -float(search.best_score_),
                "validation_rmse": validation_rmse,
                "training_time_seconds": training_time,
                "grid_search_time_seconds": tuning_time,
            }
        )
        fitted_models[preprocessing_name] = fitted_pipeline
        validation_predictions[preprocessing_name] = y_vld_pred

    ablation = pd.DataFrame(ablation_rows).sort_values("validation_rmse")
    ablation.to_csv(TABLES_DIR / "baseline_ablation.csv", index=False)
    winning_name = str(ablation.iloc[0]["preprocessing"])
    winning_model = fitted_models[winning_name]
    winning_alpha = float(ablation.iloc[0]["best_alpha"])
    winning_row = next(
        row for row in ablation_rows if row["preprocessing"] == winning_name
    )

    y_vld_pred = validation_predictions[winning_name]
    y_tst_pred = winning_model.predict(X_tst)
    validation_metrics = _regression_metrics(y_vld, y_vld_pred)
    test_metrics = _regression_metrics(y_tst, y_tst_pred)
    capped_mask = y_tst.to_numpy() >= 5.0
    uncapped_mask = ~capped_mask
    if not capped_mask.any() or not uncapped_mask.any():
        raise ValueError("Expected both capped and uncapped samples in the test split.")

    test_rmse_uncapped = _rmse(
        y_tst.iloc[uncapped_mask],
        y_tst_pred[uncapped_mask],
    )
    test_rmse_capped = _rmse(
        y_tst.iloc[capped_mask],
        y_tst_pred[capped_mask],
    )
    comparison = pd.DataFrame(
        [
            {
                "model": "Ridge",
                "preprocessing": winning_name,
                "alpha": winning_alpha,
                "validation_rmse": validation_metrics["rmse"],
                "validation_mae": validation_metrics["mae"],
                "validation_r2": validation_metrics["r2"],
                "test_rmse": test_metrics["rmse"],
                "test_mae": test_metrics["mae"],
                "test_r2": test_metrics["r2"],
                "test_rmse_uncapped": test_rmse_uncapped,
                "test_rmse_capped": test_rmse_capped,
                "training_time_seconds": winning_row["training_time_seconds"],
                "grid_search_time_seconds": winning_row["grid_search_time_seconds"],
                "best_cv_rmse": winning_row["best_cv_rmse"],
            }
        ]
    )
    comparison.to_csv(TABLES_DIR / "model_comparison.csv", index=False)

    print("Ridge preprocessing ablation (sorted by validation RMSE):")
    print(ablation.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSelected pipeline: {winning_name} (alpha={winning_alpha:g})")
    print("\nRidge validation metrics:")
    print(
        f"RMSE: {validation_metrics['rmse']:.4f} | "
        f"MAE: {validation_metrics['mae']:.4f} | "
        f"R²: {validation_metrics['r2']:.4f}"
    )
    print("\nRidge test metrics:")
    print(
        f"RMSE: {test_metrics['rmse']:.4f} | "
        f"MAE: {test_metrics['mae']:.4f} | "
        f"R²: {test_metrics['r2']:.4f}"
    )
    print(f"Uncapped test RMSE (y < 5.0): {test_rmse_uncapped:.4f}")
    print(f"Capped test RMSE (y >= 5.0): {test_rmse_capped:.4f}")
    print(f"Training time: {winning_row['training_time_seconds']:.4f} seconds")
    print(f"\nResults saved to: {TABLES_DIR}")
    return ablation, comparison


if __name__ == "__main__":
    run_baseline()
