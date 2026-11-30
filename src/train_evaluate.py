"""Tune, evaluate, and diagnose the California Housing regression models."""

import json
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, learning_curve
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline

from src.data_loader import load_splits
from src.preprocessing import (
    build_linear_preprocessor,
    build_raw_linear_preprocessor,
    build_tree_preprocessor,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
ALPHA_VALUES = np.logspace(-3, 3, 13)
FEATURE_NAMES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]


def _rmse(y_true: pd.Series, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _regression_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> dict[str, float]:
    return {
        "rmse": _rmse(y_true, y_pred),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _tune_and_fit(
    name: str,
    pipeline: Pipeline,
    parameter_grid: dict[str, list[Any]],
    X_trn: pd.DataFrame,
    y_trn: pd.Series,
    X_vld: pd.DataFrame,
    y_vld: pd.Series,
    cv: KFold,
) -> dict[str, Any]:
    """Tune on training folds, refit the selected estimator, and score validation."""
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        refit=False,
        n_jobs=1,
        error_score="raise",
    )
    search_start = perf_counter()
    search.fit(X_trn, y_trn)
    search_seconds = perf_counter() - search_start

    estimator = clone(pipeline).set_params(**search.best_params_)
    fit_start = perf_counter()
    estimator.fit(X_trn, y_trn)
    training_seconds = perf_counter() - fit_start
    validation_predictions = estimator.predict(X_vld)
    return {
        "name": name,
        "estimator": estimator,
        "parameters": search.best_params_,
        "cv_rmse": -float(search.best_score_),
        "search_seconds": search_seconds,
        "training_seconds": training_seconds,
        "validation_predictions": validation_predictions,
        "validation_rmse": _rmse(y_vld, validation_predictions),
    }


def _ridge_search(
    X_trn: pd.DataFrame,
    y_trn: pd.Series,
    X_vld: pd.DataFrame,
    y_vld: pd.Series,
    cv: KFold,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Preserve the raw-vs-log1p Ridge ablation and select by validation RMSE."""
    candidates = [
        ("raw_standardized", build_raw_linear_preprocessor()),
        ("log1p_standardized", build_linear_preprocessor()),
    ]
    results = []
    for preprocessing_name, preprocessor in candidates:
        pipeline = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("regressor", Ridge()),
            ]
        )
        result = _tune_and_fit(
            "Ridge",
            pipeline,
            {"regressor__alpha": ALPHA_VALUES.tolist()},
            X_trn,
            y_trn,
            X_vld,
            y_vld,
            cv,
        )
        result["parameters"]["preprocessing"] = preprocessing_name
        result["preprocessing"] = preprocessing_name
        results.append(result)

    ablation = pd.DataFrame(
        [
            {
                "preprocessing": result["preprocessing"],
                "best_alpha": result["parameters"]["regressor__alpha"],
                "best_cv_rmse": result["cv_rmse"],
                "validation_rmse": result["validation_rmse"],
                "training_time_seconds": result["training_seconds"],
                "grid_search_time_seconds": result["search_seconds"],
            }
            for result in results
        ]
    ).sort_values("validation_rmse")
    winner = min(results, key=lambda result: result["validation_rmse"])
    winner["parameters"] = {
        "preprocessing": winner["preprocessing"],
        "alpha": winner["parameters"]["regressor__alpha"],
    }
    return winner, ablation


def _save_model_comparison_figure(comparison: pd.DataFrame) -> None:
    metrics = [
        ("Test RMSE", "Test RMSE"),
        ("Test MAE", "Test MAE"),
        ("Test R^2", "Test R²"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    for ax, (column, title) in zip(axes, metrics):
        bars = ax.bar(comparison["Model"], comparison[column], color=colors)
        ax.set_title(title)
        ax.set_ylabel(title)
        ax.tick_params(axis="x", rotation=18)
        ax.grid(axis="y", alpha=0.25)
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    fig.suptitle("Held-Out Test Performance", fontsize=15)
    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "05_model_comparison_metrics.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def _save_predicted_vs_actual_figure(
    results: dict[str, dict[str, Any]],
    y_tst: pd.Series,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True, sharey=True)
    bounds = (0, max(5.2, float(y_tst.max()) + 0.1))
    for ax, name in zip(axes, results):
        predictions = results[name]["test_predictions"]
        ax.scatter(
            y_tst,
            predictions,
            s=8,
            alpha=0.2,
            color="#4C78A8",
            edgecolors="none",
            rasterized=True,
        )
        ax.plot(bounds, bounds, color="#333333", linestyle="--", linewidth=1)
        ax.axvline(5.0, color="#C44E52", linestyle=":", linewidth=1.2)
        ax.axhline(5.0, color="#C44E52", linestyle=":", linewidth=1.2)
        ax.set(
            title=name,
            xlabel="Actual MedHouseVal ($100,000s)",
            xlim=bounds,
            ylim=bounds,
        )
        ax.grid(alpha=0.2)
        ax.text(
            0.04,
            0.96,
            "$500k cap = 5.0",
            transform=ax.transAxes,
            ha="left",
            va="top",
            color="#9E3035",
            fontsize=8,
        )
    axes[0].set_ylabel("Predicted MedHouseVal ($100,000s)")
    fig.suptitle("Predicted vs. Actual Test Values", fontsize=15)
    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "06_predicted_vs_actual.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def _save_residual_figure(
    best_name: str,
    y_true: pd.Series,
    y_pred: np.ndarray,
) -> None:
    residuals = y_true.to_numpy() - y_pred
    fig, (ax_hist, ax_scatter) = plt.subplots(1, 2, figsize=(13, 5))
    ax_hist.hist(
        residuals,
        bins=50,
        color="#4C78A8",
        edgecolor="white",
        linewidth=0.35,
    )
    ax_hist.axvline(0, color="#C44E52", linestyle="--", linewidth=1.2)
    ax_hist.set(title="Residual Distribution", xlabel="Actual - predicted", ylabel="Count")
    ax_scatter.scatter(
        y_pred,
        residuals,
        s=9,
        alpha=0.25,
        color="#4C78A8",
        edgecolors="none",
        rasterized=True,
    )
    ax_scatter.axhline(0, color="#C44E52", linestyle="--", linewidth=1.2)
    ax_scatter.set(
        title="Residuals vs. Predicted",
        xlabel="Predicted MedHouseVal ($100,000s)",
        ylabel="Residual (actual - predicted)",
    )
    ax_scatter.grid(alpha=0.2)
    fig.suptitle(f"Residual Diagnostics — {best_name}", fontsize=15)
    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "07_residual_diagnostics.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def _save_learning_curves(
    results: dict[str, dict[str, Any]],
    X_trn: pd.DataFrame,
    y_trn: pd.Series,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    sizes = np.linspace(0.2, 1.0, 5)
    cv = KFold(n_splits=3, shuffle=True, random_state=42)
    for ax, (name, result) in zip(axes, results.items()):
        train_sizes, train_scores, validation_scores = learning_curve(
            estimator=result["estimator"],
            X=X_trn,
            y=y_trn,
            train_sizes=sizes,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
            shuffle=True,
            random_state=42,
        )
        train_rmse = -train_scores
        validation_rmse = -validation_scores
        train_mean = train_rmse.mean(axis=1)
        validation_mean = validation_rmse.mean(axis=1)
        ax.plot(train_sizes, train_mean, marker="o", label="Training RMSE")
        ax.plot(train_sizes, validation_mean, marker="o", label="CV validation RMSE")
        ax.fill_between(
            train_sizes,
            train_mean - train_rmse.std(axis=1),
            train_mean + train_rmse.std(axis=1),
            alpha=0.15,
        )
        ax.fill_between(
            train_sizes,
            validation_mean - validation_rmse.std(axis=1),
            validation_mean + validation_rmse.std(axis=1),
            alpha=0.15,
        )
        ax.set(title=name, xlabel="Training examples", ylabel="RMSE")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("Learning Curves (3-fold CV on Training Data)", fontsize=15)
    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "08_learning_curves.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def _save_feature_importance(
    best_result: dict[str, Any],
    ridge_estimator: Pipeline,
    X_vld: pd.DataFrame,
    y_vld: pd.Series,
) -> None:
    importance = permutation_importance(
        best_result["estimator"],
        X_vld,
        y_vld,
        scoring="neg_root_mean_squared_error",
        n_repeats=5,
        random_state=42,
        n_jobs=1,
    )
    ridge_model = ridge_estimator.named_steps["regressor"]
    coefficients = np.asarray(ridge_model.coef_)
    ridge_feature_names = ridge_estimator.named_steps[
        "preprocessor"
    ].get_feature_names_out()
    coefficient_by_feature = dict(zip(ridge_feature_names, coefficients))
    order = np.argsort(importance.importances_mean)

    fig, (ax_importance, ax_coefficients) = plt.subplots(
        1,
        2,
        figsize=(13, 6),
        sharey=True,
    )
    y_positions = np.arange(len(FEATURE_NAMES))
    ax_importance.barh(
        y_positions,
        importance.importances_mean[order],
        xerr=importance.importances_std[order],
        color="#4C78A8",
        ecolor="#333333",
        capsize=3,
    )
    ax_importance.set(
        title=f"{best_result['name']} permutation importance",
        xlabel="Increase in RMSE when shuffled",
        yticks=y_positions,
        yticklabels=np.asarray(FEATURE_NAMES)[order],
    )
    ax_importance.grid(axis="x", alpha=0.2)
    ordered_coefficients = np.asarray(
        [coefficient_by_feature[FEATURE_NAMES[index]] for index in order]
    )
    ax_coefficients.barh(
        y_positions, ordered_coefficients, color="#F58518"
    )
    ax_coefficients.axvline(0, color="#333333", linewidth=0.8)
    ax_coefficients.set(
        title="Ridge standardized coefficients",
        xlabel="Signed coefficient",
        yticks=y_positions,
        yticklabels=np.asarray(FEATURE_NAMES)[order],
    )
    ax_coefficients.grid(axis="x", alpha=0.2)
    fig.suptitle("Feature Importance and Linear Coefficients", fontsize=15)
    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "09_feature_importance.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def _save_spatial_error_map(
    X_tst: pd.DataFrame,
    y_tst: pd.Series,
    predictions: np.ndarray,
    best_name: str,
) -> None:
    absolute_errors = np.abs(y_tst.to_numpy() - predictions)
    fig, ax = plt.subplots(figsize=(11, 8))
    points = ax.scatter(
        X_tst["Longitude"],
        X_tst["Latitude"],
        c=absolute_errors,
        s=13,
        cmap="magma",
        alpha=0.75,
        linewidths=0,
    )
    colorbar = fig.colorbar(points, ax=ax, pad=0.02, shrink=0.86)
    colorbar.set_label("Absolute test error ($100,000s)")
    ax.set(
        title=f"Spatial Distribution of Absolute Test Error — {best_name}",
        xlabel="Longitude",
        ylabel="Latitude",
        xlim=(-125, -113),
        ylim=(32, 42),
    )
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "10_spatial_error_map.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def _write_comparison_markdown(comparison: pd.DataFrame) -> None:
    columns = [
        "Model",
        "Validation RMSE",
        "Test RMSE",
        "Test MAE",
        "Test R^2",
        "Uncapped Test RMSE",
        "Capped Test RMSE",
        "Training Time (s)",
    ]
    lines = [
        "# Model Comparison",
        "",
        "Validation and held-out test performance for the selected Ridge, MLP, "
        "and HistGradientBoosting models. Hyperparameter selection used only "
        "training folds; the validation set selected the reported Ridge "
        "preprocessing variant and diagnostic best model.",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in comparison.iterrows():
        values = [str(row["Model"])] + [
            f"{row[column]:.4f}" for column in columns[1:]
        ]
        lines.append("| " + " | ".join(values) + " |")
    lines.append("")
    (TABLES_DIR / "model_comparison.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def run_models() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Tune all model families, evaluate their holdouts, and save diagnostics."""
    total_start = perf_counter()
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    X_trn, y_trn, X_vld, y_vld, X_tst, y_tst = load_splits(random_state=42)
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    ridge_result, ablation = _ridge_search(X_trn, y_trn, X_vld, y_vld, cv)
    ablation.to_csv(TABLES_DIR / "baseline_ablation.csv", index=False)
    mlp_pipeline = Pipeline(
        [
            ("preprocessor", build_linear_preprocessor()),
            (
                "regressor",
                MLPRegressor(
                    early_stopping=True,
                    random_state=42,
                    max_iter=250,
                    n_iter_no_change=10,
                    validation_fraction=0.1,
                ),
            ),
        ]
    )
    mlp_result = _tune_and_fit(
        "MLPRegressor",
        mlp_pipeline,
        {
            "regressor__hidden_layer_sizes": [(64,), (64, 32)],
            "regressor__alpha": [0.0001, 0.001],
        },
        X_trn,
        y_trn,
        X_vld,
        y_vld,
        cv,
    )
    tree_pipeline = Pipeline(
        [
            ("preprocessor", build_tree_preprocessor()),
            (
                "regressor",
                HistGradientBoostingRegressor(
                    random_state=42,
                    early_stopping=True,
                ),
            ),
        ]
    )
    tree_result = _tune_and_fit(
        "HistGradientBoostingRegressor",
        tree_pipeline,
        {
            "regressor__max_iter": [100, 200],
            "regressor__max_leaf_nodes": [15, 31],
        },
        X_trn,
        y_trn,
        X_vld,
        y_vld,
        cv,
    )
    results = {
        "Ridge": ridge_result,
        "MLPRegressor": mlp_result,
        "HistGradientBoostingRegressor": tree_result,
    }

    comparison_rows = []
    for name, result in results.items():
        validation_predictions = result["validation_predictions"]
        test_predictions = result["estimator"].predict(X_tst)
        result["test_predictions"] = test_predictions
        validation_metrics = _regression_metrics(y_vld, validation_predictions)
        test_metrics = _regression_metrics(y_tst, test_predictions)
        capped_mask = y_tst.to_numpy() >= 5.0
        uncapped_mask = ~capped_mask
        if not capped_mask.any() or not uncapped_mask.any():
            raise ValueError("Expected capped and uncapped samples in the test split.")
        result["test_rmse_uncapped"] = _rmse(
            y_tst.iloc[uncapped_mask],
            test_predictions[uncapped_mask],
        )
        result["test_rmse_capped"] = _rmse(
            y_tst.iloc[capped_mask],
            test_predictions[capped_mask],
        )
        comparison_rows.append(
            {
                "Model": name,
                "Validation RMSE": validation_metrics["rmse"],
                "Test RMSE": test_metrics["rmse"],
                "Test MAE": test_metrics["mae"],
                "Test R^2": test_metrics["r2"],
                "Uncapped Test RMSE": result["test_rmse_uncapped"],
                "Capped Test RMSE": result["test_rmse_capped"],
                "Training Time (s)": result["training_seconds"],
            }
        )
    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(TABLES_DIR / "model_comparison.csv", index=False)
    _write_comparison_markdown(comparison)

    hyperparameters = {
        name: {
            "best_parameters": result["parameters"],
            "best_cv_rmse": result["cv_rmse"],
            "validation_rmse": result["validation_rmse"],
        }
        for name, result in results.items()
    }
    (TABLES_DIR / "best_hyperparameters.json").write_text(
        json.dumps(hyperparameters, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    best_name = min(results, key=lambda model_name: results[model_name]["validation_rmse"])
    best_result = results[best_name]
    _save_model_comparison_figure(comparison)
    _save_predicted_vs_actual_figure(results, y_tst)
    _save_residual_figure(
        best_name,
        y_tst,
        best_result["test_predictions"],
    )
    _save_learning_curves(results, X_trn, y_trn)
    _save_feature_importance(best_result, ridge_result["estimator"], X_vld, y_vld)
    _save_spatial_error_map(
        X_tst,
        y_tst,
        best_result["test_predictions"],
        best_name,
    )

    total_seconds = perf_counter() - total_start
    print("Ridge preprocessing ablation:")
    print(ablation.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print("\nModel comparison:")
    print(comparison.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nBest model by validation RMSE: {best_name}")
    print(f"Total training, tuning, and diagnostics time: {total_seconds:.1f} seconds")
    print(f"Tables saved to: {TABLES_DIR}")
    print(f"Figures saved to: {FIGURES_DIR}")
    return comparison, hyperparameters


if __name__ == "__main__":
    run_models()
