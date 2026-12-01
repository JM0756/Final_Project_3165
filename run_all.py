"""Run the California Housing audit, EDA, and Ridge/MLPRegressor comparison."""

import json
from pathlib import Path

from src.data_loader import _load_california_housing, get_data_audit
from src.eda import run_eda
from src.train_evaluate import run_models


def main() -> None:
    df, _, _ = _load_california_housing()
    print("=== Data audit ===")
    get_data_audit(df)

    print("\n=== Exploratory data analysis ===")
    run_eda()

    print("\n=== Model training and evaluation ===")
    comparison, _ = run_models()

    print("\n=== Final Ridge and MLPRegressor comparison ===")
    print(
        comparison.to_string(
            index=False,
            columns=[
                "Model",
                "Validation RMSE",
                "Test RMSE",
                "Test MAE",
                "Test R^2",
                "Uncapped Test RMSE",
                "Capped Test RMSE",
                "Training Time (s)",
            ],
            float_format=lambda value: f"{value:.4f}",
        )
    )
    tables_dir = Path(__file__).resolve().parent / "outputs" / "tables"
    print("\n=== outputs/tables/model_comparison.md ===")
    print((tables_dir / "model_comparison.md").read_text(encoding="utf-8"))
    print("\n=== Best hyperparameters ===")
    print(
        json.dumps(
            json.loads(
                (tables_dir / "best_hyperparameters.json").read_text(
                    encoding="utf-8"
                )
            ),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
