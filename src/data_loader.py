"""Load, audit, and split the California Housing dataset."""

import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split


def _load_california_housing() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Fetch the dataset as pandas objects and validate its expected dimensions."""
    dataset = fetch_california_housing(as_frame=True)
    df = dataset.frame
    X = dataset.data
    y = dataset.target

    assert len(df) >= 10000, f"Expected at least 10000 rows, got {len(df)}."
    assert X.shape[1] >= 5, f"Expected at least 5 features, got {X.shape[1]}."
    return df, X, y


def get_data_audit(df: pd.DataFrame) -> dict[str, object]:
    """Print and return dataset structure, quality, capped values, and tail metrics."""
    capped_target_count = int((df["MedHouseVal"] >= 5.0).sum())
    capped_house_age_count = int((df["HouseAge"] >= 52).sum())
    row_count = len(df)

    audit: dict[str, object] = {
        "shape": df.shape,
        "dtypes": df.dtypes,
        "missing_values": df.isna().sum(),
        "duplicate_count": int(df.duplicated().sum()),
        "capped_target_count": capped_target_count,
        "capped_target_percentage": (
            100.0 * capped_target_count / row_count if row_count else 0.0
        ),
        "capped_house_age_count": capped_house_age_count,
        "capped_house_age_percentage": (
            100.0 * capped_house_age_count / row_count if row_count else 0.0
        ),
        "percentile_99": df[
            ["AveRooms", "AveBedrms", "Population", "AveOccup"]
        ].quantile(0.99),
    }

    print(f"Shape: {audit['shape']}")
    print("\nDtypes:")
    print(audit["dtypes"])
    print("\nMissing values:")
    print(audit["missing_values"])
    print(f"\nDuplicate rows: {audit['duplicate_count']}")
    print(
        "Capped MedHouseVal (>= 5.0): "
        f"{capped_target_count} ({audit['capped_target_percentage']:.2f}%)"
    )
    print(
        "Capped HouseAge (>= 52): "
        f"{capped_house_age_count} ({audit['capped_house_age_percentage']:.2f}%)"
    )
    print("\n99th-percentile values:")
    print(audit["percentile_99"])
    return audit


def load_splits(
    random_state: int = 42,
) -> tuple[
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
    pd.Series,
]:
    """Return 70% train, 15% validation, and 15% test splits before preprocessing."""
    _, X, y = _load_california_housing()
    X_trn, X_remaining, y_trn, y_remaining = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=random_state,
    )
    X_vld, X_tst, y_vld, y_tst = train_test_split(
        X_remaining,
        y_remaining,
        test_size=0.50,
        random_state=random_state,
    )
    return X_trn, y_trn, X_vld, y_vld, X_tst, y_tst


if __name__ == "__main__":
    df, _, _ = _load_california_housing()
    get_data_audit(df)

    X_trn, y_trn, X_vld, y_vld, X_tst, y_tst = load_splits()
    print("\nSplit shapes:")
    print(f"Train:      X={X_trn.shape}, y={y_trn.shape}")
    print(f"Validation: X={X_vld.shape}, y={y_vld.shape}")
    print(f"Test:       X={X_tst.shape}, y={y_tst.shape}")
