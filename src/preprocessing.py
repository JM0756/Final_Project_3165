"""Leakage-free preprocessing utilities for California Housing models."""

from typing import Literal

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.pipeline import Pipeline


LOG_FEATURES = ["AveRooms", "AveBedrms", "Population", "AveOccup"]


def build_linear_preprocessor() -> Pipeline:
    """Log-transform selected skewed features, then standardize every feature.

    The scaler is part of the returned pipeline, so it is fit only on the
    training portion supplied to each cross-validation fold or final fit.
    """
    log_transform = ColumnTransformer(
        transformers=[
            (
                "log1p",
                FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                LOG_FEATURES,
            )
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("log_transform", log_transform),
            ("scaler", StandardScaler()),
        ]
    )


def build_raw_linear_preprocessor() -> StandardScaler:
    """Standardize all raw features without applying log transforms."""
    return StandardScaler()


def build_tree_preprocessor() -> Literal["passthrough"]:
    """Return inputs unchanged for tree-based ensembles.

    Tree splits depend on feature ordering and thresholds rather than feature
    magnitudes, so scaling is unnecessary. Monotonic log transforms also
    preserve ordering and generally add no value for tree-based models.
    """
    return "passthrough"
