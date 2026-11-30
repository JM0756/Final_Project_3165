"""Exploratory analysis and publication-quality summaries for California Housing."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data_loader import _load_california_housing


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
FEATURE_COLUMNS = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
DISTRIBUTION_COLUMNS = [*FEATURE_COLUMNS, "MedHouseVal"]
TAIL_COLUMNS = ["AveRooms", "AveBedrms", "Population", "AveOccup"]


def _write_markdown_summary(summary: pd.DataFrame, path: Path) -> None:
    columns = ["Feature", *summary.columns]
    rows = [
        [str(index), *(f"{value:.4f}" for value in row)]
        for index, row in summary.iterrows()
    ]
    widths = [
        max(len(column), *(len(row[index]) for row in rows))
        for index, column in enumerate(columns)
    ]

    def format_row(values: list[str]) -> str:
        return "| " + " | ".join(
            value.ljust(widths[index]) for index, value in enumerate(values)
        ) + " |"

    markdown = [
        "# California Housing EDA Summary",
        "",
        "Descriptive statistics, skewness, and 99th-percentile values for each "
        "numeric dataset column.",
        "",
        format_row(columns),
        "| " + " | ".join("-" * width for width in widths) + " |",
        *(format_row(row) for row in rows),
        "",
    ]
    path.write_text("\n".join(markdown), encoding="utf-8")


def _save_distribution_figure(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    fig.suptitle("California Housing Feature and Target Distributions", fontsize=17)

    for column, ax in zip(DISTRIBUTION_COLUMNS, axes.flat):
        values = df[column].dropna()
        ax.hist(
            values,
            bins=45,
            color="#4C78A8",
            edgecolor="white",
            linewidth=0.35,
        )
        ax.set_yscale("log")
        ax.set_title(column, fontsize=11, fontweight="bold")
        ax.set_xlabel(column)
        ax.set_ylabel("Count (log scale)")
        ax.text(
            0.97,
            0.94,
            f"Skewness: {values.skew():.2f}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
        )

        if column == "MedHouseVal":
            ax.axvline(5.0, color="#C44E52", linestyle="--", linewidth=1.8)
            cap_label = "Target cap: $500k (5.0)"
        elif column == "HouseAge":
            ax.axvline(52, color="#C44E52", linestyle="--", linewidth=1.8)
            cap_label = "Age cap: 52 years"
        else:
            continue

        ax.text(
            0.04,
            0.78,
            cap_label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            color="#9E3035",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": "#C44E52",
                "alpha": 0.9,
            },
        )

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(
        FIGURES_DIR / "01_target_and_feature_distributions.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def _save_geospatial_figure(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 8))
    population_max = df["Population"].max()
    sizes = 8 + 38 * (df["Population"] / population_max).pow(0.5)
    points = ax.scatter(
        df["Longitude"],
        df["Latitude"],
        c=df["MedHouseVal"],
        s=sizes,
        cmap="viridis",
        alpha=0.62,
        linewidths=0,
    )
    colorbar = fig.colorbar(points, ax=ax, pad=0.02, shrink=0.84)
    colorbar.set_label("Median house value ($100,000s)")
    ax.set(
        title="California Housing Values by Location",
        xlabel="Longitude",
        ylabel="Latitude",
        xlim=(-125, -113),
        ylim=(32, 42),
    )
    ax.grid(color="#888888", alpha=0.2, linewidth=0.6)
    ax.text(
        0.02,
        0.02,
        "Marker size scales with population",
        transform=ax.transAxes,
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "#BBBBBB", "alpha": 0.9},
    )

    locations = [
        ("SF Bay Area", (-122.4, 37.77), (-124.45, 38.45)),
        ("Los Angeles", (-118.24, 34.05), (-120.25, 34.55)),
        ("San Diego", (-117.16, 32.72), (-118.35, 32.2)),
    ]
    for label, point_xy, text_xy in locations:
        ax.annotate(
            label,
            xy=point_xy,
            xytext=text_xy,
            fontsize=10,
            fontweight="bold",
            arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 1.1},
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "white",
                "edgecolor": "#666666",
                "alpha": 0.92,
            },
        )

    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "02_california_geospatial_map.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def _save_correlation_figure(df: pd.DataFrame) -> None:
    correlation = df.corr(method="pearson")
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        correlation,
        ax=ax,
        annot=True,
        fmt=".2f",
        cmap="vlag",
        center=0,
        square=True,
        linewidths=0.5,
        annot_kws={"size": 8},
        cbar_kws={"label": "Pearson correlation", "shrink": 0.82},
    )
    ax.set_title("Pearson Correlation Matrix", fontsize=16, pad=16)
    ax.tick_params(axis="x", labelrotation=40, labelsize=9)
    ax.tick_params(axis="y", labelrotation=0, labelsize=9)
    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "03_correlation_heatmap.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def _save_target_and_outliers_figure(df: pd.DataFrame) -> None:
    fig, (ax_scatter, ax_box) = plt.subplots(
        1,
        2,
        figsize=(15, 7),
        gridspec_kw={"width_ratios": [1.2, 1]},
    )
    ax_scatter.scatter(
        df["MedInc"],
        df["MedHouseVal"],
        s=9,
        alpha=0.22,
        color="#4C78A8",
        edgecolors="none",
        rasterized=True,
    )
    ax_scatter.axhline(
        5.0,
        color="#C44E52",
        linestyle="--",
        linewidth=1.8,
        label="Target ceiling (5.0)",
    )
    ax_scatter.set(
        title="Median Income vs. House Value",
        xlabel="Median income ($10,000s)",
        ylabel="Median house value ($100,000s)",
    )
    ax_scatter.legend(loc="lower right", frameon=True)
    ax_scatter.text(
        0.98,
        0.96,
        "Values at 5.0 are capped at $500k",
        transform=ax_scatter.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={"facecolor": "white", "edgecolor": "#DDDDDD", "alpha": 0.9},
    )

    long_tails = df[TAIL_COLUMNS].melt(var_name="Feature", value_name="Value")
    sns.boxplot(
        data=long_tails,
        x="Value",
        y="Feature",
        order=TAIL_COLUMNS,
        orient="h",
        ax=ax_box,
        color="#72A0C1",
        flierprops={
            "marker": ".",
            "markersize": 1.5,
            "markerfacecolor": "#333333",
            "markeredgecolor": "#333333",
            "alpha": 0.18,
        },
    )
    ax_box.set_xscale("log")
    ax_box.set(
        title="Long-Tailed Feature Outliers",
        xlabel="Feature value (log scale)",
        ylabel="",
    )
    ax_box.grid(axis="x", which="both", alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        FIGURES_DIR / "04_medinc_vs_target_and_outliers.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


def run_eda() -> pd.DataFrame:
    """Create EDA tables and figures, print summary observations, and return statistics."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df, _, _ = _load_california_housing()
    summary = df.describe().T
    summary["skewness"] = df.skew()
    summary["99th_percentile"] = df.quantile(0.99)
    summary.to_csv(TABLES_DIR / "eda_summary.csv", float_format="%.6f")
    _write_markdown_summary(summary, TABLES_DIR / "eda_summary.md")

    sns.set_theme(style="whitegrid", context="notebook")
    _save_distribution_figure(df)
    _save_geospatial_figure(df)
    _save_correlation_figure(df)
    _save_target_and_outliers_figure(df)

    capped_count = int((df["MedHouseVal"] >= 5.0).sum())
    capped_percentage = 100 * capped_count / len(df)
    feature_correlations = df[FEATURE_COLUMNS].corrwith(df["MedHouseVal"])
    strongest_feature = feature_correlations.abs().idxmax()
    strongest_correlation = feature_correlations[strongest_feature]
    feature_skewness = df[FEATURE_COLUMNS].skew()
    most_skewed_feature = feature_skewness.abs().idxmax()

    print("Top 3 data observations:")
    print(
        f"1. {capped_count:,} target values ({capped_percentage:.2f}%) are "
        "at or above the $500k cap (MedHouseVal = 5.0)."
    )
    print(
        f"2. {strongest_feature} has the strongest linear association with "
        f"MedHouseVal (Pearson r = {strongest_correlation:.3f})."
    )
    print(
        f"3. {most_skewed_feature} is the most skewed feature "
        f"(skewness = {feature_skewness[most_skewed_feature]:.2f}; "
        f"99th percentile = {summary.loc[most_skewed_feature, '99th_percentile']:.2f})."
    )
    print(f"\nSummary tables saved to: {TABLES_DIR}")
    print(f"Figures saved to: {FIGURES_DIR}")
    return summary


if __name__ == "__main__":
    run_eda()
