"""EDA report — generates 5 exploratory charts for transaction anomaly detection.

Produces the following files in reports/figures/:
  01_target_distribution.png
  02_feature_correlations.png
  03_missing_values.png
  04_amount_distribution.png
  05_category_breakdown.png
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import seaborn as sns
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "reports" / "figures"


def load_data(parquet_path: Path) -> pd.DataFrame:
    """Load and preprocess the cleaned transaction parquet file.

    Args:
        parquet_path: Absolute path to the clean.parquet file.

    Returns:
        DataFrame with parsed timestamp and derived hour column.
    """
    df = pd.read_parquet(parquet_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    return df


def plot_target_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    """Generate a bar chart of is_anomaly value counts (0 vs 1).

    Args:
        df: DataFrame containing at least the ``is_anomaly`` column.
        out_dir: Directory where the PNG file will be saved.

    Returns:
        Path to the saved PNG file.
    """
    counts = df["is_anomaly"].value_counts().sort_index()
    labels = [f"Normal ({counts.index[0]})", f"Anomaly ({counts.index[-1]})"]
    colors = ["#4C72B0", "#DD8452"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(labels, counts.values, color=colors, edgecolor="white", width=0.5)

    for bar, count in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts.values) * 0.01,
            f"{count:,}",
            ha="center",
            va="bottom",
            fontsize=12,
            fontweight="bold",
        )

    ax.set_title("Target Distribution: is_anomaly", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Class", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_ylim(0, max(counts.values) * 1.15)
    sns.despine(ax=ax)
    plt.tight_layout()

    out_path = out_dir / "01_target_distribution.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_feature_correlations(df: pd.DataFrame, out_dir: Path) -> Path:
    """Generate a correlation heatmap of numeric features.

    Args:
        df: DataFrame from which numeric columns will be selected automatically.
        out_dir: Directory where the PNG file will be saved.

    Returns:
        Path to the saved PNG file.
    """
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    corr = df[numeric_cols].corr()
    n = len(numeric_cols)

    fig, ax = plt.subplots(figsize=(max(6, n * 1.5), max(5, n * 1.2)))
    sns.heatmap(
        corr,
        ax=ax,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        square=True,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold", pad=12)
    plt.tight_layout()

    out_path = out_dir / "02_feature_correlations.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_missing_values(df: pd.DataFrame, out_dir: Path) -> Path:
    """Generate a bar chart showing null counts per column.

    Args:
        df: Input DataFrame to inspect for missing values.
        out_dir: Directory where the PNG file will be saved.

    Returns:
        Path to the saved PNG file.
    """
    null_counts = df.isnull().sum().sort_values(ascending=False)
    colors = ["#DD8452" if v > 0 else "#4C72B0" for v in null_counts.values]

    fig, ax = plt.subplots(figsize=(max(8, len(null_counts) * 1.2), 5))
    bars = ax.bar(null_counts.index, null_counts.values, color=colors, edgecolor="white", width=0.6)

    for bar, val in zip(bars, null_counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.05,
            str(int(val)),
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
        )

    ax.set_title("Missing Values per Column", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Column", fontsize=12)
    ax.set_ylabel("Null Count", fontsize=12)
    ax.set_ylim(0, max(null_counts.values) + max(1, null_counts.values.max() * 0.15))
    ax.tick_params(axis="x", rotation=30)
    sns.despine(ax=ax)
    plt.tight_layout()

    out_path = out_dir / "03_missing_values.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_amount_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    """Generate a histogram/KDE of transaction amounts split by is_anomaly.

    Args:
        df: DataFrame containing at least ``amount`` and ``is_anomaly`` columns.
        out_dir: Directory where the PNG file will be saved.

    Returns:
        Path to the saved PNG file.
    """
    label_map = {0: "Normal", 1: "Anomaly"}
    palette = {0: "#4C72B0", 1: "#DD8452"}

    fig, ax = plt.subplots(figsize=(9, 5))
    for label, group in df.groupby("is_anomaly"):
        sns.histplot(
            group["amount"],
            ax=ax,
            kde=True,
            bins=40,
            color=palette[label],
            alpha=0.55,
            label=label_map[label],
            edgecolor="none",
        )

    ax.set_title("Transaction Amount Distribution by Class", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Amount", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.legend(title="Class", fontsize=11, title_fontsize=11)
    sns.despine(ax=ax)
    plt.tight_layout()

    out_path = out_dir / "04_amount_distribution.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_category_breakdown(df: pd.DataFrame, out_dir: Path) -> Path:
    """Generate a stacked bar chart of transaction counts by category colored by is_anomaly.

    Args:
        df: DataFrame containing at least ``category`` and ``is_anomaly`` columns.
        out_dir: Directory where the PNG file will be saved.

    Returns:
        Path to the saved PNG file.
    """
    counts = (
        df.groupby(["category", "is_anomaly"])
        .size()
        .unstack(fill_value=0)
        .rename(columns={0: "Normal", 1: "Anomaly"})
    )
    counts = counts.sort_values("Normal", ascending=False)

    fig, ax = plt.subplots(figsize=(max(9, len(counts) * 1.3), 6))
    counts.plot(
        kind="bar",
        stacked=True,
        ax=ax,
        color=["#4C72B0", "#DD8452"],
        edgecolor="white",
        width=0.7,
    )
    ax.set_title("Transaction Count by Category (Stacked by Class)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Category", fontsize=12)
    ax.set_ylabel("Transaction Count", fontsize=12)
    ax.legend(title="Class", fontsize=11, title_fontsize=11, loc="upper right")
    ax.tick_params(axis="x", rotation=35)
    sns.despine(ax=ax)
    plt.tight_layout()

    out_path = out_dir / "05_category_breakdown.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    """Run all five EDA chart generators and save them to reports/figures/.

    Creates the output directory if it does not already exist.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    df = load_data(PROCESSED_DIR / "clean.parquet")
    print(f"   Loaded {len(df):,} rows x {len(df.columns)} cols")
    print()

    chart_funcs = [
        ("01_target_distribution.png",  plot_target_distribution),
        ("02_feature_correlations.png", plot_feature_correlations),
        ("03_missing_values.png",       plot_missing_values),
        ("04_amount_distribution.png",  plot_amount_distribution),
        ("05_category_breakdown.png",   plot_category_breakdown),
    ]

    for idx, (filename, func) in enumerate(chart_funcs, start=1):
        print(f"Generating chart {idx}/5: {filename}...")
        out_path = func(df, FIGURES_DIR)
        size_kb = out_path.stat().st_size // 1024
        print(f"   Saved: {out_path} ({size_kb} KB)")

    print()
    print("All 5 EDA charts saved to:", FIGURES_DIR)

    # Verify all required files exist
    required = [name for name, _ in chart_funcs]
    missing = [f for f in required if not (FIGURES_DIR / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing expected chart files: {missing}")
    print("Verification: all 5 PNG files confirmed present.")
    print("   Subagent B done — 5 charts saved to reports/figures/")


if __name__ == "__main__":
    main()
