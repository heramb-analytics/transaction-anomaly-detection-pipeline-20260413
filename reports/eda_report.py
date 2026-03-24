"""EDA report — generates 5 exploratory charts for transaction anomaly detection.

Produces the following files in reports/figures/:
  01_amount_distribution.png          — histogram of transaction amounts
  02_anomaly_rate_by_category.png     — bar chart of anomaly rates per category
  03_amount_boxplot_by_anomaly.png    — boxplot normal vs anomaly amounts
  04_transactions_by_hour.png         — bar chart of transaction volume by hour
  05_merchant_anomaly_heatmap.png     — heatmap of anomaly rate by merchant (top 20)
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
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


def plot_amount_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    """Generate a histogram of transaction amounts with KDE overlay.

    Args:
        df: DataFrame containing at least the ``amount`` column.
        out_dir: Directory where the PNG file will be saved.

    Returns:
        Path to the saved PNG file.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(
        df["amount"],
        ax=ax,
        bins=50,
        kde=True,
        color="#4C72B0",
        edgecolor="white",
        alpha=0.75,
    )
    ax.set_title("Transaction Amount Distribution", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Amount ($)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    sns.despine(ax=ax)
    plt.tight_layout()

    out_path = out_dir / "01_amount_distribution.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_anomaly_rate_by_category(df: pd.DataFrame, out_dir: Path) -> Path:
    """Generate a bar chart of anomaly rate (%) per transaction category.

    Args:
        df: DataFrame containing at least ``category`` and ``is_anomaly`` columns.
        out_dir: Directory where the PNG file will be saved.

    Returns:
        Path to the saved PNG file.
    """
    rates = (
        df.groupby("category")["is_anomaly"]
        .mean()
        .mul(100)
        .reset_index()
        .rename(columns={"is_anomaly": "anomaly_rate_pct"})
        .sort_values("anomaly_rate_pct", ascending=False)
    )

    fig, ax = plt.subplots(figsize=(max(9, len(rates) * 1.2), 5))
    bars = ax.bar(
        rates["category"],
        rates["anomaly_rate_pct"],
        color="#DD8452",
        edgecolor="white",
        width=0.6,
    )
    for bar, val in zip(bars, rates["anomaly_rate_pct"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_title("Anomaly Rate by Transaction Category", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Category", fontsize=12)
    ax.set_ylabel("Anomaly Rate (%)", fontsize=12)
    ax.tick_params(axis="x", rotation=35)
    sns.despine(ax=ax)
    plt.tight_layout()

    out_path = out_dir / "02_anomaly_rate_by_category.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_amount_boxplot_by_anomaly(df: pd.DataFrame, out_dir: Path) -> Path:
    """Generate side-by-side boxplots of transaction amounts: normal vs anomaly.

    Args:
        df: DataFrame containing at least ``amount`` and ``is_anomaly`` columns.
        out_dir: Directory where the PNG file will be saved.

    Returns:
        Path to the saved PNG file.
    """
    plot_df = df.copy()
    plot_df["Class"] = plot_df["is_anomaly"].map({0: "Normal", 1: "Anomaly"})
    palette = {"Normal": "#4C72B0", "Anomaly": "#DD8452"}

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.boxplot(
        data=plot_df,
        x="Class",
        y="amount",
        palette=palette,
        width=0.5,
        linewidth=1.2,
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.4},
        ax=ax,
    )
    ax.set_title("Transaction Amount: Normal vs Anomaly", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Class", fontsize=12)
    ax.set_ylabel("Amount ($)", fontsize=12)
    sns.despine(ax=ax)
    plt.tight_layout()

    out_path = out_dir / "03_amount_boxplot_by_anomaly.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_transactions_by_hour(df: pd.DataFrame, out_dir: Path) -> Path:
    """Generate a bar chart of transaction volume grouped by hour of day.

    Args:
        df: DataFrame containing at least the derived ``hour`` column.
        out_dir: Directory where the PNG file will be saved.

    Returns:
        Path to the saved PNG file.
    """
    hourly = df.groupby("hour").size().reset_index(name="count")

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(
        hourly["hour"],
        hourly["count"],
        color="#55A868",
        edgecolor="white",
        width=0.7,
    )
    ax.set_title("Transaction Volume by Hour of Day", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Hour of Day (0–23)", fontsize=12)
    ax.set_ylabel("Transaction Count", fontsize=12)
    ax.set_xticks(range(0, 24))
    sns.despine(ax=ax)
    plt.tight_layout()

    out_path = out_dir / "04_transactions_by_hour.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_merchant_anomaly_heatmap(df: pd.DataFrame, out_dir: Path) -> Path:
    """Generate a heatmap of anomaly rate by merchant for the top 20 merchants.

    Top 20 merchants are selected by total transaction count. The heatmap
    displays one row per merchant with a single column showing anomaly rate (%).

    Args:
        df: DataFrame containing at least ``merchant_id`` and ``is_anomaly`` columns.
        out_dir: Directory where the PNG file will be saved.

    Returns:
        Path to the saved PNG file.
    """
    top_merchants = (
        df.groupby("merchant_id")
        .size()
        .nlargest(20)
        .index
    )
    sub = df[df["merchant_id"].isin(top_merchants)]
    merchant_rates = (
        sub.groupby("merchant_id")["is_anomaly"]
        .mean()
        .mul(100)
        .reset_index()
        .rename(columns={"is_anomaly": "anomaly_rate_pct"})
        .sort_values("anomaly_rate_pct", ascending=False)
    )

    # Pivot to 2-D matrix (merchants × single "Anomaly Rate %" column)
    heat_data = merchant_rates.set_index("merchant_id")[["anomaly_rate_pct"]]

    fig, ax = plt.subplots(figsize=(5, max(6, len(heat_data) * 0.4)))
    sns.heatmap(
        heat_data,
        ax=ax,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        linewidths=0.5,
        cbar_kws={"label": "Anomaly Rate (%)"},
        vmin=0,
    )
    ax.set_title("Anomaly Rate by Merchant (Top 20)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("", fontsize=12)
    ax.set_ylabel("Merchant ID", fontsize=12)
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)
    plt.tight_layout()

    out_path = out_dir / "05_merchant_anomaly_heatmap.png"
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
        ("01_amount_distribution.png",       plot_amount_distribution),
        ("02_anomaly_rate_by_category.png",   plot_anomaly_rate_by_category),
        ("03_amount_boxplot_by_anomaly.png",  plot_amount_boxplot_by_anomaly),
        ("04_transactions_by_hour.png",       plot_transactions_by_hour),
        ("05_merchant_anomaly_heatmap.png",   plot_merchant_anomaly_heatmap),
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
