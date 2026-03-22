"""EDA report — generates 5 exploratory charts for transaction anomaly detection."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "reports" / "figures"


def load_data(parquet_path: Path) -> pd.DataFrame:
    """Load and preprocess the cleaned transaction parquet file.

    Args:
        parquet_path: Absolute path to the clean.parquet file.

    Returns:
        DataFrame with a parsed ``timestamp`` column and a derived ``hour``
        column (0–23) extracted from the transaction timestamp.
    """
    df = pd.read_parquet(parquet_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour
    return df


def plot_amount_distribution(df: pd.DataFrame, out_dir: Path) -> Path:
    """Generate a histogram of transaction amounts with a log-scale x-axis.

    Anomalous and normal transactions are overlaid in different colours so
    the distributional difference is immediately visible.

    Args:
        df: DataFrame containing at least ``amount`` and ``is_anomaly`` columns.
        out_dir: Directory where the PNG file will be saved.

    Returns:
        Path to the saved PNG file.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    label_map = {0: "Normal", 1: "Anomaly"}
    colours = {0: "#4C72B0", 1: "#DD8452"}

    bins = np.logspace(np.log10(df["amount"].min()), np.log10(df["amount"].max()), 50)

    for label, grp in df.groupby("is_anomaly"):
        ax.hist(
            grp["amount"],
            bins=bins,
            alpha=0.65,
            color=colours[label],
            label=label_map[label],
            edgecolor="white",
            linewidth=0.4,
        )

    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.set_xlabel("Amount (log scale)", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Transaction Amount Distribution", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    plt.tight_layout()

    out_path = out_dir / "01_amount_distribution.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_anomaly_rate_by_category(df: pd.DataFrame, out_dir: Path) -> Path:
    """Generate a bar chart of anomaly rate per transaction category.

    The bars are sorted in descending order of anomaly rate so the highest-risk
    categories are immediately visible.

    Args:
        df: DataFrame containing at least ``category`` and ``is_anomaly`` columns.
        out_dir: Directory where the PNG file will be saved.

    Returns:
        Path to the saved PNG file.
    """
    anom_rate = (
        df.groupby("category")["is_anomaly"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
    )
    anom_rate.columns = ["category", "anomaly_rate"]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(
        anom_rate["category"],
        anom_rate["anomaly_rate"],
        color="#DD8452",
        edgecolor="white",
        linewidth=0.6,
    )

    # Annotate each bar with its percentage
    for bar, rate in zip(bars, anom_rate["anomaly_rate"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.002,
            f"{rate:.1%}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xlabel("Category", fontsize=11)
    ax.set_ylabel("Anomaly Rate", fontsize=11)
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1))
    ax.set_title("Anomaly Rate by Category", fontsize=13, fontweight="bold")
    ax.set_ylim(0, anom_rate["anomaly_rate"].max() * 1.2)
    plt.tight_layout()

    out_path = out_dir / "02_anomaly_rate_by_category.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_amount_boxplot_by_label(df: pd.DataFrame, out_dir: Path) -> Path:
    """Generate a boxplot of transaction amount grouped by anomaly label.

    Args:
        df: DataFrame containing at least ``amount`` and ``is_anomaly`` columns.
        out_dir: Directory where the PNG file will be saved.

    Returns:
        Path to the saved PNG file.
    """
    groups = [
        df.loc[df["is_anomaly"] == 0, "amount"].values,
        df.loc[df["is_anomaly"] == 1, "amount"].values,
    ]
    labels = ["Normal (0)", "Anomaly (1)"]
    colours = ["#4C72B0", "#DD8452"]

    fig, ax = plt.subplots(figsize=(8, 6))
    bp = ax.boxplot(
        groups,
        tick_labels=labels,
        patch_artist=True,
        medianprops=dict(color="black", linewidth=2),
        flierprops=dict(marker="o", markerfacecolor="grey", markersize=3, alpha=0.4),
    )

    for patch, colour in zip(bp["boxes"], colours):
        patch.set_facecolor(colour)
        patch.set_alpha(0.75)

    ax.set_xlabel("Label", fontsize=11)
    ax.set_ylabel("Amount ($)", fontsize=11)
    ax.set_title("Transaction Amount by Anomaly Label", fontsize=13, fontweight="bold")
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    plt.tight_layout()

    out_path = out_dir / "03_amount_boxplot_by_label.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_hourly_transaction_volume(df: pd.DataFrame, out_dir: Path) -> Path:
    """Generate a line chart of transaction count by hour of day.

    Args:
        df: DataFrame containing at least an ``hour`` column (0–23).
        out_dir: Directory where the PNG file will be saved.

    Returns:
        Path to the saved PNG file.
    """
    hourly = df.groupby("hour").size().reindex(range(24), fill_value=0)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        hourly.index,
        hourly.values,
        marker="o",
        color="#4C72B0",
        linewidth=2,
        markersize=5,
    )
    ax.fill_between(hourly.index, hourly.values, alpha=0.15, color="#4C72B0")

    ax.set_xticks(range(24))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(24)], rotation=45, ha="right", fontsize=8)
    ax.set_xlabel("Hour of Day", fontsize=11)
    ax.set_ylabel("Transaction Count", fontsize=11)
    ax.set_title("Hourly Transaction Volume", fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()

    out_path = out_dir / "04_hourly_transaction_volume.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_correlation_heatmap(df: pd.DataFrame, out_dir: Path) -> Path:
    """Generate a correlation heatmap of numeric features.

    Draws the heatmap using only matplotlib (no seaborn), annotating each cell
    with the Pearson correlation coefficient.

    Args:
        df: DataFrame from which numeric columns will be selected automatically.
        out_dir: Directory where the PNG file will be saved.

    Returns:
        Path to the saved PNG file.
    """
    numeric_df = df.select_dtypes(include="number")
    corr = numeric_df.corr()
    cols = corr.columns.tolist()
    n = len(cols)

    fig, ax = plt.subplots(figsize=(max(6, n * 1.5), max(5, n * 1.2)))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")

    # Annotate cells
    for i in range(n):
        for j in range(n):
            val = corr.values[i, j]
            text_colour = "white" if abs(val) > 0.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=10, color=text_colour)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels(cols, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Correlation Heatmap — Numeric Features", fontsize=13, fontweight="bold")
    plt.tight_layout()

    out_path = out_dir / "05_correlation_heatmap.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    """Run all five EDA charts and save them to reports/figures/.

    Creates the output directory if it does not already exist.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    df = load_data(PROCESSED_DIR / "clean.parquet")
    print(f"   Loaded {len(df):,} rows · {len(df.columns)} columns")

    chart_funcs = [
        ("01_amount_distribution.png",       plot_amount_distribution),
        ("02_anomaly_rate_by_category.png",  plot_anomaly_rate_by_category),
        ("03_amount_boxplot_by_label.png",   plot_amount_boxplot_by_label),
        ("04_hourly_transaction_volume.png", plot_hourly_transaction_volume),
        ("05_correlation_heatmap.png",       plot_correlation_heatmap),
    ]

    for idx, (filename, func) in enumerate(chart_funcs, start=1):
        out_path = func(df, FIGURES_DIR)
        size_kb = out_path.stat().st_size // 1024
        print(f"   📊 Saved chart {idx}/5: {out_path.name} ({size_kb} KB)")

    print("   ✅ Subagent B done — 5 charts saved to reports/figures/")


if __name__ == "__main__":
    main()
