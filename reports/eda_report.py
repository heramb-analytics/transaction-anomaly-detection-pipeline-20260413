"""EDA report — generates 5 exploratory charts for transaction data."""

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(PROCESSED_DIR / "clean.parquet")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["hour"] = df["timestamp"].dt.hour

# 1 — Amount distribution
fig, ax = plt.subplots(figsize=(10, 5))
for label, grp in df.groupby("is_anomaly"):
    ax.hist(grp["amount"], bins=50, alpha=0.6, label=f"{'Anomaly' if label else 'Normal'}")
ax.set_xlabel("Amount"); ax.set_ylabel("Count"); ax.set_title("Transaction Amount Distribution")
ax.legend(); plt.tight_layout()
p = FIGURES_DIR / "01_amount_distribution.png"
fig.savefig(p, dpi=100); plt.close()
print(f"   📊 Saved: {p.name}")

# 2 — Anomaly rate by category
anom_rate = df.groupby("category")["is_anomaly"].mean().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(10, 5))
anom_rate.plot(kind="bar", ax=ax, color="coral")
ax.set_ylabel("Anomaly Rate"); ax.set_title("Anomaly Rate by Category"); plt.tight_layout()
p = FIGURES_DIR / "02_anomaly_by_category.png"
fig.savefig(p, dpi=100); plt.close()
print(f"   📊 Saved: {p.name}")

# 3 — Amount boxplot by category
fig, ax = plt.subplots(figsize=(12, 6))
df.boxplot(column="amount", by="category", ax=ax)
ax.set_title("Amount by Category"); plt.suptitle(""); plt.tight_layout()
p = FIGURES_DIR / "03_amount_boxplot.png"
fig.savefig(p, dpi=100); plt.close()
print(f"   📊 Saved: {p.name}")

# 4 — Hourly transaction volume
hourly = df.groupby("hour").size()
fig, ax = plt.subplots(figsize=(10, 5))
hourly.plot(kind="line", marker="o", ax=ax)
ax.set_xlabel("Hour of Day"); ax.set_ylabel("Transactions"); ax.set_title("Hourly Transaction Volume")
plt.tight_layout()
p = FIGURES_DIR / "04_hourly_transaction_volume.png"
fig.savefig(p, dpi=100); plt.close()
print(f"   📊 Saved: {p.name}")

# 5 — Correlation heatmap
numeric = df.select_dtypes(include="number")
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(numeric.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
ax.set_title("Correlation Heatmap"); plt.tight_layout()
p = FIGURES_DIR / "05_correlation_heatmap.png"
fig.savefig(p, dpi=100); plt.close()
print(f"   📊 Saved: {p.name}")

print("   ✅ Subagent B done — 5 charts saved to reports/figures/")
