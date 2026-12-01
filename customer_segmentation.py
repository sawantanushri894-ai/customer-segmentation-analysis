import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ==========================================
# 1. LOAD DATASET (with fallback sample data)
# ==========================================
CSV_PATH = "Mall_Customers.csv"  # Replace with your dataset path if different

try:
    df = pd.read_csv(CSV_PATH)
    print(f"Loaded '{CSV_PATH}' successfully with {df.shape[0]} rows and {df.shape[1]} columns.")
except FileNotFoundError:
    print(f"'{CSV_PATH}' not found. Generating realistic sample customer dataset...")
    rng = np.random.default_rng(42)
    n = 200
    df = pd.DataFrame({
        "CustomerID": np.arange(1, n + 1),
        "Gender": rng.choice(["Male", "Female"], size=n),
        "Age": rng.integers(18, 70, size=n),
        "Annual Income (k$)": rng.integers(15, 137, size=n),
        "Spending Score (1-100)": rng.integers(1, 100, size=n),
    })

print("\nFirst 5 rows:")
print(df.head())
print("\nMissing values:\n", df.isnull().sum())

# ==========================================
# 2. PREPROCESSING & FEATURE ENGINEERING
# ==========================================
# Standardize column names slightly if needed
df.columns = [c.strip() for c in df.columns]

# Encode Gender if present (demographics)
if "Gender" in df.columns:
    df["Gender_Num"] = df["Gender"].astype(str).str.strip().str.lower().map({"male": 0, "female": 1}).fillna(0)

# Select demographic + behavioral features for clustering
candidate_features = ["Age", "Annual Income (k$)", "Spending Score (1-100)", "Gender_Num"]
features = [col for col in candidate_features if col in df.columns]

X = df[features].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ==========================================
# 3. FIND OPTIMAL K (ELBOW + SILHOUETTE)
# ==========================================
wcss = []
sil_scores = []
k_range = range(2, 11)

for k in k_range:
    km = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    wcss.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, labels))

# Plot Elbow & Silhouette Score side by side
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

axes[0].plot(list(k_range), wcss, marker="o", linewidth=2)
axes[0].set_title("Elbow Method (WCSS)")
axes[0].set_xlabel("Number of Clusters (K)")
axes[0].set_ylabel("Inertia (WCSS)")
axes[0].grid(True, alpha=0.3)

axes[1].plot(list(k_range), sil_scores, marker="s", color="teal", linewidth=2)
axes[1].set_title("Silhouette Score by K")
axes[1].set_xlabel("Number of Clusters (K)")
axes[1].set_ylabel("Silhouette Score")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("optimal_k_analysis.png", dpi=300)
plt.show()

best_k = list(k_range)[int(np.argmax(sil_scores))]
print(f"\nHighest Silhouette Score is at K = {best_k} (score = {max(sil_scores):.3f}).")

# Use K=5 for classic Mall Customers segmentation or change to `best_k`
OPTIMAL_K = 5
kmeans = KMeans(n_clusters=OPTIMAL_K, init="k-means++", random_state=42, n_init=10)
df["Segment"] = kmeans.fit_predict(X_scaled)

# ==========================================
# 4. CUSTOMER SEGMENT PROFILING
# ==========================================
numeric_cols = [c for c in ["Age", "Annual Income (k$)", "Spending Score (1-100)"] if c in df.columns]
summary = df.groupby("Segment")[numeric_cols].agg(["count", "mean", "median"]).round(1)
print("\nSegment Summary (Demographics & Spending Behavior):")
print(summary)

if "Gender" in df.columns:
    print("\nGender Distribution per Segment (%):")
    gender_dist = pd.crosstab(df["Segment"], df["Gender"], normalize="index") * 100
    print(gender_dist.round(1))

# ==========================================
# 5. VISUALIZE CUSTOMER SEGMENTS
# ==========================================
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    hue="Segment",
    size="Age" if "Age" in df.columns else None,
    sizes=(40, 220),
    palette="tab10",
    alpha=0.85,
    edgecolor="black",
    linewidth=0.4
)
plt.title(f"Customer Segmentation (K = {OPTIMAL_K}) — Income vs. Spending Score")
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
plt.grid(True, alpha=0.25)
plt.tight_layout()
plt.savefig("customer_segments_scatter.png", dpi=300)
plt.show()

# Boxplots for Age, Income, and Spending Score across segments
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for idx, col in enumerate(numeric_cols[:3]):
    sns.boxplot(data=df, x="Segment", y=col, hue="Segment", palette="tab10", legend=False, ax=axes[idx])
    axes[idx].set_title(f"{col} by Segment")
plt.tight_layout()
plt.savefig("segment_characteristics_boxplots.png", dpi=300)
plt.show()

# ==========================================
# 6. EXPORT SEGMENTED DATA FOR REPORT / BI
# ==========================================
export_df = df.drop(columns=["Gender_Num"], errors="ignore")
export_df.to_csv("Segmented_Customers.csv", index=False)
print("\nSaved 'Segmented_Customers.csv' and chart PNGs in current directory.")
# Map cluster numbers to clear segment names
segment_names = {
    0: "High-Value Regulars",
    1: "Frequent Mid-Income Shoppers",
    2: "Budget Young Buyers",
    3: "Selective High-Earners",
}

df["Segment_Label"] = df["Segment"].map(segment_names).fillna("Other Segment")

# Save the final segmented CSV
df.drop(columns=["Gender_Num"], errors="ignore").to_csv("customer_segments_final.csv", index=False)
print("Saved customer_segments_final.csv")