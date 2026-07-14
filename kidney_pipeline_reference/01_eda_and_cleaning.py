"""
=========================================================
STEP 3: EDA  +  STEP 4: Data Preprocessing & Cleaning
=========================================================
Chronic Kidney Disease (CKD) Prediction - End to End ML Project
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

sns.set_style("whitegrid")
PLOT_DIR = "plots"

# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------
df = pd.read_csv("data/kidney_disease.csv")
print("Raw shape:", df.shape)

# id column is useless for modelling
df.drop(columns=["id"], inplace=True)

# ---------------------------------------------------------
# STEP 4a: Fix dirty values
# Several "numeric" columns (pcv, wc, rc) were loaded as text
# because of stray characters. Several categorical columns
# (dm, cad, classification) contain tabs/whitespace typos
# e.g. '\tno', ' yes', 'ckd\t'
# ---------------------------------------------------------
df["pcv"] = pd.to_numeric(df["pcv"], errors="coerce")
df["wc"]  = pd.to_numeric(df["wc"],  errors="coerce")
df["rc"]  = pd.to_numeric(df["rc"],  errors="coerce")

text_cols = df.select_dtypes(include="object").columns.tolist() + \
            [c for c in df.columns if df[c].dtype.name == "str"]
text_cols = list(set(text_cols))

for c in text_cols:
    df[c] = df[c].astype(str).str.strip().str.replace("\t", "", regex=False)
    df[c] = df[c].replace({"nan": np.nan, "": np.nan})

# normalise classification labels: 'ckd\t' -> 'ckd'
df["classification"] = df["classification"].str.strip()
df["classification"] = df["classification"].map({"ckd": 1, "notckd": 0})

print("\nTarget distribution:\n", df["classification"].value_counts())

# ---------------------------------------------------------
# Column groups
# ---------------------------------------------------------
numeric_cols = ["age", "bp", "sg", "al", "su", "bgr", "bu", "sc",
                 "sod", "pot", "hemo", "pcv", "wc", "rc"]
categorical_cols = ["rbc", "pc", "pcc", "ba", "htn", "dm", "cad",
                     "appet", "pe", "ane"]

print("\nMissing values BEFORE imputation:\n", df.isnull().sum())

# ===========================================================
# STEP 3: EXPLORATORY DATA ANALYSIS
# ===========================================================

# 1) Target balance
plt.figure(figsize=(5, 4))
sns.countplot(x=df["classification"].map({1: "CKD", 0: "Not CKD"}))
plt.title("Target Class Distribution")
plt.xlabel("")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/01_target_distribution.png", dpi=120)
plt.close()

# 2) Missing value heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
plt.title("Missing Value Map")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/02_missing_values.png", dpi=120)
plt.close()

# 3) Numeric feature distributions
fig, axes = plt.subplots(4, 4, figsize=(18, 14))
axes = axes.flatten()
for i, col in enumerate(numeric_cols):
    sns.histplot(df[col].dropna(), kde=True, ax=axes[i], color="steelblue")
    axes[i].set_title(col)
for j in range(len(numeric_cols), len(axes)):
    fig.delaxes(axes[j])
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/03_numeric_distributions.png", dpi=120)
plt.close()

# 4) Correlation heatmap (numeric features + target)
plt.figure(figsize=(12, 9))
corr = df[numeric_cols + ["classification"]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/04_correlation_heatmap.png", dpi=120)
plt.close()

# 5) Boxplots of key numeric features vs target
key_feats = ["hemo", "pcv", "sc", "al", "bu", "rc"]
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.flatten()
for i, col in enumerate(key_feats):
    sns.boxplot(x=df["classification"].map({1: "CKD", 0: "Not CKD"}),
                y=df[col], ax=axes[i])
    axes[i].set_title(f"{col} by class")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/05_boxplots_by_target.png", dpi=120)
plt.close()

# 6) Categorical features vs target
fig, axes = plt.subplots(2, 5, figsize=(22, 8))
axes = axes.flatten()
for i, col in enumerate(categorical_cols):
    sns.countplot(data=df, x=col, hue=df["classification"].map({1: "CKD", 0: "Not CKD"}), ax=axes[i])
    axes[i].set_title(col)
    axes[i].legend(title="", fontsize=7)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/06_categorical_vs_target.png", dpi=120)
plt.close()

print("\nEDA plots saved to plots/ directory.")

# ===========================================================
# STEP 4b: IMPUTATION OF MISSING VALUES
#   - numeric  -> median
#   - categorical -> mode
# ===========================================================
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

for col in categorical_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nMissing values AFTER imputation:\n", df.isnull().sum().sum(), "remaining")

# ===========================================================
# STEP 4c: ENCODE CATEGORICAL VARIABLES
#   All categorical columns here are binary -> label encode 0/1
# ===========================================================
binary_maps = {
    "rbc": {"normal": 0, "abnormal": 1},
    "pc": {"normal": 0, "abnormal": 1},
    "pcc": {"notpresent": 0, "present": 1},
    "ba": {"notpresent": 0, "present": 1},
    "htn": {"no": 0, "yes": 1},
    "dm": {"no": 0, "yes": 1},
    "cad": {"no": 0, "yes": 1},
    "appet": {"good": 0, "poor": 1},
    "pe": {"no": 0, "yes": 1},
    "ane": {"no": 0, "yes": 1},
}
for col, mapping in binary_maps.items():
    df[col] = df[col].map(mapping)

# final sanity check - drop the very rare rows that still have NaN target
df = df.dropna(subset=["classification"])
df["classification"] = df["classification"].astype(int)

print("\nFinal cleaned shape:", df.shape)
print(df.head())

df.to_csv("data/kidney_disease_clean.csv", index=False)
print("\nSaved cleaned dataset -> data/kidney_disease_clean.csv")
