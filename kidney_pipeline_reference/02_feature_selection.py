"""
=========================================================
STEP 5: FEATURE SELECTION & ENGINEERING
=========================================================
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif

df = pd.read_csv("data/kidney_disease_clean.csv")
X = df.drop(columns=["classification"])
y = df["classification"]

# ---------------------------------------------------------
# 5a) Correlation with target  -> drop near-zero-signal features
# ---------------------------------------------------------
corr_with_target = X.corrwith(y).abs().sort_values(ascending=False)
print("Correlation with target:\n", corr_with_target)

plt.figure(figsize=(8, 8))
corr_with_target.plot(kind="barh", color="teal")
plt.title("Feature correlation with CKD classification (abs value)")
plt.xlabel("|correlation|")
plt.tight_layout()
plt.savefig("plots/07_feature_correlation_with_target.png", dpi=120)
plt.close()

# ---------------------------------------------------------
# 5b) Random Forest feature importance
# ---------------------------------------------------------
rf = RandomForestClassifier(n_estimators=300, random_state=42)
rf.fit(X, y)
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nRandom Forest feature importance:\n", importances)

plt.figure(figsize=(8, 8))
importances.plot(kind="barh", color="darkorange")
plt.title("Random Forest Feature Importance")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("plots/08_rf_feature_importance.png", dpi=120)
plt.close()

# ---------------------------------------------------------
# 5c) Univariate statistical test (ANOVA F-value)
# ---------------------------------------------------------
selector = SelectKBest(score_func=f_classif, k="all")
selector.fit(X, y)
fscores = pd.Series(selector.scores_, index=X.columns).sort_values(ascending=False)
print("\nANOVA F-scores:\n", fscores)

# ---------------------------------------------------------
# 5d) Final feature selection decision
# Keep all features whose RF-importance OR |correlation| clears
# a small threshold. CKD datasets are small (400 rows, 24 cols)
# so we mainly engineer/aggregate rather than discard aggressively.
# ---------------------------------------------------------
top_features = importances[importances > 0.01].index.tolist()
print(f"\nSelected {len(top_features)} features (RF importance > 0.01):")
print(top_features)

# ---------------------------------------------------------
# 5e) Simple engineered feature: clinical risk score
# (sum of flags that clinically indicate kidney trouble)
# ---------------------------------------------------------
df["clinical_risk_flags"] = (
    (df["al"] > 0).astype(int) +
    (df["su"] > 0).astype(int) +
    (df["htn"] == 1).astype(int) +
    (df["dm"] == 1).astype(int) +
    (df["pe"] == 1).astype(int) +
    (df["ane"] == 1).astype(int)
)

if "clinical_risk_flags" not in top_features:
    top_features.append("clinical_risk_flags")

final_cols = top_features + ["classification"]
df_selected = df[final_cols]
df_selected.to_csv("data/kidney_disease_selected.csv", index=False)

print("\nFinal feature-selected dataset saved -> data/kidney_disease_selected.csv")
print("Shape:", df_selected.shape)
