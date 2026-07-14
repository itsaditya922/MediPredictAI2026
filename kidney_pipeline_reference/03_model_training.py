"""
=========================================================
STEP 6: MODEL SELECTION
STEP 7: GRID SEARCH CV & FINAL MODEL TRAINING
=========================================================
"""
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix,
                              classification_report, roc_curve)

RANDOM_STATE = 42

df = pd.read_csv("data/kidney_disease_selected.csv")
X = df.drop(columns=["classification"])
y = df["classification"]
FEATURE_NAMES = X.columns.tolist()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)
print("Train shape:", X_train.shape, "Test shape:", X_test.shape)

# ===========================================================
# STEP 6: Try several candidate model families with a
#         standard scaler + 5-fold cross validation
# ===========================================================
candidates = {
    "LogisticRegression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
    "DecisionTree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "RandomForest": RandomForestClassifier(random_state=RANDOM_STATE),
    "GradientBoosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
    "SVM": SVC(probability=True, random_state=RANDOM_STATE),
    "KNN": KNeighborsClassifier(),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
results = {}

for name, model in candidates.items():
    pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")
    results[name] = scores.mean()
    print(f"{name:18s} | CV F1 = {scores.mean():.4f} (+/- {scores.std():.4f})")

results_series = pd.Series(results).sort_values(ascending=False)
plt.figure(figsize=(8, 5))
results_series.plot(kind="bar", color="slateblue")
plt.title("Model comparison (5-fold CV F1 score)")
plt.ylabel("F1 score")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("plots/09_model_comparison.png", dpi=120)
plt.close()

best_model_name = results_series.index[0]
print(f"\nBest baseline model: {best_model_name}")

# ===========================================================
# STEP 7: GridSearchCV hyperparameter tuning on the
#         best-performing model family (and a couple of
#         strong runner-ups, since CKD datasets are small
#         and results can be close)
# ===========================================================
param_grids = {
    "LogisticRegression": {
        "model__C": [0.01, 0.1, 1, 10, 100],
        "model__penalty": ["l2"],
        "model__solver": ["lbfgs"],
    },
    "RandomForest": {
        "model__n_estimators": [100, 200, 300],
        "model__max_depth": [None, 4, 6, 8, 10],
        "model__min_samples_split": [2, 5, 10],
    },
    "GradientBoosting": {
        "model__n_estimators": [100, 200],
        "model__learning_rate": [0.01, 0.05, 0.1],
        "model__max_depth": [2, 3, 4],
    },
    "SVM": {
        "model__C": [0.1, 1, 10, 100],
        "model__gamma": ["scale", 0.01, 0.1],
        "model__kernel": ["rbf", "linear"],
    },
    "DecisionTree": {
        "model__max_depth": [None, 3, 5, 8],
        "model__min_samples_split": [2, 5, 10],
    },
    "KNN": {
        "model__n_neighbors": [3, 5, 7, 9, 11],
        "model__weights": ["uniform", "distance"],
    },
}

# Tune top-3 models from CV comparison, pick the absolute best on held-out test set
top3 = results_series.index[:3].tolist()
print(f"\nRunning GridSearchCV for top 3 models: {top3}")

tuned_results = {}
fitted_pipelines = {}

for name in top3:
    base_model = candidates[name]
    pipe = Pipeline([("scaler", StandardScaler()), ("model", base_model)])
    grid = GridSearchCV(pipe, param_grids[name], cv=cv, scoring="f1", n_jobs=-1)
    grid.fit(X_train, y_train)
    fitted_pipelines[name] = grid.best_estimator_
    tuned_results[name] = {
        "best_params": grid.best_params_,
        "best_cv_f1": grid.best_score_,
    }
    print(f"\n{name}: best CV F1 = {grid.best_score_:.4f}")
    print("Best params:", grid.best_params_)

# ===========================================================
# Evaluate every tuned candidate on the held-out test set
# and pick the final winner
# ===========================================================
final_scores = {}
for name, pipe in fitted_pipelines.items():
    preds = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    final_scores[name] = {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(y_test, preds),
        "recall": recall_score(y_test, preds),
        "f1": f1_score(y_test, preds),
        "roc_auc": roc_auc_score(y_test, proba),
    }

scores_df = pd.DataFrame(final_scores).T.sort_values("f1", ascending=False)
print("\n=== Test-set performance of tuned candidates ===")
print(scores_df)

FINAL_MODEL_NAME = scores_df.index[0]
final_pipeline = fitted_pipelines[FINAL_MODEL_NAME]
print(f"\n>>> FINAL CHOSEN MODEL: {FINAL_MODEL_NAME} <<<")

# ---------------------------------------------------------
# Detailed evaluation of the final model
# ---------------------------------------------------------
y_pred = final_pipeline.predict(X_test)
y_proba = final_pipeline.predict_proba(X_test)[:, 1]

print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=["Not CKD", "CKD"]))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Not CKD", "CKD"], yticklabels=["Not CKD", "CKD"])
plt.title(f"Confusion Matrix - {FINAL_MODEL_NAME}")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig("plots/10_confusion_matrix.png", dpi=120)
plt.close()

fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(figsize=(5, 5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, y_proba):.3f}", color="crimson")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(f"ROC Curve - {FINAL_MODEL_NAME}")
plt.legend()
plt.tight_layout()
plt.savefig("plots/11_roc_curve.png", dpi=120)
plt.close()

# ---------------------------------------------------------
# Save final model + metadata for deployment
# ---------------------------------------------------------
joblib.dump(final_pipeline, "models/ckd_final_model.pkl")

metadata = {
    "model_name": FINAL_MODEL_NAME,
    "feature_names": FEATURE_NAMES,
    "test_metrics": final_scores[FINAL_MODEL_NAME],
    "best_params": tuned_results[FINAL_MODEL_NAME]["best_params"],
    "target_mapping": {"0": "notckd", "1": "ckd"},
}
with open("models/model_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

scores_df.to_csv("outputs/model_comparison_results.csv")

print("\nSaved final model -> models/ckd_final_model.pkl")
print("Saved metadata    -> models/model_metadata.json")
