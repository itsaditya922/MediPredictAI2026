"""
train_model.py
----------------
Simple training script for the liver disease model.
Reads data, prepares inputs, trains a random forest model, and saves the results.
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report

DATA_PATH = "liver_data.csv"
MODEL_PATH = "liver_model.pkl"
SCALER_PATH = "scaler.pkl"
META_PATH = "meta.pkl"

FEATURES = [
    "age",
    "gender",
    "tot_bilirubin",
    "direct_bilirubin",
    "tot_proteins",
    "albumin",
    "ag_ratio",
    "sgpt",
    "sgot",
    "alkphos",
]

GENDER_MAP = {"Female": 0, "Male": 1}


def main():
    df = pd.read_csv(DATA_PATH)

    # Convert target labels to 0 or 1
    df["is_patient"] = df["is_patient"].map({1: 1, 2: 0})

    # Convert gender to numeric values
    df["gender"] = df["gender"].map(GENDER_MAP)

    # Fill missing values using the median of each column
    imputer = SimpleImputer(strategy="median")
    df[FEATURES] = imputer.fit_transform(df[FEATURES])

    X = df[FEATURES]
    y = df["is_patient"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    print(f"Accuracy: {accuracy:.4f}")
    print(classification_report(y_test, predictions, target_names=["Not a Patient", "Patient"]))

    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(
        {
            "features": FEATURES,
            "gender_classes": ["Female", "Male"],
            "accuracy": accuracy,
        },
        META_PATH,
    )

    print("Saved model, scaler, and metadata to disk.")


if __name__ == "__main__":
    main()
