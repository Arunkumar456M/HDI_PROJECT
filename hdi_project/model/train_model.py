"""
Epic 4: Data Preprocessing and Label Encoding
Epic 5: Dividing the Model into Train and Test Data
Epic 6: Fitting the Model
Epic 7: Saving the Model
------------------------------------------------------
Trains a classifier to predict HDI_Category (Very High / High / Medium / Low)
from the four HDI indicators, then persists the model + label encoder + scaler
to disk so the Flask app (Epic 8) can load them.
"""

import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

DATA_PATH = "../data/hdi_dataset.csv"
FEATURES = [
    "Life_Expectancy",
    "Mean_Years_Schooling",
    "Expected_Years_Schooling",
    "GNI_per_Capita",
]
TARGET = "HDI_Category"


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print(df.head())
    print("\nMissing values per column:\n", df.isnull().sum())
    return df


def preprocess(df):
    """Epic 4: Label-encode the target and scale numeric features."""
    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    print("\nLabel mapping:", dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_))))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y_encoded, label_encoder, scaler


def split_data(X, y):
    """Epic 5: 80/20 train-test split, stratified on the target."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain size: {X_train.shape[0]}  Test size: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train):
    """Epic 6: Fit a RandomForestClassifier."""
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, label_encoder):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {acc:.4f}")
    print("\nClassification report:\n")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("HDI Category Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    print("Saved confusion_matrix.png")

    # Feature importance
    importances = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    plt.figure(figsize=(6, 4))
    importances.plot(kind="barh", color="teal")
    plt.title("Feature Importance")
    plt.tight_layout()
    plt.savefig("feature_importance.png")
    print("Saved feature_importance.png")


def save_artifacts(model, label_encoder, scaler):
    """Epic 7: Persist model, encoder, and scaler for the Flask app."""
    with open("hdi_model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("label_encoder.pkl", "wb") as f:
        pickle.dump(label_encoder, f)
    with open("scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    print("\nSaved hdi_model.pkl, label_encoder.pkl, scaler.pkl")


if __name__ == "__main__":
    df = load_data()
    X, y, label_encoder, scaler = preprocess(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test, label_encoder)
    save_artifacts(model, label_encoder, scaler)
