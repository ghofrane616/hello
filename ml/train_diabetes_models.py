# ml/train_diabetes_models.py

import os
import json
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

FEATURE_COLUMNS = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]

TARGET_COLUMN = "Outcome"

FEATURE_API_NAMES = [
    "pregnancies",
    "glucose",
    "blood_pressure",
    "skin_thickness",
    "insulin",
    "bmi",
    "diabetes_pedigree_function",
    "age",
]


def main():
    base_dir = Path(__file__).resolve().parent.parent
    data_path = base_dir / "data" / "diabetes.csv"

    if not data_path.exists():
        raise FileNotFoundError(
            f"Fichier {data_path} introuvable. Place 'diabetes.csv' dans le dossier data/."
        )

    df = pd.read_csv(data_path)

    missing_cols = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Colonnes manquantes dans diabetes.csv : {missing_cols}")

    X = df[FEATURE_COLUMNS].values
    y = df[TARGET_COLUMN].values

    print("=== INFO DATASET DIABETES ===")
    print(f"Nombre d'échantillons : {X.shape[0]}")
    print(f"Nombre de features    : {X.shape[1]}")
    for api_name, col in zip(FEATURE_API_NAMES, FEATURE_COLUMNS):
        print(f" - {api_name} <- {col}")
    print("==============================\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe_knn = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier()),
        ]
    )

    param_grid = {
        "knn__n_neighbors": [3, 5, 7, 9, 11],
        "knn__weights": ["uniform", "distance"],
        "knn__metric": ["euclidean", "manhattan"],
    }

    grid = GridSearchCV(
        estimator=pipe_knn,
        param_grid=param_grid,
        scoring="accuracy",
        cv=5,
        n_jobs=-1,
    )

    print("Entraînement du modèle k-NN (diabète)...")
    grid.fit(X_train, y_train)
    print("Meilleurs hyperparamètres :", grid.best_params_)

    best_model = grid.best_estimator_

    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy test (diabète, k-NN) : {acc:.4f}")

    models_dir = base_dir / "models"
    os.makedirs(models_dir, exist_ok=True)

    model_path = models_dir / "diabetes_knn_model.joblib"
    meta_path = models_dir / "diabetes_metadata.json"

    joblib.dump(best_model, model_path)
    print(f"Modèle sauvegardé dans : {model_path}")

    metadata = {
        "disease": "diabetes",
        "class_labels": ["non_diabetic", "diabetic"],
        "feature_api_names": FEATURE_API_NAMES,
        "original_feature_names": FEATURE_COLUMNS,
        "test_accuracy": acc,
        "best_params": grid.best_params_,
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

    print(f"Métadonnées sauvegardées dans : {meta_path}")


if __name__ == "__main__":
    main()
