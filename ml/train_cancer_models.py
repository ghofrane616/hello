# ml/train_cancer_models.py

import os
import json
import joblib

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# On choisit 5 caractéristiques pour simplifier le formulaire web
FEATURE_INDICES = [0, 1, 2, 3, 4]  # mean_radius, mean_texture, mean_perimeter, mean_area, mean_smoothness

FEATURE_API_NAMES = [
    "mean_radius",
    "mean_texture",
    "mean_perimeter",
    "mean_area",
    "mean_smoothness",
]


def main():
    data = load_breast_cancer()
    X_all = data.data
    y = data.target

    X = X_all[:, FEATURE_INDICES]
    original_feature_names = data.feature_names[FEATURE_INDICES]

    print("=== INFO DATASET CANCER ===")
    print(f"Nombre d'échantillons : {X.shape[0]}")
    print(f"Nombre de features utilisées : {X.shape[1]}")
    for api_name, orig in zip(FEATURE_API_NAMES, original_feature_names):
        print(f" - {api_name} <- {orig}")
    print("===========================\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe_knn = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier())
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

    print("Entraînement du modèle k-NN (cancer)...")
    grid.fit(X_train, y_train)
    print("Meilleurs hyperparamètres :", grid.best_params_)

    best_model = grid.best_estimator_

    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy test (cancer, k-NN) : {acc:.4f}")

    models_dir = os.path.join(os.path.dirname(__file__), "..", "models")
    os.makedirs(models_dir, exist_ok=True)

    model_path = os.path.join(models_dir, "cancer_knn_model.joblib")
    meta_path = os.path.join(models_dir, "cancer_metadata.json")

    joblib.dump(best_model, model_path)
    print(f"Modèle sauvegardé dans : {model_path}")

    metadata = {
        "disease": "breast_cancer",
        "class_labels": list(data.target_names),
        "feature_api_names": FEATURE_API_NAMES,
        "original_feature_names": [str(f) for f in original_feature_names],
        "test_accuracy": acc,
        "best_params": grid.best_params_,
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4, ensure_ascii=False)

    print(f"Métadonnées sauvegardées dans : {meta_path}")


if __name__ == "__main__":
    main()
