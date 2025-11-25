# ml/train_diabetes_dl.py

from pathlib import Path
import os

import pandas as pd
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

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


def build_simple_model(input_dim: int) -> tf.keras.Model:
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Normalization(),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    return model


def build_advanced_model(input_dim: int) -> tf.keras.Model:
    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Normalization(),
        layers.Dense(64, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(16, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    return model


def main():
    base_dir = Path(__file__).resolve().parent.parent
    data_path = base_dir / "data" / "diabetes.csv"

    if not data_path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {data_path}")

    df = pd.read_csv(data_path)

    missing_cols = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Colonnes manquantes dans diabetes.csv : {missing_cols}")

    X_all = df[FEATURE_COLUMNS].values.astype("float32")
    y_all = df[TARGET_COLUMN].values.astype("float32")

    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.2, random_state=42, stratify=y_all
    )

    input_dim = X_train.shape[1]

    models_dir = base_dir / "models"
    os.makedirs(models_dir, exist_ok=True)

    es = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    # Simple model
    print("=== Entraînement DL SIMPLE (diabète) ===")
    simple_model = build_simple_model(input_dim)
    norm_layer = simple_model.layers[0]
    norm_layer.adapt(X_train)
    simple_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    simple_model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=100,
        batch_size=32,
        callbacks=[es],
        verbose=1,
    )
    loss, acc = simple_model.evaluate(X_test, y_test, verbose=0)
    print(f"[Diabète DL simple] Accuracy test : {acc:.4f}")
    simple_path = models_dir / "diabetes_dl_simple.h5"
    simple_model.save(simple_path)
    print(f"Modèle DL simple (diabète) sauvegardé dans : {simple_path}")

    # Advanced model
    print("\n=== Entraînement DL AVANCÉ (diabète) ===")
    adv_model = build_advanced_model(input_dim)
    norm_layer_adv = adv_model.layers[0]
    norm_layer_adv.adapt(X_train)
    adv_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    adv_model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=100,
        batch_size=32,
        callbacks=[es],
        verbose=1,
    )
    loss_adv, acc_adv = adv_model.evaluate(X_test, y_test, verbose=0)
    print(f"[Diabète DL avancé] Accuracy test : {acc_adv:.4f}")
    adv_path = models_dir / "diabetes_dl_advanced.h5"
    adv_model.save(adv_path)
    print(f"Modèle DL avancé (diabète) sauvegardé dans : {adv_path}")


if __name__ == "__main__":
    main()
