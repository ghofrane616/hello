# ml/train_cancer_dl.py

from pathlib import Path
import os

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras import layers, models, callbacks

FEATURE_INDICES = [0, 1, 2, 3, 4]  # mean_radius, mean_texture, mean_perimeter, mean_area, mean_smoothness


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
    data = load_breast_cancer()
    X_all = data.data[:, FEATURE_INDICES]
    y_all = data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all, test_size=0.2, random_state=42, stratify=y_all
    )

    input_dim = X_train.shape[1]

    base_dir = Path(__file__).resolve().parent.parent
    models_dir = base_dir / "models"
    os.makedirs(models_dir, exist_ok=True)

    es = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True
    )

    # Simple model
    print("=== Entraînement DL SIMPLE (cancer) ===")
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
    print(f"[Cancer DL simple] Accuracy test : {acc:.4f}")
    simple_path = models_dir / "cancer_dl_simple.h5"
    simple_model.save(simple_path)
    print(f"Modèle DL simple (cancer) sauvegardé dans : {simple_path}")

    # Advanced model
    print("\n=== Entraînement DL AVANCÉ (cancer) ===")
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
    print(f"[Cancer DL avancé] Accuracy test : {acc_adv:.4f}")
    adv_path = models_dir / "cancer_dl_advanced.h5"
    adv_model.save(adv_path)
    print(f"Modèle DL avancé (cancer) sauvegardé dans : {adv_path}")


if __name__ == "__main__":
    main()
