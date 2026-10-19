"""
baseline.py
Evaluación comparativa de una red estática de 1 solo mes (foto final t=5)
frente a las 4 redes de ventana temporal completa (5 meses) sobre exactamente
la misma partición de entidades (0% fuga de datos) y sin sobreescribir el scaler (F5/F6).
"""

import logging
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

from src.config import N_CLASES, N_FEATURES
from src.preprocessing import consolidar_y_construir_ventanas, dividir_por_entidad_y_escalar

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def construir_mlp_foto_unica(n_features: int = N_FEATURES, n_clases: int = N_CLASES):
    """Arquitectura Feedforward que observa únicamente el último mes (sin historia temporal)."""
    entradas = keras.Input(shape=(n_features,), name="foto_mes_actual")

    x = keras.layers.Dense(64, activation="relu")(entradas)
    x = keras.layers.Dropout(0.15)(x)
    x = keras.layers.Dense(32, activation="relu")(x)
    x = keras.layers.Dropout(0.10)(x)
    x = keras.layers.Dense(16, activation="relu")(x)

    salida_score = keras.layers.Dense(1, activation="linear", name="score")(x)
    salida_clase = keras.layers.Dense(n_clases, activation="softmax", name="clase")(x)

    modelo = keras.Model(inputs=entradas, outputs=[salida_score, salida_clase])
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss={"score": "mse", "clase": "sparse_categorical_crossentropy"},
        loss_weights={"score": 0.35, "clase": 0.65},
        metrics={"score": ["mae"], "clase": ["accuracy"]},
    )
    return modelo


if __name__ == "__main__":
    tf.keras.utils.set_random_seed(42)
    X, y_cont, y_cls, entidades, _ = consolidar_y_construir_ventanas(forzar=False)

    # Misma partición exacta por entidad que src/model.py y sin sobreescribir scaler.joblib (guardar_scaler=False)
    X_tr, X_te, yc_tr, yc_te, yk_tr, yk_te, ent_tr, ent_te, _ = dividir_por_entidad_y_escalar(
        X, y_cont, y_cls, entidades, test_size=0.20, random_state=42, guardar_scaler=False
    )

    # Extraer únicamente el último mes (t=5) de cada ventana ya escalada con el scaler de train
    X_tr_estatico = X_tr[:, -1, :]
    X_te_estatico = X_te[:, -1, :]

    logger.info("Entrenando Baseline de 1 solo mes (sin memoria de los 4 meses previos)...")
    modelo_base = construir_mlp_foto_unica()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_clase_accuracy", mode="max", patience=15, restore_best_weights=True
        )
    ]

    modelo_base.fit(
        X_tr_estatico,
        {"score": yc_tr, "clase": yk_tr},
        validation_data=(X_te_estatico, {"score": yc_te, "clase": yk_te}),
        epochs=80,
        batch_size=32,
        callbacks=callbacks,
        verbose=0,
    )

    preds = modelo_base.predict(X_te_estatico, verbose=0)
    sc_pred = preds[0].flatten()
    cl_pred = preds[1].argmax(axis=1)

    acc = accuracy_score(yk_te, cl_pred)
    mae = mean_absolute_error(yc_te, sc_pred)
    f1 = f1_score(yk_te, cl_pred, average="weighted", zero_division=0)

    print("\n" + "=" * 60)
    print(" RESULTADOS BASELINE ESTÁTICO (SOLO 1 MES - MISMO SPLIT) ")
    print("=" * 60)
    print(f"Entidades Test (0% fuga)       : {len(ent_te)} entidades ({len(X_te)} ventanas)")
    print(f"Error Absoluto (MAE) del Score : {mae:.4f}")
    print(f"Precisión (Accuracy) de Clase  : {acc:.2%}")
    print(f"F1-Score Ponderado             : {f1:.4f}")
    print("=" * 60)