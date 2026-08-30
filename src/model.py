"""
model.py
Arquitectura multi-task learning para predicción de riesgo financiero.

Capas compartidas:
    Input(9) → Dense(128, relu) → Dropout(0.3)
             → Dense(64, relu)  → Dropout(0.2)
             → Dense(32, relu)

Salidas:
    score  : Dense(1, linear)      → score decimal continuo [1.0, 9.0]
    clase  : Dense(9, softmax)     → probabilidad de cada categoría [A+ ... C-]

Pérdidas:
    score  : MSE
    clase  : sparse_categorical_crossentropy
"""

import logging
import os
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # Suprimir logs de CUDA

logger = logging.getLogger(__name__)

MODEL_PATH = Path("models/modelo_riesgo.keras")
N_FEATURES = 9
N_CLASES = 9
CLASES_LABELS = ["A+", "A", "A-", "B+", "B", "B-", "C+", "C", "C-"]


def construir_modelo():
    """
    Construye y compila la red neuronal multi-task.

    Retorna
    -------
    tf.keras.Model
        Modelo compilado con dos salidas: 'score' y 'clase'.
    """
    import tensorflow as tf
    from tensorflow import keras

    entradas = keras.Input(shape=(N_FEATURES,), name="features")

    # Capas compartidas (trunk)
    x = keras.layers.Dense(128, activation="relu", name="dense_1")(entradas)
    x = keras.layers.Dropout(0.3, name="dropout_1")(x)
    x = keras.layers.Dense(64, activation="relu", name="dense_2")(x)
    x = keras.layers.Dropout(0.2, name="dropout_2")(x)
    x = keras.layers.Dense(32, activation="relu", name="dense_3")(x)

    # Cabeza de regresión continua
    salida_score = keras.layers.Dense(1, activation="linear", name="score")(x)

    # Cabeza de clasificación ordinal (9 clases)
    salida_clase = keras.layers.Dense(N_CLASES, activation="softmax", name="clase")(x)

    modelo = keras.Model(inputs=entradas, outputs=[salida_score, salida_clase])

    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss={
            "score": "mse",
            "clase": "sparse_categorical_crossentropy",
        },
        loss_weights={"score": 0.4, "clase": 0.6},
        metrics={
            "score": ["mae"],
            "clase": ["accuracy"],
        },
    )

    logger.info("Modelo construido: %d parámetros.", modelo.count_params())
    return modelo


def entrenar_modelo(
    X: np.ndarray,
    y_continuo: np.ndarray,
    y_clase: np.ndarray,
    epochs: int = 100,
    batch_size: int = 16,
    test_size: float = 0.2,
) -> tuple:
    """
    Entrena el modelo multi-task y guarda los pesos.

    Parámetros
    ----------
    X           : array escalado (n, N_FEATURES)
    y_continuo  : array float (n,)  — score decimal
    y_clase     : array int   (n,)  — índice de clase 0-8
    epochs      : épocas de entrenamiento
    batch_size  : tamaño del lote
    test_size   : proporción del conjunto de prueba

    Retorna
    -------
    modelo : tf.keras.Model
    history : keras History
    resultados_test : dict con métricas en test
    """
    import tensorflow as tf

    # División train/test
    idx = np.arange(len(X))
    if len(idx) < 5:
        # Dataset muy pequeño: duplicar para poder entrenar
        logger.warning("Dataset pequeño (%d muestras). Duplicando para entrenamiento.", len(X))
        X = np.tile(X, (20, 1))
        y_continuo = np.tile(y_continuo, 20)
        y_clase = np.tile(y_clase, 20)
        # Añadir ruido leve
        rng = np.random.default_rng(42)
        X = X + rng.normal(0, 0.05, X.shape).astype(np.float32)

    X_tr, X_te, yc_tr, yc_te, yk_tr, yk_te = train_test_split(
        X, y_continuo, y_clase, test_size=test_size, random_state=42
    )

    modelo = construir_modelo()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=15,
            restore_best_weights=True,
            verbose=0,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=8,
            min_lr=1e-6,
            verbose=0,
        ),
    ]

    history = modelo.fit(
        X_tr,
        {"score": yc_tr, "clase": yk_tr},
        validation_data=(X_te, {"score": yc_te, "clase": yk_te}),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=0,
    )

    # Evaluación final
    resultados = modelo.evaluate(
        X_te,
        {"score": yc_te, "clase": yk_te},
        verbose=0,
        return_dict=True,
    )
    logger.info("Resultados test — MAE score: %.4f | Accuracy clase: %.4f",
                resultados.get("score_mae", float("nan")),
                resultados.get("clase_accuracy", float("nan")))

    # Guardar modelo
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    modelo.save(MODEL_PATH)
    logger.info("Modelo guardado en %s.", MODEL_PATH)

    return modelo, history, resultados


def cargar_modelo():
    """
    Carga el modelo serializado desde disco.

    Retorna
    -------
    tf.keras.Model
    """
    import tensorflow as tf

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modelo no encontrado en {MODEL_PATH}. "
            "Ejecuta el entrenamiento desde la pestaña 'Datos'."
        )
    modelo = tf.keras.models.load_model(MODEL_PATH)
    logger.info("Modelo cargado desde %s.", MODEL_PATH)
    return modelo


def predecir(modelo, X_scaled: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Realiza predicción con el modelo multi-task.

    Parámetros
    ----------
    modelo    : modelo Keras cargado
    X_scaled  : array (n, N_FEATURES)

    Retorna
    -------
    scores    : np.ndarray (n,)   — valor continuo [1.0, 9.0]
    clases    : np.ndarray (n,)   — índice de clase 0-8
    probs     : np.ndarray (n, 9) — probabilidades softmax
    """
    resultados = modelo.predict(X_scaled, verbose=0)
    scores_raw = resultados[0].flatten()
    probs = resultados[1]

    # Clamp score al rango [1, 9]
    scores = np.clip(scores_raw, 1.0, 9.0)
    clases = np.argmax(probs, axis=1)

    return scores, clases, probs


def obtener_etiqueta(idx_clase: int) -> str:
    """Retorna la etiqueta textual dado el índice de clase (0-8)."""
    if 0 <= idx_clase < len(CLASES_LABELS):
        return CLASES_LABELS[idx_clase]
    return "N/D"


def matriz_confusion_historica(
    modelo, X_scaled: np.ndarray, y_clase: np.ndarray
) -> np.ndarray:
    """
    Calcula la matriz de confusión sobre el conjunto completo.

    Retorna
    -------
    np.ndarray (9, 9)
    """
    from sklearn.metrics import confusion_matrix
    _, clases_pred, _ = predecir(modelo, X_scaled)
    return confusion_matrix(y_clase, clases_pred, labels=list(range(N_CLASES)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    from src.preprocessing import consolidar_dataset, escalar_features

    dataset = consolidar_dataset(forzar=False)
    X, y_cont, y_clase = escalar_features(dataset, entrenar=True)

    logger.info("Iniciando entrenamiento...")
    modelo, historia, metricas = entrenar_modelo(X, y_cont, y_clase, epochs=80)

    # Prueba de predicción
    scores, clases, probs = predecir(modelo, X[:3])
    for i, (s, c) in enumerate(zip(scores, clases)):
        print(f"  Muestra {i+1}: score={s:.2f} | clase={obtener_etiqueta(c)} | real={obtener_etiqueta(y_clase[i])}")
