"""
model.py
Red neuronal LSTM multi-task para predicción de riesgo financiero.

Arquitectura:
    Input(5, 9)
        → LSTM(64, return_sequences=True) → Dropout(0.3)
        → LSTM(32)                         → Dropout(0.2)
        → Dense(16, relu)
        ┌──────────────┐
        ↓              ↓
    Dense(1, linear)  Dense(9, softmax)
    [score continuo]  [clase ordinal]

Pérdidas:
    score : MSE          (peso 0.4)
    clase : Sparse CE    (peso 0.6)
"""

import logging
import os
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

logger = logging.getLogger(__name__)

MODEL_PATH    = Path("models/modelo_riesgo_lstm.keras")
N_TIMESTEPS   = 5
N_FEATURES    = 9
N_CLASES      = 9
CLASES_LABELS = ["A+", "A", "A-", "B+", "B", "B-", "C+", "C", "C-"]


def construir_modelo() -> "tf.keras.Model":  # type: ignore[name-defined]
    """
    Construye y compila la LSTM multi-task.

    Retorna
    -------
    tf.keras.Model compilado con dos salidas: 'score' y 'clase'.
    """
    import tensorflow as tf
    from tensorflow import keras

    entradas = keras.Input(shape=(N_TIMESTEPS, N_FEATURES), name="secuencia")

    # Tronco recurrente compartido
    x = keras.layers.LSTM(64, return_sequences=True, name="lstm_1")(entradas)
    x = keras.layers.Dropout(0.3, name="drop_1")(x)
    x = keras.layers.LSTM(32, name="lstm_2")(x)
    x = keras.layers.Dropout(0.2, name="drop_2")(x)
    x = keras.layers.Dense(16, activation="relu", name="dense_trunk")(x)

    # Cabeza de regresión continua
    salida_score = keras.layers.Dense(1, activation="linear", name="score")(x)

    # Cabeza de clasificación ordinal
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

    logger.info(
        "Modelo LSTM construido: %d parámetros totales.", modelo.count_params()
    )
    return modelo


def _augmentar(
    X: np.ndarray,
    y_cont: np.ndarray,
    y_cls: np.ndarray,
    factor: int = 15,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Duplica el dataset con ruido gaussiano leve cuando el dataset es pequeño.
    Útil para evitar overfitting con pocos registros reales.
    """
    rng = np.random.default_rng(42)
    Xs, ycs, yks = [X], [y_cont], [y_cls]
    std_global = X.std(axis=(0, 1), keepdims=True)  # (1, 1, 9)
    for _ in range(factor - 1):
        ruido = rng.normal(0, 0.02 * std_global, X.shape).astype(np.float32)
        Xs.append(X + ruido)
        ycs.append(y_cont)
        yks.append(y_cls)
    return np.concatenate(Xs), np.concatenate(ycs), np.concatenate(yks)


def entrenar_modelo(
    X: np.ndarray,
    y_continuo: np.ndarray,
    y_clase: np.ndarray,
    epochs: int = 120,
    batch_size: int = 32,
    test_size: float = 0.2,
) -> tuple:
    """
    Entrena la LSTM multi-task y serializa el modelo.

    Parámetros
    ----------
    X         : (n, 5, 9) — secuencias escaladas
    y_continuo: (n,)      — score decimal [1.0, 9.0]
    y_clase   : (n,)      — índice 0-8
    epochs    : épocas máximas (Early Stopping puede reducirlas)
    batch_size: tamaño de lote
    test_size : proporción de evaluación

    Retorna
    -------
    modelo, history, metricas_test
    """
    import tensorflow as tf

    # Augmentación si el dataset es pequeño
    if len(X) < 60:
        logger.info("Dataset pequeño (%d muestras). Aplicando augmentación.", len(X))
        X, y_continuo, y_clase = _augmentar(X, y_continuo, y_clase, factor=20)
        logger.info("Post-augmentación: %d muestras.", len(X))

    X_tr, X_te, yc_tr, yc_te, yk_tr, yk_te = train_test_split(
        X, y_continuo, y_clase,
        test_size=test_size,
        random_state=42,
        stratify=y_clase if len(np.unique(y_clase)) > 1 else None,
    )

    modelo = construir_modelo()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=20,
            restore_best_weights=True, verbose=0,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=10, min_lr=1e-6, verbose=0,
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

    metricas = modelo.evaluate(
        X_te,
        {"score": yc_te, "clase": yk_te},
        verbose=0,
        return_dict=True,
    )
    logger.info(
        "Evaluación final — MAE score: %.4f | Accuracy clase: %.4f",
        metricas.get("score_mae", float("nan")),
        metricas.get("clase_accuracy", float("nan")),
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    modelo.save(MODEL_PATH)
    logger.info("Modelo LSTM guardado en %s.", MODEL_PATH)

    return modelo, history, metricas


def cargar_modelo():
    """Carga el modelo LSTM serializado desde disco."""
    import tensorflow as tf

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modelo no encontrado en {MODEL_PATH}. "
            "Entrena primero desde la pestaña Datos."
        )
    modelo = tf.keras.models.load_model(MODEL_PATH)
    logger.info("Modelo LSTM cargado desde %s.", MODEL_PATH)
    return modelo


def predecir(modelo, X_scaled: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Predicción multi-task con la LSTM.

    Parámetros
    ----------
    modelo   : modelo Keras cargado
    X_scaled : (n, 5, 9) escalado

    Retorna
    -------
    scores  : (n,)    — valor continuo [1.0, 9.0]
    clases  : (n,)    — índice de clase [0, 8]
    probs   : (n, 9)  — probabilidades softmax
    """
    resultados = modelo.predict(X_scaled, verbose=0)
    scores_raw = resultados[0].flatten()
    probs = resultados[1]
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
    """Calcula la matriz de confusión (9×9) sobre el dataset histórico."""
    from sklearn.metrics import confusion_matrix
    _, clases_pred, _ = predecir(modelo, X_scaled)
    return confusion_matrix(y_clase, clases_pred, labels=list(range(N_CLASES)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    from src.preprocessing import consolidar_y_construir_ventanas, escalar_secuencias

    X, y_cont, y_cls, entidades, _ = consolidar_y_construir_ventanas(forzar=False)
    X_sc = escalar_secuencias(X, entrenar=True)

    logger.info("Iniciando entrenamiento LSTM...")
    modelo, hist, metricas = entrenar_modelo(X_sc, y_cont, y_cls, epochs=80)

    scores, clases, probs = predecir(modelo, X_sc[:3])
    for i, (s, c) in enumerate(zip(scores, clases)):
        print(
            f"  [{entidades[i]}] score={s:.2f} | pred={obtener_etiqueta(c)} "
            f"| real={obtener_etiqueta(y_cls[i])}"
        )
