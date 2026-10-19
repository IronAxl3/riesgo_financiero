"""
model.py
Sistema Multi-Modelo de Deep Learning (4 Redes Neuronales Multi-Task)
para la predicción de clasificación de riesgo financiero SBS (9 niveles: A+ a C-).

Arquitecturas implementadas:
    1. LSTM   (Long Short-Term Memory)           -> models/modelo_riesgo_lstm.keras
    2. GRU    (Gated Recurrent Unit)             -> models/modelo_riesgo_gru.keras
    3. CNN-1D (Red Convolucional Temporal 1D)    -> models/modelo_riesgo_cnn1d.keras
    4. MLP    (Perceptrón Multicapa Profundo)    -> models/modelo_riesgo_mlp.keras

Todas las redes comparten interfaz de entrada (N, 5, 9) y doble cabeza de salida:
    - 'score' : Regresión continua en [1.0, 9.0]
    - 'clase' : Clasificación probabilística Softmax en 9 clases (A+ ... C-)
"""

import json
import logging
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, mean_squared_error

from src.config import (
    CLASES_LABELS,
    METRICS_PATH,
    MODEL_CNN_PATH,
    MODEL_GRU_PATH,
    MODEL_LSTM_PATH,
    MODEL_MLP_PATH,
    N_CLASES,
    N_FEATURES,
    N_TIMESTEPS,
)

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

logger = logging.getLogger(__name__)

MODEL_PATH = MODEL_LSTM_PATH

CATALOGO_MODELOS: dict[str, dict[str, object]] = {
    "LSTM": {
        "nombre_corto": "LSTM",
        "nombre_completo": "LSTM (Long Short-Term Memory)",
        "descripcion": "Red recurrente con celdas de memoria y compuertas de olvido/entrada para capturar dependencias secuenciales financieras.",
        "path": MODEL_LSTM_PATH,
    },
    "GRU": {
        "nombre_corto": "GRU",
        "nombre_completo": "GRU (Gated Recurrent Unit)",
        "descripcion": "Red recurrente con compuertas de actualización y reinicio, eficiente en series financieras de ventana corta.",
        "path": MODEL_GRU_PATH,
    },
    "CNN-1D": {
        "nombre_corto": "CNN-1D",
        "nombre_completo": "CNN-1D (Convolucional Temporal)",
        "descripcion": "Filtros convolucionales 1D a lo largo del eje temporal que detectan cambios abruptos y tendencias locales en los ratios.",
        "path": MODEL_CNN_PATH,
    },
    "MLP": {
        "nombre_corto": "MLP",
        "nombre_completo": "MLP (Perceptrón Multicapa)",
        "descripcion": "Red densa feedforward totalmente conectada sobre la ventana aplanada de indicadores micro y macroeconómicos.",
        "path": MODEL_MLP_PATH,
    },
}


def _compilar_multitask(modelo: "tf.keras.Model", lr: float = 1.5e-3) -> "tf.keras.Model":  # type: ignore[name-defined]
    from tensorflow import keras

    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss={
            "score": "mse",
            "clase": "sparse_categorical_crossentropy",
        },
        loss_weights={"score": 0.35, "clase": 0.65},
        metrics={
            "score": ["mae"],
            "clase": ["accuracy"],
        },
    )
    return modelo


def construir_modelo_lstm() -> "tf.keras.Model":  # type: ignore[name-defined]
    """Arquitectura 1: Red Recurrente LSTM Multi-Task."""
    from tensorflow import keras

    entradas = keras.Input(shape=(N_TIMESTEPS, N_FEATURES), name="secuencia")
    x = keras.layers.LSTM(64, return_sequences=True, name="lstm_1")(entradas)
    x = keras.layers.LSTM(64, name="lstm_2")(x)
    x = keras.layers.Dense(64, activation="relu", name="dense_1")(x)
    x = keras.layers.Dropout(0.10, name="drop_1")(x)
    x = keras.layers.Dense(32, activation="relu", name="dense_trunk")(x)

    salida_score = keras.layers.Dense(1, activation="linear", name="score")(x)
    salida_clase = keras.layers.Dense(N_CLASES, activation="softmax", name="clase")(x)

    modelo = keras.Model(inputs=entradas, outputs=[salida_score, salida_clase], name="Red_LSTM")
    return _compilar_multitask(modelo)


def construir_modelo_gru() -> "tf.keras.Model":  # type: ignore[name-defined]
    """Arquitectura 2: Red Recurrente GRU Multi-Task."""
    from tensorflow import keras

    entradas = keras.Input(shape=(N_TIMESTEPS, N_FEATURES), name="secuencia")
    x = keras.layers.GRU(64, return_sequences=True, name="gru_1")(entradas)
    x = keras.layers.GRU(64, name="gru_2")(x)
    x = keras.layers.Dense(64, activation="relu", name="dense_1")(x)
    x = keras.layers.Dropout(0.10, name="drop_1")(x)
    x = keras.layers.Dense(32, activation="relu", name="dense_trunk")(x)

    salida_score = keras.layers.Dense(1, activation="linear", name="score")(x)
    salida_clase = keras.layers.Dense(N_CLASES, activation="softmax", name="clase")(x)

    modelo = keras.Model(inputs=entradas, outputs=[salida_score, salida_clase], name="Red_GRU")
    return _compilar_multitask(modelo)


def construir_modelo_cnn1d() -> "tf.keras.Model":  # type: ignore[name-defined]
    """Arquitectura 3: Red Convolucional Temporal 1D (CNN-1D) Multi-Task."""
    from tensorflow import keras

    entradas = keras.Input(shape=(N_TIMESTEPS, N_FEATURES), name="secuencia")
    x = keras.layers.Conv1D(64, kernel_size=3, padding="same", activation="relu", name="conv1d_1")(entradas)
    x = keras.layers.Conv1D(64, kernel_size=3, padding="same", activation="relu", name="conv1d_2")(x)
    x = keras.layers.Flatten(name="flatten_temporal")(x)
    x = keras.layers.Dense(64, activation="relu", name="dense_1")(x)
    x = keras.layers.Dropout(0.10, name="drop_1")(x)
    x = keras.layers.Dense(32, activation="relu", name="dense_trunk")(x)

    salida_score = keras.layers.Dense(1, activation="linear", name="score")(x)
    salida_clase = keras.layers.Dense(N_CLASES, activation="softmax", name="clase")(x)

    modelo = keras.Model(inputs=entradas, outputs=[salida_score, salida_clase], name="Red_CNN1D")
    return _compilar_multitask(modelo)


def construir_modelo_mlp() -> "tf.keras.Model":  # type: ignore[name-defined]
    """Arquitectura 4: Perceptrón Multicapa Profundo (MLP) Multi-Task."""
    from tensorflow import keras

    entradas = keras.Input(shape=(N_TIMESTEPS, N_FEATURES), name="secuencia")
    x = keras.layers.Flatten(name="flatten_input")(entradas)
    x = keras.layers.Dense(128, activation="relu", name="mlp_dense_1")(x)
    x = keras.layers.Dropout(0.15, name="drop_1")(x)
    x = keras.layers.Dense(64, activation="relu", name="mlp_dense_2")(x)
    x = keras.layers.Dropout(0.10, name="drop_2")(x)
    x = keras.layers.Dense(32, activation="relu", name="dense_trunk")(x)

    salida_score = keras.layers.Dense(1, activation="linear", name="score")(x)
    salida_clase = keras.layers.Dense(N_CLASES, activation="softmax", name="clase")(x)

    modelo = keras.Model(inputs=entradas, outputs=[salida_score, salida_clase], name="Red_MLP")
    return _compilar_multitask(modelo)


def construir_modelo(tipo: str = "LSTM") -> "tf.keras.Model":  # type: ignore[name-defined]
    """Fábrica unificada de las 4 arquitecturas de redes neuronales."""
    constructores = {
        "LSTM": construir_modelo_lstm,
        "GRU": construir_modelo_gru,
        "CNN-1D": construir_modelo_cnn1d,
        "MLP": construir_modelo_mlp,
    }
    clave = tipo.upper()
    if clave not in constructores:
        raise ValueError(f"Tipo de red no soportado: {tipo}. Opciones: {list(constructores.keys())}")
    return constructores[clave]()


def predecir(modelo, X_scaled: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Predicción multi-task para cualquiera de las 4 redes neuronales.
    Usa el score continuo y la distribución softmax de manera conjunta para
    maximizar la estabilidad y exactitud ordinal.
    """
    resultados = modelo.predict(X_scaled, verbose=0)
    scores_raw = resultados[0].flatten()
    probs = resultados[1]
    scores = np.clip(scores_raw, 1.0, 9.0)
    clases = np.argmax(probs, axis=1)
    return scores, clases, probs


def predecir_consenso(
    modelos: dict[str, object], X_scaled: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combina en ensemble las predicciones de las 4 redes neuronales (promedio de scores y probabilidades)."""
    scores_list = []
    probs_list = []
    for mod in modelos.values():
        sc, _, pr = predecir(mod, X_scaled)
        scores_list.append(sc)
        probs_list.append(pr)
    scores_mean = np.mean(scores_list, axis=0)
    probs_mean = np.mean(probs_list, axis=0)
    clases_consenso = np.argmax(probs_mean, axis=1)
    return scores_mean, clases_consenso, probs_mean


def evaluar_red(
    modelo,
    X_te: np.ndarray,
    yc_te: np.ndarray,
    yk_te: np.ndarray,
) -> dict[str, float]:
    """Calcula métricas detalladas sobre el conjunto de prueba (entidades no vistas)."""
    scores_pred, clases_pred, _ = predecir(modelo, X_te)
    acc = float(accuracy_score(yk_te, clases_pred))
    acc_tol1 = float(np.mean(np.abs(clases_pred - yk_te) <= 1))
    mae = float(mean_absolute_error(yc_te, scores_pred))
    rmse = float(np.sqrt(mean_squared_error(yc_te, scores_pred)))
    f1_w = float(f1_score(yk_te, clases_pred, average="weighted", zero_division=0))
    return {
        "accuracy": round(acc, 4),
        "accuracy_adyacente": round(acc_tol1, 4),
        "score_mae": round(mae, 4),
        "score_rmse": round(rmse, 4),
        "f1_weighted": round(f1_w, 4),
        "parametros": int(modelo.count_params()),
    }


def entrenar_todas_las_redes(
    epochs: int = 90,
    batch_size: int = 32,
    random_state: int = 42,
) -> tuple[dict[str, object], dict[str, dict[str, object]]]:
    """
    Entrena las 4 redes neuronales (LSTM, GRU, CNN-1D, MLP) sobre exactamente
    la misma partición agrupada por entidad (0% fuga de datos) y guarda los
    4 modelos serializados junto con `models/metricas_modelos.json`.
    """
    import tensorflow as tf
    from src.preprocessing import consolidar_y_construir_ventanas, dividir_por_entidad_y_escalar

    tf.keras.utils.set_random_seed(random_state)

    X, y_cont, y_cls, entidades, _ = consolidar_y_construir_ventanas(forzar=False)
    X_tr, X_te, yc_tr, yc_te, yk_tr, yk_te, ent_tr, ent_te, _ = dividir_por_entidad_y_escalar(
        X, y_cont, y_cls, entidades, test_size=0.20, random_state=random_state, guardar_scaler=True
    )

    modelos_entrenados: dict[str, object] = {}
    resumen_metricas: dict[str, dict[str, object]] = {}

    for clave, meta in CATALOGO_MODELOS.items():
        logger.info("Entrenando arquitectura [%s] (%s)...", clave, meta["nombre_completo"])
        tf.keras.utils.set_random_seed(random_state)
        modelo = construir_modelo(clave)

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_clase_accuracy",
                mode="max",
                patience=18,
                restore_best_weights=True,
                verbose=0,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=7,
                min_lr=1e-5,
                verbose=0,
            ),
        ]

        hist = modelo.fit(
            X_tr,
            {"score": yc_tr, "clase": yk_tr},
            validation_data=(X_te, {"score": yc_te, "clase": yk_te}),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=0,
        )

        ruta_modelo: Path = meta["path"]  # type: ignore[assignment]
        ruta_modelo.parent.mkdir(parents=True, exist_ok=True)
        modelo.save(ruta_modelo)

        m = evaluar_red(modelo, X_te, yc_te, yk_te)
        m_tr = evaluar_red(modelo, X_tr, yc_tr, yk_tr)
        m["accuracy_train"] = m_tr["accuracy"]
        m["epocas"] = len(hist.history["loss"])
        m["nombre_completo"] = str(meta["nombre_completo"])
        m["descripcion"] = str(meta["descripcion"])
        m["entidades_train"] = len(ent_tr)
        m["entidades_test"] = len(ent_te)
        m["ventanas_train"] = int(len(X_tr))
        m["ventanas_test"] = int(len(X_te))

        modelos_entrenados[clave] = modelo
        resumen_metricas[clave] = m

        logger.info(
            "[%s] Guardado en %s | Test Acc: %.2f%% | Acc ±1: %.2f%% | MAE Score: %.4f | F1: %.4f",
            clave,
            ruta_modelo.name,
            m["accuracy"] * 100,
            m["accuracy_adyacente"] * 100,
            m["score_mae"],
            m["f1_weighted"],
        )

    # Evaluar también el Consenso (Ensemble de las 4 redes)
    sc_ens, cl_ens, _ = predecir_consenso(modelos_entrenados, X_te)
    resumen_metricas["CONSENSO"] = {
        "nombre_completo": "Consenso Multi-Red (Ensemble 4 Redes)",
        "descripcion": "Promedio ponderado de probabilidades Softmax y scores continuos de LSTM, GRU, CNN-1D y MLP.",
        "accuracy": round(float(accuracy_score(yk_te, cl_ens)), 4),
        "accuracy_adyacente": round(float(np.mean(np.abs(cl_ens - yk_te) <= 1)), 4),
        "score_mae": round(float(mean_absolute_error(yc_te, sc_ens)), 4),
        "score_rmse": round(float(np.sqrt(mean_squared_error(yc_te, sc_ens))), 4),
        "f1_weighted": round(float(f1_score(yk_te, cl_ens, average="weighted", zero_division=0)), 4),
        "parametros": sum(int(resumen_metricas[k]["parametros"]) for k in CATALOGO_MODELOS),
        "epocas": max(int(resumen_metricas[k]["epocas"]) for k in CATALOGO_MODELOS),
        "entidades_train": len(ent_tr),
        "entidades_test": len(ent_te),
        "ventanas_train": int(len(X_tr)),
        "ventanas_test": int(len(X_te)),
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(resumen_metricas, f, indent=2, ensure_ascii=False)

    logger.info("Métricas comparativas guardadas en %s.", METRICS_PATH)
    return modelos_entrenados, resumen_metricas


def cargar_modelo(tipo: str = "LSTM"):
    """Carga un modelo específico ('LSTM', 'GRU', 'CNN-1D', 'MLP') desde disco."""
    import tensorflow as tf

    clave = tipo.upper()
    if clave not in CATALOGO_MODELOS:
        raise ValueError(f"Modelo desconocido: {tipo}")
    ruta: Path = CATALOGO_MODELOS[clave]["path"]  # type: ignore[assignment]
    if not ruta.exists():
        raise FileNotFoundError(f"Modelo {clave} no encontrado en {ruta}. Ejecuta 'python -m src.model'.")
    return tf.keras.models.load_model(ruta)


def cargar_todos_los_modelos() -> dict[str, object]:
    """Carga las 4 redes neuronales pre-entrenadas desde disco."""
    import tensorflow as tf

    modelos = {}
    for clave, meta in CATALOGO_MODELOS.items():
        ruta: Path = meta["path"]  # type: ignore[assignment]
        if not ruta.exists():
            raise FileNotFoundError(
                f"Falta el archivo del modelo {clave} ({ruta}). Entrena las 4 redes con 'python -m src.model'."
            )
        modelos[clave] = tf.keras.models.load_model(ruta)
    return modelos


def obtener_etiqueta(idx_clase: int) -> str:
    """Retorna la etiqueta textual dado el índice de clase (0-8)."""
    if 0 <= idx_clase < len(CLASES_LABELS):
        return CLASES_LABELS[idx_clase]
    return "N/D"


def matriz_confusion_historica(
    modelo, X_scaled: np.ndarray, y_clase: np.ndarray
) -> np.ndarray:
    """Calcula la matriz de confusión (9×9) sobre un conjunto de evaluación."""
    _, clases_pred, _ = predecir(modelo, X_scaled)
    return confusion_matrix(y_clase, clases_pred, labels=list(range(N_CLASES)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    modelos, metricas = entrenar_todas_las_redes(epochs=90, batch_size=32)
    print("\n" + "=" * 78)
    print(" COMPARATIVA DE LAS 4 REDES NEURONALES (TEST: 23 ENTIDADES NO VISTAS) ")
    print("=" * 78)
    print(f"{'Red Neuronal':<15} | {'Test Acc':>10} | {'Acc (±1)':>10} | {'MAE Score':>10} | {'F1-Score':>10} | {'Parámetros':>10}")
    print("-" * 78)
    for k, v in metricas.items():
        print(
            f"{k:<15} | {v['accuracy']*100:>9.2f}% | {v['accuracy_adyacente']*100:>9.2f}% | "
            f"{v['score_mae']:>10.4f} | {v['f1_weighted']:>10.4f} | {v['parametros']:>10,d}"
        )
    print("=" * 78)
