"""
preprocessing.py
Consolida datos del BCRP y la SBS, aplica ingeniería de features
y escala con StandardScaler para alimentar la red neuronal.

Flujo:
    1. Carga datos BCRP (macro) y SBS (ratios + clasificaciones)
    2. Enriquece cada entidad con los últimos valores macro disponibles
    3. Escala features numéricas con StandardScaler
    4. Persiste el scaler para inferencia posterior
"""

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.data_bcrp import obtener_macroeconomicos
from src.data_sbs_ratios import obtener_ratios_sbs
from src.data_sbs_target import obtener_clasificaciones_sbs

logger = logging.getLogger(__name__)

SCALER_PATH = Path("models/scaler.joblib")
DATASET_PATH = Path("data/processed/dataset_completo.parquet")

# Features que entrará a la red neuronal
FEATURES = [
    "morosidad",
    "liquidez_mn",
    "liquidez_me",
    "solvencia",
    "roe",
    "roa",
    "pbi_real",
    "inflacion_ipc",
    "tipo_cambio",
]

TARGET_CONTINUO = "score_continuo"
TARGET_CLASE = "clasificacion_ordinal"


def consolidar_dataset(forzar: bool = False) -> pd.DataFrame:
    """
    Construye el dataset completo uniendo datos micro y macro.

    Parámetros
    ----------
    forzar : bool
        Si True, reconstruye el dataset ignorando el caché.

    Retorna
    -------
    pd.DataFrame
        Dataset listo con features y targets.
    """
    if DATASET_PATH.exists() and not forzar:
        logger.info("Cargando dataset consolidado desde caché.")
        return pd.read_parquet(DATASET_PATH)

    logger.info("Consolidando datos BCRP + SBS...")

    # 1. Obtener datos macro (último valor disponible para enriquecer)
    df_macro = obtener_macroeconomicos()
    ultimo_macro: dict = {}
    if not df_macro.empty:
        ultimo_macro = df_macro.ffill().iloc[-1].to_dict()
    else:
        ultimo_macro = {"pbi_real": 0.0, "inflacion_ipc": 3.0, "tipo_cambio": 3.7}

    # 2. Obtener ratios SBS
    df_ratios = obtener_ratios_sbs()

    # 3. Obtener clasificaciones SBS (target)
    df_clases = obtener_clasificaciones_sbs()[["empresa", "clasificacion_raw", "clasificacion_ordinal"]]

    # 4. Unir ratios + clasificaciones por empresa
    # Si hay múltiples periodos por empresa, tomamos el más reciente
    df_ratios_latest = (
        df_ratios.sort_values("periodo", ascending=False)
        .drop_duplicates(subset=["empresa"], keep="first")
        .reset_index(drop=True)
    )

    df = pd.merge(df_ratios_latest, df_clases, on="empresa", how="inner")

    if df.empty:
        logger.warning("Merge vacío: usando merge 'outer' como fallback.")
        df = pd.merge(df_ratios_latest, df_clases, on="empresa", how="outer")
        df["clasificacion_ordinal"] = df["clasificacion_ordinal"].fillna(5).astype(int)
        df["clasificacion_raw"] = df["clasificacion_raw"].fillna("B")

    # 5. Añadir variables macro (broadcast: mismo valor para todas las entidades)
    for col, val in ultimo_macro.items():
        df[col] = val

    # 6. Score continuo: el ordinal como float (la red lo interpolará)
    df[TARGET_CONTINUO] = df[TARGET_CLASE].astype(float)

    # Ajuste de índice de clase: de 1-9 a 0-8 (para sparse_categorical_crossentropy)
    df["clase_idx"] = df[TARGET_CLASE] - 1

    # 7. Limpiar filas con NaN en features
    df_limpio = df.dropna(subset=FEATURES).reset_index(drop=True)
    if df_limpio.empty:
        logger.warning("Todas las filas tienen NaN en features. Imputando con mediana.")
        for feat in FEATURES:
            if feat in df.columns:
                df[feat] = df[feat].fillna(df[feat].median())
        df_limpio = df.copy()

    # 8. Persistir
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_limpio.to_parquet(DATASET_PATH, index=False)

    logger.info("Dataset consolidado: %d filas x %d columnas.", *df_limpio.shape)
    return df_limpio


def escalar_features(
    df: pd.DataFrame,
    entrenar: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Escala features y retorna arrays para entrenamiento.

    Parámetros
    ----------
    df : pd.DataFrame
        Dataset consolidado (salida de consolidar_dataset).
    entrenar : bool
        Si True, ajusta y guarda el scaler. Si False, carga el scaler existente.

    Retorna
    -------
    X_scaled : np.ndarray  (n, len(FEATURES))
    y_continuo : np.ndarray  (n,)
    y_clase : np.ndarray  (n,)  — índices 0-8
    """
    X = df[FEATURES].values.astype(np.float32)
    y_cont = df[TARGET_CONTINUO].values.astype(np.float32)
    y_clase = df["clase_idx"].values.astype(np.int32)

    if entrenar:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X).astype(np.float32)
        SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, SCALER_PATH)
        logger.info("Scaler ajustado y guardado en %s.", SCALER_PATH)
    else:
        if not SCALER_PATH.exists():
            raise FileNotFoundError(
                f"Scaler no encontrado en {SCALER_PATH}. "
                "Ejecuta preprocesamiento con entrenar=True primero."
            )
        scaler = joblib.load(SCALER_PATH)
        X_scaled = scaler.transform(X).astype(np.float32)

    return X_scaled, y_cont, y_clase


def escalar_fila(fila: dict) -> np.ndarray:
    """
    Escala una sola fila de features para inferencia en tiempo real.

    Parámetros
    ----------
    fila : dict
        Diccionario con claves iguales a FEATURES.

    Retorna
    -------
    np.ndarray shape (1, len(FEATURES))
    """
    if not SCALER_PATH.exists():
        raise FileNotFoundError(f"Scaler no encontrado: {SCALER_PATH}")
    scaler: StandardScaler = joblib.load(SCALER_PATH)
    valores = np.array([[fila[f] for f in FEATURES]], dtype=np.float32)
    return scaler.transform(valores)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    dataset = consolidar_dataset(forzar=True)
    X, y_cont, y_clase = escalar_features(dataset, entrenar=True)
    print(f"X shape: {X.shape}")
    print(f"y_continuo shape: {y_cont.shape}, rango: [{y_cont.min():.2f}, {y_cont.max():.2f}]")
    print(f"y_clase shape: {y_clase.shape}, clases únicas: {sorted(set(y_clase.tolist()))}")
