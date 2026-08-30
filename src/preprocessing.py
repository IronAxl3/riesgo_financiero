"""
preprocessing.py
Construye ventanas temporales de 6 periodos para alimentar la LSTM.

Diseño de ventanas:
    Meses 1-5 (t-5 a t-1) → X[entidad] shape (5, N_FEATURES)
    Mes 6 (septiembre)     → y[entidad] = clasificacion_ordinal [0-8]

Cada paso de tiempo combina:
    - 6 features micro de la entidad (ratios SBS)
    - 3 features macro del BCRP (PBI, inflación, TC)
    → N_FEATURES = 9 por paso de tiempo

El scaler se ajusta sobre la vista 2D (n_muestras*5, N_FEATURES)
para ser equivalente a StandardScaler estándar.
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

# ─── Constantes ───────────────────────────────────────────────────────────────
FEATURES_MICRO = ["morosidad", "liquidez_mn", "liquidez_me", "solvencia", "roe", "roa"]
FEATURES_MACRO = ["pbi_real", "inflacion_ipc", "tipo_cambio"]
FEATURES       = FEATURES_MICRO + FEATURES_MACRO   # longitud 9
N_FEATURES     = len(FEATURES)                      # 9
N_TIMESTEPS    = 5                                  # pasos de tiempo de entrada
TARGET_CLASE   = "clasificacion_ordinal"
TARGET_CONT    = "score_continuo"

SCALER_PATH    = Path("models/scaler.joblib")
DATASET_PATH   = Path("data/processed/dataset_lstm.parquet")
HISTORIA_PATH  = Path("data/processed/historia_entidades.parquet")


# ─── Construcción del dataset ─────────────────────────────────────────────────

def consolidar_y_construir_ventanas(forzar: bool = False) -> tuple[
    np.ndarray,      # X      (n, 5, 9)
    np.ndarray,      # y_cont (n,)
    np.ndarray,      # y_cls  (n,)  índices 0-8
    list[str],       # entidades
    pd.DataFrame,    # df_historia — 6 meses por entidad
]:
    """
    Construye las ventanas temporales para LSTM.

    Retorna
    -------
    X         : (n_entidades, N_TIMESTEPS, N_FEATURES)
    y_cont    : (n_entidades,) — score decimal [1.0, 9.0]
    y_cls     : (n_entidades,) — índice de clase [0, 8]
    entidades : lista de nombres de entidades (mismo orden que X)
    df_hist   : DataFrame con toda la historia (6 meses × entidades)
    """
    if DATASET_PATH.exists() and HISTORIA_PATH.exists() and not forzar:
        logger.info("Cargando ventanas LSTM desde caché.")
        df_hist = pd.read_parquet(HISTORIA_PATH)
        X, y_cont, y_cls, entidades = _cargar_arrays_cacheados()
        return X, y_cont, y_cls, entidades, df_hist

    logger.info("Construyendo ventanas temporales (6 meses) para LSTM...")

    # 1. Datos fuente
    df_macro  = obtener_macroeconomicos(n_meses=6)   # shape (6, 3)
    df_ratios = obtener_ratios_sbs(forzar=forzar)    # (entidades×6, features+meta)
    df_clases = obtener_clasificaciones_sbs(forzar=forzar)  # (entidades, clase)

    # 2. Asignar índice numérico a los periodos macro (0-5 del más antiguo al más reciente)
    periodos_macro = list(df_macro.index)            # 6 periodos ordenados

    # 3. Para cada entidad, construir la secuencia de 6 meses
    entidades_validas = []
    X_list      = []
    y_cont_list = []
    y_cls_list  = []
    hist_rows   = []

    empresas = df_ratios["empresa"].unique()
    for empresa in empresas:
        df_ent = (
            df_ratios[df_ratios["empresa"] == empresa]
            .sort_values("periodo")
            .reset_index(drop=True)
        )
        # Necesitamos al menos 5 periodos de historia
        if len(df_ent) < 5:
            df_ent = _completar_periodos(df_ent, min_periodos=6)

        # Alinear con los 6 periodos macro más recientes
        secuencia = _alinear_con_macro(df_ent, df_macro, periodos_macro)
        if secuencia is None or len(secuencia) < 6:
            continue

        # Meses 1-5 → X; mes 6 → no se usa como feature (target viene de clases SBS)
        fila_clase = df_clases[df_clases["empresa"] == empresa]
        if fila_clase.empty:
            continue

        ordinal = int(fila_clase.iloc[0][TARGET_CLASE])
        clase_idx = ordinal - 1  # convierte 1-9 → 0-8

        # Guardar historial completo (6 meses) para el simulador
        for mes_idx, (_, row_hist) in enumerate(secuencia.iterrows()):
            hist_rows.append({
                "empresa": empresa,
                "tipo_entidad": df_ent["tipo_entidad"].iloc[0] if "tipo_entidad" in df_ent.columns else "N/D",
                "mes_idx": mes_idx + 1,          # 1-6
                **{f: float(row_hist.get(f, np.nan)) for f in FEATURES},
            })

        # X = primeros 5 meses
        X_ent = secuencia.iloc[:5][FEATURES].values.astype(np.float32)
        X_list.append(X_ent)
        y_cont_list.append(float(ordinal))
        y_cls_list.append(clase_idx)
        entidades_validas.append(empresa)

    if not X_list:
        raise RuntimeError(
            "No se pudo construir ninguna ventana temporal. "
            "Verifica que los datos de ratios y clasificaciones estén disponibles."
        )

    X      = np.stack(X_list).astype(np.float32)          # (n, 5, 9)
    y_cont = np.array(y_cont_list, dtype=np.float32)
    y_cls  = np.array(y_cls_list, dtype=np.int32)
    df_hist = pd.DataFrame(hist_rows)

    # Persistir
    HISTORIA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_hist.to_parquet(HISTORIA_PATH, index=False)
    _guardar_arrays(X, y_cont, y_cls, entidades_validas)

    logger.info(
        "Ventanas construidas: X=%s | %d entidades.", X.shape, len(entidades_validas)
    )
    return X, y_cont, y_cls, entidades_validas, df_hist


def _alinear_con_macro(
    df_ent: pd.DataFrame,
    df_macro: pd.DataFrame,
    periodos_macro: list[str],
) -> pd.DataFrame | None:
    """
    Combina los ratios micro de la entidad con los datos macro del BCRP
    produciendo un DataFrame de exactamente 6 filas con FEATURES completas.
    """
    # Asignar valores macro por posición (el CSV de ratios puede tener etiquetas distintas)
    registros = []
    df_ent_sorted = df_ent.sort_values("periodo").reset_index(drop=True)

    # Rellenar hasta 6 filas si hay menos
    while len(df_ent_sorted) < 6:
        fila_extra = df_ent_sorted.iloc[-1:].copy()
        df_ent_sorted = pd.concat([df_ent_sorted, fila_extra], ignore_index=True)

    df_ent_sorted = df_ent_sorted.iloc[-6:].reset_index(drop=True)

    for i in range(6):
        row_micro = df_ent_sorted.iloc[i]
        # Macro: si podemos hacer match por periodo, ideal; si no, por posición
        if i < len(df_macro):
            row_macro = df_macro.iloc[i]
        else:
            row_macro = df_macro.iloc[-1]

        fila = {}
        for f in FEATURES_MICRO:
            fila[f] = float(row_micro.get(f, np.nan))
        for f in FEATURES_MACRO:
            fila[f] = float(row_macro.get(f, np.nan))
        registros.append(fila)

    df_seq = pd.DataFrame(registros)
    df_seq = df_seq.ffill().bfill()

    if df_seq[FEATURES].isnull().any().any():
        return None
    return df_seq


def _completar_periodos(df: pd.DataFrame, min_periodos: int = 6) -> pd.DataFrame:
    """Repite filas hacia atrás para completar hasta min_periodos."""
    while len(df) < min_periodos:
        df = pd.concat([df.iloc[:1], df], ignore_index=True)
    return df


def _guardar_arrays(X, y_cont, y_cls, entidades):
    arr_path = Path("data/processed")
    arr_path.mkdir(parents=True, exist_ok=True)
    np.save(arr_path / "X.npy", X)
    np.save(arr_path / "y_cont.npy", y_cont)
    np.save(arr_path / "y_cls.npy", y_cls)
    pd.Series(entidades).to_csv(arr_path / "entidades.csv", index=False, header=False)


def _cargar_arrays_cacheados():
    arr_path = Path("data/processed")
    X      = np.load(arr_path / "X.npy")
    y_cont = np.load(arr_path / "y_cont.npy")
    y_cls  = np.load(arr_path / "y_cls.npy")
    entidades = pd.read_csv(arr_path / "entidades.csv", header=None)[0].tolist()
    return X, y_cont, y_cls, entidades


# ─── Escalado ─────────────────────────────────────────────────────────────────

def escalar_secuencias(
    X: np.ndarray,
    entrenar: bool = True,
) -> np.ndarray:
    """
    Escala las secuencias 3D (n, timesteps, features) con StandardScaler.
    El scaler opera en vista 2D: (n*timesteps, features).

    Parámetros
    ----------
    X        : array (n, 5, 9)
    entrenar : Si True, ajusta y guarda el scaler.

    Retorna
    -------
    np.ndarray (n, 5, 9) escalado
    """
    n, t, f = X.shape
    X2d = X.reshape(n * t, f)

    if entrenar:
        scaler = StandardScaler()
        X2d_sc = scaler.fit_transform(X2d)
        SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, SCALER_PATH)
        logger.info("Scaler ajustado sobre (%d muestras × %d pasos = %d filas).", n, t, n * t)
    else:
        if not SCALER_PATH.exists():
            raise FileNotFoundError(
                f"Scaler no encontrado en {SCALER_PATH}. Entrena el modelo primero."
            )
        scaler = joblib.load(SCALER_PATH)
        X2d_sc = scaler.transform(X2d)

    return X2d_sc.reshape(n, t, f).astype(np.float32)


def escalar_secuencia_una(X_seq: np.ndarray) -> np.ndarray:
    """
    Escala una secuencia única (1, 5, 9) para inferencia.

    Parámetros
    ----------
    X_seq : array (1, 5, 9) o (5, 9)

    Retorna
    -------
    np.ndarray (1, 5, 9)
    """
    if X_seq.ndim == 2:
        X_seq = X_seq[np.newaxis, ...]  # (1, 5, 9)
    n, t, f = X_seq.shape
    X2d = X_seq.reshape(n * t, f)
    scaler: StandardScaler = joblib.load(SCALER_PATH)
    X2d_sc = scaler.transform(X2d)
    return X2d_sc.reshape(n, t, f).astype(np.float32)


def construir_secuencia_simulada(
    historia_4_meses: np.ndarray,
    mes5_features: dict,
) -> np.ndarray:
    """
    Construye la secuencia (1, 5, 9) combinando los 4 meses reales
    con el mes 5 simulado por el usuario.

    Parámetros
    ----------
    historia_4_meses : array (4, 9) — meses 1-4 reales ya en escala original
    mes5_features    : dict con claves = FEATURES — valores del mes 5 simulado

    Retorna
    -------
    np.ndarray (1, 5, 9) escalado
    """
    mes5 = np.array([[mes5_features[f] for f in FEATURES]], dtype=np.float32)  # (1, 9)
    secuencia = np.concatenate([historia_4_meses, mes5], axis=0)                # (5, 9)
    return escalar_secuencia_una(secuencia[np.newaxis, ...])                    # (1, 5, 9)


def obtener_historia_entidad(empresa: str) -> pd.DataFrame:
    """
    Retorna el DataFrame con los 6 meses de historia de una entidad.

    Retorna
    -------
    pd.DataFrame con columnas: mes_idx, [FEATURES]
    ordenado por mes_idx.
    """
    if not HISTORIA_PATH.exists():
        raise FileNotFoundError("Historia no encontrada. Ejecuta 'consolidar_y_construir_ventanas' primero.")
    df = pd.read_parquet(HISTORIA_PATH)
    df_ent = df[df["empresa"] == empresa].sort_values("mes_idx").reset_index(drop=True)
    return df_ent


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    X, y_cont, y_cls, entidades, df_hist = consolidar_y_construir_ventanas(forzar=True)
    X_sc = escalar_secuencias(X, entrenar=True)
    print(f"X shape: {X_sc.shape}")
    print(f"y_cls clases únicas: {sorted(set(y_cls.tolist()))}")
    print(f"Entidades: {len(entidades)}")
    print(df_hist.groupby("empresa")["mes_idx"].count().describe())
