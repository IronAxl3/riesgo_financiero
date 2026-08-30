"""
preprocessing.py
Construye ventanas temporales de 6 periodos para alimentar la LSTM.

Diseno de ventanas:
    Meses 1-5 (t-5 a t-1) -> X[entidad] shape (5, N_FEATURES)
    Mes 6 (septiembre)     -> y[entidad] = clasificacion_ordinal [0-8]

Cada paso de tiempo combina:
    - 6 features micro de la entidad (ratios SBS)
    - 3 features macro del BCRP (PBI, inflacion, TC)
    -> N_FEATURES = 9 por paso de tiempo

El scaler se ajusta sobre la vista 2D (n_muestras*5, N_FEATURES)
para ser equivalente a StandardScaler estandar.
"""

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# =============================================================================
# CONSTANTES -- definidas antes de cualquier import del proyecto para que
# siempre esten disponibles aunque alguna dependencia falle al importar.
# =============================================================================
FEATURES_MICRO = ["morosidad", "liquidez_mn", "liquidez_me", "solvencia", "roe", "roa"]
FEATURES_MACRO = ["pbi_real", "inflacion_ipc", "tipo_cambio"]
FEATURES       = FEATURES_MICRO + FEATURES_MACRO   # 9 features en total
N_FEATURES     = len(FEATURES)                      # 9
N_TIMESTEPS    = 5                                  # pasos de tiempo de entrada
TARGET_CLASE   = "clasificacion_ordinal"
TARGET_CONT    = "score_continuo"

SCALER_PATH  = Path("models/scaler.joblib")
DATASET_PATH = Path("data/processed/dataset_lstm.parquet")
HISTORIA_PATH = Path("data/processed/historia_entidades.parquet")


# =============================================================================
# CONSTRUCCION DEL DATASET
# Los imports del proyecto se realizan dentro de las funciones (carga diferida)
# para evitar que un fallo de importacion externo impida cargar las constantes.
# =============================================================================

def consolidar_y_construir_ventanas(forzar: bool = False) -> tuple[
    np.ndarray,   # X      (n, 5, 9)
    np.ndarray,   # y_cont (n,)
    np.ndarray,   # y_cls  (n,)  indices 0-8
    list,         # entidades
    pd.DataFrame, # df_historia -- 6 meses por entidad
]:
    """
    Construye las ventanas temporales para LSTM.

    Retorna
    -------
    X         : (n_entidades, N_TIMESTEPS, N_FEATURES)
    y_cont    : (n_entidades,) -- score decimal [1.0, 9.0]
    y_cls     : (n_entidades,) -- indice de clase [0, 8]
    entidades : lista de nombres de entidades (mismo orden que X)
    df_hist   : DataFrame con toda la historia (6 meses x entidades)
    """
    # Imports diferidos del proyecto
    from src.data_bcrp import obtener_macroeconomicos          # noqa: PLC0415
    from src.data_sbs_ratios import obtener_ratios_sbs         # noqa: PLC0415
    from src.data_sbs_target import obtener_clasificaciones_sbs # noqa: PLC0415

    if DATASET_PATH.exists() and HISTORIA_PATH.exists() and not forzar:
        logger.info("Cargando ventanas LSTM desde cache.")
        df_hist = pd.read_parquet(HISTORIA_PATH)
        X, y_cont, y_cls, entidades = _cargar_arrays_cacheados()
        return X, y_cont, y_cls, entidades, df_hist

    logger.info("Construyendo ventanas temporales (6 meses) para LSTM...")

    # 1. Datos fuente
    df_macro  = obtener_macroeconomicos(n_meses=6)
    df_ratios = obtener_ratios_sbs(forzar=forzar)
    df_clases = obtener_clasificaciones_sbs(forzar=forzar)

    # 2. Para cada entidad, construir la secuencia de 6 meses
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
        if len(df_ent) < 5:
            df_ent = _completar_periodos(df_ent, min_periodos=6)

        secuencia = _alinear_con_macro(df_ent, df_macro)
        if secuencia is None or len(secuencia) < 6:
            continue

        fila_clase = df_clases[df_clases["empresa"] == empresa]
        if fila_clase.empty:
            continue

        ordinal   = int(fila_clase.iloc[0][TARGET_CLASE])
        clase_idx = ordinal - 1   # 1-9 -> 0-8

        # Historial completo (6 meses) para el simulador
        for mes_idx, (_, row_hist) in enumerate(secuencia.iterrows()):
            hist_rows.append({
                "empresa":     empresa,
                "tipo_entidad": df_ent["tipo_entidad"].iloc[0] if "tipo_entidad" in df_ent.columns else "N/D",
                "mes_idx":     mes_idx + 1,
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
            "Verifica que los datos de ratios y clasificaciones esten disponibles."
        )

    X       = np.stack(X_list).astype(np.float32)
    y_cont  = np.array(y_cont_list, dtype=np.float32)
    y_cls   = np.array(y_cls_list, dtype=np.int32)
    df_hist = pd.DataFrame(hist_rows)

    HISTORIA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_hist.to_parquet(HISTORIA_PATH, index=False)
    _guardar_arrays(X, y_cont, y_cls, entidades_validas)

    logger.info(
        "Ventanas construidas: X=%s | %d entidades.", X.shape, len(entidades_validas)
    )
    return X, y_cont, y_cls, entidades_validas, df_hist


def _alinear_con_macro(df_ent: pd.DataFrame, df_macro: pd.DataFrame) -> pd.DataFrame | None:
    """
    Combina ratios micro de la entidad con macro del BCRP.
    Produce exactamente 6 filas con FEATURES completas.
    """
    df_ent_sorted = df_ent.sort_values("periodo").reset_index(drop=True)

    while len(df_ent_sorted) < 6:
        fila_extra = df_ent_sorted.iloc[-1:].copy()
        df_ent_sorted = pd.concat([df_ent_sorted, fila_extra], ignore_index=True)

    df_ent_sorted = df_ent_sorted.iloc[-6:].reset_index(drop=True)

    registros = []
    for i in range(6):
        row_micro = df_ent_sorted.iloc[i]
        row_macro = df_macro.iloc[i] if i < len(df_macro) else df_macro.iloc[-1]
        fila = {}
        for f in FEATURES_MICRO:
            fila[f] = float(row_micro.get(f, np.nan))
        for f in FEATURES_MACRO:
            fila[f] = float(row_macro.get(f, np.nan))
        registros.append(fila)

    df_seq = pd.DataFrame(registros).ffill().bfill()

    if df_seq[FEATURES].isnull().any().any():
        return None
    return df_seq


def _completar_periodos(df: pd.DataFrame, min_periodos: int = 6) -> pd.DataFrame:
    """Repite filas hacia atras hasta alcanzar min_periodos."""
    while len(df) < min_periodos:
        df = pd.concat([df.iloc[:1], df], ignore_index=True)
    return df


def _guardar_arrays(X, y_cont, y_cls, entidades):
    arr = Path("data/processed")
    arr.mkdir(parents=True, exist_ok=True)
    np.save(arr / "X.npy", X)
    np.save(arr / "y_cont.npy", y_cont)
    np.save(arr / "y_cls.npy", y_cls)
    pd.Series(entidades).to_csv(arr / "entidades.csv", index=False, header=False)


def _cargar_arrays_cacheados():
    arr = Path("data/processed")
    X       = np.load(arr / "X.npy")
    y_cont  = np.load(arr / "y_cont.npy")
    y_cls   = np.load(arr / "y_cls.npy")
    entidades = pd.read_csv(arr / "entidades.csv", header=None)[0].tolist()
    return X, y_cont, y_cls, entidades


# =============================================================================
# ESCALADO
# =============================================================================

def escalar_secuencias(X: np.ndarray, entrenar: bool = True) -> np.ndarray:
    """
    Escala secuencias 3D (n, timesteps, features) con StandardScaler.
    Opera en vista 2D: (n*timesteps, features).
    """
    n, t, f = X.shape
    X2d = X.reshape(n * t, f)

    if entrenar:
        scaler = StandardScaler()
        X2d_sc = scaler.fit_transform(X2d)
        SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, SCALER_PATH)
        logger.info("Scaler ajustado sobre %d filas 2D.", n * t)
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
    Escala una secuencia unica para inferencia.

    Parametros
    ----------
    X_seq : (1, 5, 9) o (5, 9)

    Retorna
    -------
    np.ndarray (1, 5, 9)
    """
    if X_seq.ndim == 2:
        X_seq = X_seq[np.newaxis, ...]
    n, t, f = X_seq.shape
    scaler: StandardScaler = joblib.load(SCALER_PATH)
    X2d_sc = scaler.transform(X_seq.reshape(n * t, f))
    return X2d_sc.reshape(n, t, f).astype(np.float32)


def construir_secuencia_simulada(
    historia_4_meses: np.ndarray,
    mes5_features: dict,
) -> np.ndarray:
    """
    Combina los 4 meses reales con el mes 5 simulado y retorna la secuencia escalada.

    Parametros
    ----------
    historia_4_meses : (4, 9) -- meses 1-4 en escala original
    mes5_features    : dict con claves = FEATURES

    Retorna
    -------
    np.ndarray (1, 5, 9) escalado
    """
    mes5 = np.array([[mes5_features[f] for f in FEATURES]], dtype=np.float32)
    secuencia = np.concatenate([historia_4_meses, mes5], axis=0)   # (5, 9)
    return escalar_secuencia_una(secuencia)


def obtener_historia_entidad(empresa: str) -> pd.DataFrame:
    """
    Retorna el DataFrame con los 6 meses de historia de una entidad.
    """
    if not HISTORIA_PATH.exists():
        raise FileNotFoundError(
            "Historia no encontrada. Ejecuta 'consolidar_y_construir_ventanas' primero."
        )
    df = pd.read_parquet(HISTORIA_PATH)
    return (
        df[df["empresa"] == empresa]
        .sort_values("mes_idx")
        .reset_index(drop=True)
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    X, y_cont, y_cls, entidades, df_hist = consolidar_y_construir_ventanas(forzar=True)
    X_sc = escalar_secuencias(X, entrenar=True)
    print(f"X shape: {X_sc.shape}")
    print(f"Clases unicas: {sorted(set(y_cls.tolist()))}")
    print(f"Entidades: {len(entidades)}")
