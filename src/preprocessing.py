"""
preprocessing.py
Construye ventanas temporales deslizantes (Sliding Windows de 5 meses) sobre el
histórico real (SBS + BCRP), genera las etiquetas evolutivas CAMEL/SBS,
divide Train/Test por entidad (0% fuga de datos) y ajusta el StandardScaler
exclusivamente sobre el conjunto de entrenamiento.
"""

import logging
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import (
    CLASES_LABELS,
    DATA_PROCESSED_DIR,
    DATASET_PATH,
    FEATURES,
    FEATURES_MACRO,
    FEATURES_MICRO,
    HISTORIA_PATH,
    N_CLASES,
    N_FEATURES,
    N_TIMESTEPS,
    SCALER_PATH,
    TARGET_CLASE,
    TARGET_CONT,
)

logger = logging.getLogger(__name__)


def consolidar_y_construir_ventanas(
    forzar: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    """
    Cruza los ratios reales de la SBS con las series reales del BCRP por 'periodo' (YYYY-MM)
    y construye todas las ventanas deslizantes de 5 meses consecutivos.
    """
    from src.data_bcrp import obtener_macroeconomicos
    from src.data_sbs_ratios import obtener_ratios_sbs
    from src.data_sbs_target import (
        evaluar_secuencia_camel_sbs,
        obtener_clasificaciones_sbs,
    )

    x_path = DATA_PROCESSED_DIR / "X.npy"
    if (
        DATASET_PATH.exists()
        and HISTORIA_PATH.exists()
        and x_path.exists()
        and not forzar
    ):
        logger.info("Cargando ventanas temporales desde caché (%s).", DATASET_PATH)
        df_hist = pd.read_parquet(HISTORIA_PATH)
        X, y_cont, y_cls, entidades = _cargar_arrays_cacheados()
        return X, y_cont, y_cls, entidades, df_hist

    logger.info("Construyendo ventanas deslizantes con datos reales SBS + BCRP...")

    df_ratios = obtener_ratios_sbs(forzar=forzar)
    df_macro = obtener_macroeconomicos(forzar=forzar).reset_index()
    df_clases = obtener_clasificaciones_sbs(forzar=forzar)
    mapa_clases_final = df_clases.set_index("empresa").to_dict(orient="index")

    # Cruce exacto por periodo cronológico ISO 'YYYY-MM'
    df_full = pd.merge(df_ratios, df_macro, on="periodo", how="left")
    df_full = df_full.sort_values(["empresa", "periodo"]).reset_index(drop=True)

    # Si algún periodo antiguo no tuviera dato macro puntual, propagar temporalmente
    df_full[FEATURES_MACRO] = df_full[FEATURES_MACRO].ffill().bfill()

    entidades_validas: list[str] = []
    periodos_fin_ventana: list[str] = []
    X_list: list[np.ndarray] = []
    hist_rows: list[dict] = []

    for empresa, df_ent in df_full.groupby("empresa", sort=True):
        df_ent = df_ent.sort_values("periodo").reset_index(drop=True)
        tipo_ent = str(df_ent["tipo_entidad"].iloc[0])

        # Si una entidad tiene menos de 5 reportes (ej. 3 meses), rellenar al inicio para su historia en UI
        if len(df_ent) < N_TIMESTEPS:
            n_pad = N_TIMESTEPS - len(df_ent)
            pad_df = pd.concat([df_ent.iloc[[0]]] * n_pad, ignore_index=True)
            df_ent_padded = pd.concat([pad_df, df_ent], ignore_index=True)
        else:
            df_ent_padded = df_ent

        # Guardar siempre la última secuencia de 5 meses para todas las 113 entidades en historia_entidades.parquet
        ultimos_5_df = df_ent_padded.tail(N_TIMESTEPS).reset_index(drop=True)
        for idx_m, row_hist in ultimos_5_df.iterrows():
            hist_rows.append({
                "empresa": str(empresa),
                "tipo_entidad": tipo_ent,
                "periodo": str(row_hist["periodo"]),
                "mes_idx": int(idx_m + 1),
                **{f: float(row_hist[f]) for f in FEATURES},
            })

        # Generar ventanas deslizantes de 5 meses
        n_ventanas = len(df_ent_padded) - N_TIMESTEPS + 1
        for i in range(n_ventanas):
            ventana = df_ent_padded.iloc[i : i + N_TIMESTEPS]
            X_ent = ventana[FEATURES].values.astype(np.float32)
            X_list.append(X_ent)
            entidades_validas.append(str(empresa))
            periodos_fin_ventana.append(str(ventana["periodo"].iloc[-1]))

    if not X_list:
        raise RuntimeError("No se pudo construir ninguna ventana temporal.")

    X = np.stack(X_list).astype(np.float32)
    y_cont, y_cls = evaluar_secuencia_camel_sbs(X)

    # Alinear la última ventana de cada entidad con el catálogo oficial sbs_clasificaciones.parquet
    df_meta = pd.DataFrame({
        "empresa": entidades_validas,
        "periodo_fin": periodos_fin_ventana,
    })
    ultimos_indices = df_meta.groupby("empresa").tail(1).index
    for idx_u in ultimos_indices:
        emp = entidades_validas[idx_u]
        if emp in mapa_clases_final:
            y_cont[idx_u] = float(mapa_clases_final[emp]["score_continuo"])
            y_cls[idx_u] = int(mapa_clases_final[emp]["clasificacion_ordinal"]) - 1

    df_hist = pd.DataFrame(hist_rows)

    # Persistir dataset_lstm.parquet (resuelve F1: caché real de ventanas)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df_dataset_resumen = pd.DataFrame({
        "empresa": entidades_validas,
        "periodo": periodos_fin_ventana,
        TARGET_CONT: y_cont,
        TARGET_CLASE: y_cls + 1,
        "clasificacion_raw": [CLASES_LABELS[c] for c in y_cls],
        **{f"{f}_t5": X[:, -1, idx_f] for idx_f, f in enumerate(FEATURES)},
    })
    df_dataset_resumen.to_parquet(DATASET_PATH, index=False)
    df_hist.to_parquet(HISTORIA_PATH, index=False)
    _guardar_arrays(X, y_cont, y_cls, entidades_validas)

    logger.info(
        "Ventanas construidas: X=%s a partir de %d entidades únicas. Distribución clases: %s",
        X.shape,
        len(set(entidades_validas)),
        pd.Series([CLASES_LABELS[c] for c in y_cls]).value_counts().to_dict(),
    )
    return X, y_cont, y_cls, entidades_validas, df_hist


def _guardar_arrays(
    X: np.ndarray,
    y_cont: np.ndarray,
    y_cls: np.ndarray,
    entidades: list[str],
) -> None:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.save(DATA_PROCESSED_DIR / "X.npy", X)
    np.save(DATA_PROCESSED_DIR / "y_cont.npy", y_cont)
    np.save(DATA_PROCESSED_DIR / "y_cls.npy", y_cls)
    pd.Series(entidades).to_csv(
        DATA_PROCESSED_DIR / "entidades.csv", index=False, header=False
    )


def _cargar_arrays_cacheados() -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    X = np.load(DATA_PROCESSED_DIR / "X.npy")
    y_cont = np.load(DATA_PROCESSED_DIR / "y_cont.npy")
    y_cls = np.load(DATA_PROCESSED_DIR / "y_cls.npy")
    entidades = pd.read_csv(DATA_PROCESSED_DIR / "entidades.csv", header=None)[0].tolist()
    return X, y_cont, y_cls, entidades


def dividir_por_entidad_y_escalar(
    X: np.ndarray,
    y_cont: np.ndarray,
    y_cls: np.ndarray,
    entidades: list[str],
    test_size: float = 0.20,
    random_state: int = 42,
    guardar_scaler: bool = True,
) -> tuple[
    np.ndarray, np.ndarray,
    np.ndarray, np.ndarray,
    np.ndarray, np.ndarray,
    list[str], list[str],
    StandardScaler,
]:
    """
    Divide el dataset agrupando estrictamente por entidad financiera (0% fuga de datos:
    ninguna entidad de test aparece en train) de forma estratificada por su clase modal,
    y ajusta el StandardScaler ÚNICAMENTE sobre X_train.
    """
    rng = np.random.default_rng(random_state)
    df_idx = pd.DataFrame({
        "idx": np.arange(len(entidades)),
        "empresa": entidades,
        "y_cls": y_cls,
    })

    # Clase modal de cada entidad para estratificar la partición de empresas
    clase_por_empresa = (
        df_idx.groupby("empresa")["y_cls"]
        .agg(lambda s: int(s.mode().iloc[0]))
        .reset_index()
    )

    empresas_test: set[str] = set()
    for _, grp in clase_por_empresa.groupby("y_cls"):
        emps = grp["empresa"].to_numpy(dtype=object).copy()
        rng.shuffle(emps)
        if len(emps) >= 2:
            n_te = max(1, int(round(len(emps) * test_size)))
            empresas_test.update(emps[:n_te].tolist())

    mask_test = np.array([e in empresas_test for e in entidades], dtype=bool)
    mask_train = ~mask_test

    X_tr_raw, X_te_raw = X[mask_train], X[mask_test]
    yc_tr, yc_te = y_cont[mask_train], y_cont[mask_test]
    yk_tr, yk_te = y_cls[mask_train], y_cls[mask_test]

    ent_tr = sorted(set(np.array(entidades)[mask_train].tolist()))
    ent_te = sorted(set(np.array(entidades)[mask_test].tolist()))

    # Verificación estricta de cero fuga de entidades
    interseccion = set(ent_tr) & set(ent_te)
    assert len(interseccion) == 0, f"Fuga detectada en entidades: {interseccion}"

    # Ajustar StandardScaler SOLO sobre X_train
    n_tr, t, f = X_tr_raw.shape
    n_te = X_te_raw.shape[0]
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_raw.reshape(n_tr * t, f)).reshape(n_tr, t, f).astype(np.float32)
    X_te = scaler.transform(X_te_raw.reshape(n_te * t, f)).reshape(n_te, t, f).astype(np.float32)

    if guardar_scaler:
        SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, SCALER_PATH)
        logger.info("StandardScaler ajustado solo en train y guardado en %s.", SCALER_PATH)

    logger.info(
        "Split por entidad completado: Train=%d ventanas (%d entidades) | Test=%d ventanas (%d entidades) | Solapamiento=0%%.",
        len(X_tr), len(ent_tr), len(X_te), len(ent_te),
    )
    return X_tr, X_te, yc_tr, yc_te, yk_tr, yk_te, ent_tr, ent_te, scaler


def escalar_secuencias(X: np.ndarray, entrenar: bool = False) -> np.ndarray:
    """
    Escala un tensor 3D (N, 5, 9). Por seguridad (F5), `entrenar=False` por defecto
    para no sobreescribir el scaler entrenado sobre X_train.
    """
    n, t, f = X.shape
    X2d = X.reshape(n * t, f)

    if entrenar or not SCALER_PATH.exists():
        scaler = StandardScaler()
        X2d_sc = scaler.fit_transform(X2d)
        SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, SCALER_PATH)
    else:
        scaler = joblib.load(SCALER_PATH)
        X2d_sc = scaler.transform(X2d)

    return X2d_sc.reshape(n, t, f).astype(np.float32)


def escalar_secuencia_una(X_seq: np.ndarray) -> np.ndarray:
    if X_seq.ndim == 2:
        X_seq = X_seq[np.newaxis, ...]
    n, t, f = X_seq.shape
    scaler: StandardScaler = joblib.load(SCALER_PATH)
    X2d_sc = scaler.transform(X_seq.reshape(n * t, f))
    return X2d_sc.reshape(n, t, f).astype(np.float32)


def construir_secuencia_simulada(historia_4_meses: np.ndarray, mes5_features: dict) -> np.ndarray:
    mes5 = np.array([[mes5_features[f] for f in FEATURES]], dtype=np.float32)
    secuencia = np.concatenate([historia_4_meses, mes5], axis=0)
    return escalar_secuencia_una(secuencia)


def obtener_historia_entidad(empresa: str) -> pd.DataFrame:
    df = pd.read_parquet(HISTORIA_PATH)
    return df[df["empresa"] == empresa].sort_values("mes_idx").reset_index(drop=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    X, y_cont, y_cls, entidades, df_hist = consolidar_y_construir_ventanas(forzar=True)
    X_tr, X_te, yc_tr, yc_te, yk_tr, yk_te, ent_tr, ent_te, scaler = (
        dividir_por_entidad_y_escalar(X, y_cont, y_cls, entidades)
    )
    print(f"X total shape      : {X.shape}")
    print(f"X_train / X_test   : {X_tr.shape} / {X_te.shape}")
    print(f"Entidades Train/Te : {len(ent_tr)} / {len(ent_te)} (Intersección: {len(set(ent_tr) & set(ent_te))})")
    print(f"Scaler scale_      : {np.round(scaler.scale_, 4)}")
    print(f"Clases en Train    : {np.unique(yk_tr).tolist()}")
    print(f"Clases en Test     : {np.unique(yk_te).tolist()}")