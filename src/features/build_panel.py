"""
build_panel.py
Construcción del panel temporal alineado con horizonte h = 1 semestre (6 meses),
ingeniería de características sin fuga de datos (lags, tendencias, volatilidad, macro)
y tensores 3D secuenciales `(N, 6, F_seq)` alineados 1-a-1 con el panel tabular.

Garantías metodológicas:
- Para predecir `periodo_target = t` (marzo o septiembre), TODA variable financiera SBS,
  macro BCRP e historial de calificación proviene estrictamente de `fecha <= t - 6 meses`.
- Cero `.bfill()` y cero imputación estadística global: todo `NaN` genuino permanece
  intacto para imputarse dentro de cada fold en `src.validation.temporal_splits`.
- Separación explícita entre `FEATURES_FUNDAMENTALES` (sin historial de rating) y
  `FEATURES_COMPLETAS` (fundamentales + historial de rating rezagado `t-6m` y `t-12m`).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    BCRP_MACRO_PATH,
    FEATURE_GROUPS_PATH,
    FEATURES_PANEL_SEMESTRAL_PATH,
    FINANCIALS_CLEAN_PATH,
    MAPEO_CLASES_TARGET_PATH,
    MAPEO_ORDINAL_COMPLETO,
    PANEL_MODEL_PATH,
    TARGET_CLEAN_PATH,
    X_SEQ_FEATURES_RAW_PATH,
    X_SEQ_RAW_PATH,
)

logger = logging.getLogger(__name__)

HORIZONTE_MESES: int = 6
VENTANA_SEQ_MESES: int = 6

RATIOS_CON_LAGS: list[str] = [
    "morosidad",
    "cartera_alto_riesgo",
    "cobertura_provisiones",
    "roe_ltm",
    "roa_ltm",
    "patrimonio_activo",
    "liquidez_mn",
    "liquidez_me",
    "rcg_oficial",
    "tamano_log_activo",
]

RATIOS_ADICIONALES_CORTE: list[str] = [
    "apalancamiento",
    "ratio_cobranza_judicial",
    "margen_financiero_ltm",
    "eficiencia_operativa_ltm",
    "dolarizacion_creditos",
    "dolarizacion_depositos",
    "tamano_log_creditos",
]

RATIOS_DELTAS: list[str] = [
    "morosidad",
    "roe_ltm",
    "patrimonio_activo",
    "liquidez_mn",
    "liquidez_me",
]

RATIOS_VOLATILIDAD: list[str] = [
    "morosidad",
    "liquidez_mn",
    "liquidez_me",
    "roe_ltm",
]

VARS_MACRO: list[str] = [
    "pbi_real",
    "inflacion_ipc",
    "tipo_cambio",
    "tasa_referencia",
    "embig_peru",
]

FEATURES_MICRO_BASE: list[str] = [
    "patrimonio_activo",
    "apalancamiento",
    "rcg_oficial",
    "morosidad",
    "cartera_alto_riesgo",
    "cobertura_provisiones",
    "ratio_cobranza_judicial",
    "roe_ltm",
    "roa_ltm",
    "margen_financiero_ltm",
    "eficiencia_operativa_ltm",
    "liquidez_mn",
    "liquidez_me",
    "dolarizacion_creditos",
    "dolarizacion_depositos",
    "tamano_log_activo",
    "tamano_log_creditos",
]

FEATURES_SEQ: list[str] = FEATURES_MICRO_BASE + VARS_MACRO

FEATURES_HISTORIAL_RATING: list[str] = [
    "rating_prev_1",
    "rating_prev_2",
    "delta_rating_prev",
    "es_downgrade_prev",
]

COLS_ONEHOT_TIPO: list[str] = [
    "tipo_banco",
    "tipo_financiera",
    "tipo_caja_municipal",
    "tipo_caja_rural",
]

META_COLS: list[str] = [
    "entity_id",
    "nombre_canonico",
    "tipo_entidad",
    "tipo_entidad_vigente",
    "fecha_corte_features",
    "periodo_target",
]

TARGET_COLS: list[str] = [
    "rating_raw",
    "target_granular",
    "target_model",
    "rating_mediana",
    "n_clasificadoras",
    "dispersion_clasificadoras",
]

# Bloques ordinales iniciales consistentes con riesgo bancario SBS (menor = mejor)
BLOQUES_ORDINALES_BASE: list[tuple[str, list[str]]] = [
    ("A+/A", ["A+", "A"]),
    ("A-", ["A-"]),
    ("B+", ["B+"]),
    ("B", ["B"]),
    ("B-", ["B-"]),
    ("C+/C/C-/D/E", ["C+", "C", "C-", "D", "E"]),
]


def periodo_a_indice(periodo_ym: str) -> int:
    """Convierte 'YYYY-MM' a entero ordinal de meses (anio * 12 + mes)."""
    anio_s, mes_s = str(periodo_ym).strip().split("-")
    return int(anio_s) * 12 + int(mes_s)


def indice_a_periodo(indice: int) -> str:
    """Convierte entero ordinal de meses (anio * 12 + mes) a 'YYYY-MM'."""
    anio = (indice - 1) // 12
    mes = ((indice - 1) % 12) + 1
    return f"{anio:04d}-{mes:02d}"


def desplazar_periodo(periodo_ym: str, delta_meses: int) -> str:
    """Desplaza un periodo 'YYYY-MM' exactamente `delta_meses` meses calendario."""
    return indice_a_periodo(periodo_a_indice(periodo_ym) + int(delta_meses))


def diferencia_meses(periodo_a: str, periodo_b: str) -> int:
    """Retorna la diferencia exacta en meses calendario: `periodo_a - periodo_b`."""
    return periodo_a_indice(periodo_a) - periodo_a_indice(periodo_b)


def _construir_features_macro(df_macro: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Calcula niveles, variaciones 6m/12m y volatilidad 12m de BCRP sin fuga futura."""
    df_m = df_macro.sort_values("periodo").drop_duplicates("periodo").reset_index(drop=True).copy()
    df_m["indice_mes"] = df_m["periodo"].map(periodo_a_indice)

    cont_6 = (df_m["indice_mes"] - df_m["indice_mes"].shift(6)) == 6
    cont_12 = (df_m["indice_mes"] - df_m["indice_mes"].shift(12)) == 12
    cont_vol12 = (df_m["indice_mes"] - df_m["indice_mes"].shift(11)) == 11

    cols_macro_feat: list[str] = []
    extra: dict[str, pd.Series] = {}

    for col in VARS_MACRO:
        cols_macro_feat.append(col)
        if col == "tipo_cambio":
            prev6 = df_m[col].shift(6).where(df_m[col].shift(6) > 0, np.nan)
            prev12 = df_m[col].shift(12).where(df_m[col].shift(12) > 0, np.nan)
            var_6m = ((df_m[col] / prev6) - 1.0) * 100.0
            var_12m = ((df_m[col] / prev12) - 1.0) * 100.0
        else:
            var_6m = df_m[col] - df_m[col].shift(6)
            var_12m = df_m[col] - df_m[col].shift(12)

        vol_12m = df_m[col].rolling(12, min_periods=12).std()

        extra[f"{col}_var_6m"] = var_6m.where(cont_6, np.nan)
        extra[f"{col}_var_12m"] = var_12m.where(cont_12, np.nan)
        extra[f"{col}_vol_12m"] = vol_12m.where(cont_vol12, np.nan)
        cols_macro_feat.extend([f"{col}_var_6m", f"{col}_var_12m", f"{col}_vol_12m"])

    df_out = pd.concat([df_m[["periodo", *VARS_MACRO]], pd.DataFrame(extra, index=df_m.index)], axis=1)
    return df_out, cols_macro_feat


def _construir_features_micro_mensuales(df_fin: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """
    Calcula lags exactos (0, 3m, 6m, 12m), deltas (3m, 6m, 12m), crecimientos nominales
    de activos/créditos y volatilidad rolling (6m, 12m) estrictamente sobre el pasado
    de cada `entity_id`.
    """
    df = df_fin.sort_values(["entity_id", "periodo"]).reset_index(drop=True).copy()
    df["indice_mes"] = df["periodo"].map(periodo_a_indice)

    g = df.groupby("entity_id", sort=False)
    cont = {k: (df["indice_mes"] - g["indice_mes"].shift(k)) == k for k in (3, 5, 6, 11, 12)}

    extra: dict[str, pd.Series] = {}
    cols_micro_feat: list[str] = []

    # 1. Niveles al corte (lag0) y rezagos (lag3m, lag6m, lag12m) de los 10 ratios clave
    for col in RATIOS_CON_LAGS:
        extra[f"{col}_lag0"] = df[col]
        cols_micro_feat.append(f"{col}_lag0")
        for k in (3, 6, 12):
            extra[f"{col}_lag{k}m"] = g[col].shift(k).where(cont[k], np.nan)
            cols_micro_feat.append(f"{col}_lag{k}m")

    # 2. Ratios adicionales al corte (lag0)
    for col in RATIOS_ADICIONALES_CORTE:
        extra[f"{col}_lag0"] = df[col]
        cols_micro_feat.append(f"{col}_lag0")

    # 3. Tendencias / deltas (3m, 6m, 12m)
    for col in RATIOS_DELTAS:
        for k in (3, 6, 12):
            extra[f"{col}_delta_{k}m"] = (df[col] - g[col].shift(k)).where(cont[k], np.nan)
            cols_micro_feat.append(f"{col}_delta_{k}m")

    extra["rcg_oficial_delta_12m"] = (df["rcg_oficial"] - g["rcg_oficial"].shift(12)).where(cont[12], np.nan)
    cols_micro_feat.append("rcg_oficial_delta_12m")

    # 4. Crecimiento nominal de activos y créditos directos (3m, 6m, 12m, en %)
    activos_nivel = np.expm1(df["tamano_log_activo"])
    creditos_nivel = np.expm1(df["tamano_log_creditos"])
    for nombre, serie_nivel in (("activos", activos_nivel), ("creditos", creditos_nivel)):
        s_grp = serie_nivel.groupby(df["entity_id"], sort=False)
        for k in (3, 6, 12):
            prev = s_grp.shift(k).where(s_grp.shift(k) > 0, np.nan)
            crec = ((serie_nivel / prev) - 1.0) * 100.0
            extra[f"crec_{nombre}_{k}m"] = crec.where(cont[k], np.nan)
            cols_micro_feat.append(f"crec_{nombre}_{k}m")

    # 5. Volatilidad móvil (6m y 12m, estrictamente <= fecha_corte_features)
    for col in RATIOS_VOLATILIDAD:
        vol_6m = (
            df.groupby("entity_id", sort=False)[col]
            .rolling(6, min_periods=6)
            .std()
            .reset_index(level=0, drop=True)
            .where(cont[5], np.nan)
        )
        vol_12m = (
            df.groupby("entity_id", sort=False)[col]
            .rolling(12, min_periods=12)
            .std()
            .reset_index(level=0, drop=True)
            .where(cont[11], np.nan)
        )
        extra[f"{col}_vol_6m"] = vol_6m
        extra[f"{col}_vol_12m"] = vol_12m
        cols_micro_feat.extend([f"{col}_vol_6m", f"{col}_vol_12m"])

    df_out = pd.concat([df, pd.DataFrame(extra, index=df.index)], axis=1)
    return df_out, cols_micro_feat


def _construir_tensor_secuencial(
    df_mensual_completo: pd.DataFrame,
    df_semestral: pd.DataFrame,
) -> np.ndarray:
    """
    Construye `X_seq` con forma `(N, 6, len(FEATURES_SEQ))` alineado 1-a-1 con `df_semestral`.
    Para cada `(entity_id, fecha_corte_features)` toma exactamente los 6 meses calendario
    `[fecha_corte - 5m .. fecha_corte]` (`t-11m` hasta `t-6m`). Deja `NaN` si faltara algún
    mes inicial (cero padding sintético ni `.bfill()`).
    """
    n_filas = len(df_semestral)
    n_canales = len(FEATURES_SEQ)
    X_seq = np.full((n_filas, VENTANA_SEQ_MESES, n_canales), np.nan, dtype=np.float32)

    # Índice rápido por (entity_id, indice_mes) -> vector de features secuenciales
    valores_mat = df_mensual_completo[FEATURES_SEQ].to_numpy(dtype=np.float32)
    lookup: dict[tuple[str, int], np.ndarray] = {}
    for idx_row, (eid, idx_m) in enumerate(
        zip(df_mensual_completo["entity_id"].tolist(), df_mensual_completo["indice_mes"].tolist())
    ):
        lookup[(eid, int(idx_m))] = valores_mat[idx_row]

    for i_out, (eid, fecha_corte) in enumerate(
        zip(df_semestral["entity_id"].tolist(), df_semestral["fecha_corte_features"].tolist())
    ):
        idx_fin = periodo_a_indice(fecha_corte)
        for paso in range(VENTANA_SEQ_MESES):
            idx_mes_paso = idx_fin - (VENTANA_SEQ_MESES - 1 - paso)
            vec = lookup.get((eid, idx_mes_paso))
            if vec is not None:
                X_seq[i_out, paso, :] = vec

    return X_seq


def construir_features_semestrales(
    financials_path: Path = FINANCIALS_CLEAN_PATH,
    macro_path: Path = BCRP_MACRO_PATH,
    desde_target: str = "2012-03",
    hasta_target: str = "2026-03",
    output_features_path: Path = FEATURES_PANEL_SEMESTRAL_PATH,
    output_x_seq_path: Path = X_SEQ_FEATURES_RAW_PATH,
    output_groups_path: Path = FEATURE_GROUPS_PATH,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """
    Construye el panel semestral de features (`fecha_corte_features = periodo_target - 6m`)
    y su tensor 3D alineado `X_seq` (6 meses `[t-11m .. t-6m]`) usando únicamente datos reales.
    """
    df_fin = pd.read_parquet(financials_path)
    df_macro = pd.read_parquet(macro_path)

    df_micro_m, cols_micro_feat = _construir_features_micro_mensuales(df_fin)
    df_macro_m, cols_macro_feat = _construir_features_macro(df_macro)

    # Cruce mensual exacto por periodo (cero fuga: ambos corresponden al mismo mes)
    df_mensual = df_micro_m.merge(df_macro_m, on="periodo", how="left")

    # Crecimiento real interanual 12m deflactado por inflación IPC 12m del mismo corte
    deflactor = 1.0 + (df_mensual["inflacion_ipc"] / 100.0)
    deflactor = deflactor.where(deflactor > 0, np.nan)
    df_mensual["crec_real_activos_12m"] = (((1.0 + df_mensual["crec_activos_12m"] / 100.0) / deflactor) - 1.0) * 100.0
    df_mensual["crec_real_creditos_12m"] = (((1.0 + df_mensual["crec_creditos_12m"] / 100.0) / deflactor) - 1.0) * 100.0
    cols_micro_feat = cols_micro_feat + ["crec_real_activos_12m", "crec_real_creditos_12m"]

    # Seleccionar cortes semestrales (marzo y septiembre) como fecha_corte_features = t - 6m
    mask_sem = df_mensual["mes"].isin([3, 9])
    df_sem = df_mensual.loc[mask_sem].copy()
    df_sem["fecha_corte_features"] = df_sem["periodo"].astype(str)
    df_sem["periodo_target"] = df_sem["fecha_corte_features"].map(lambda p: desplazar_periodo(p, HORIZONTE_MESES))
    df_sem = df_sem[
        (df_sem["periodo_target"] >= desde_target) & (df_sem["periodo_target"] <= hasta_target)
    ].copy()

    # One-hot de tipología vigente AL CORTE fecha_corte_features (sin fuga futura de cambios de licencia)
    df_sem["tipo_banco"] = (df_sem["tipo_entidad_vigente"] == "Banco").astype(np.float32)
    df_sem["tipo_financiera"] = (df_sem["tipo_entidad_vigente"] == "Financiera").astype(np.float32)
    df_sem["tipo_caja_municipal"] = (df_sem["tipo_entidad_vigente"] == "Caja Municipal").astype(np.float32)
    df_sem["tipo_caja_rural"] = (df_sem["tipo_entidad_vigente"] == "Caja Rural").astype(np.float32)

    df_sem = df_sem.sort_values(["periodo_target", "entity_id"]).reset_index(drop=True)

    # Validar brecha exacta de 6 meses en el 100% de las filas
    brechas = [
        diferencia_meses(pt, fc)
        for pt, fc in zip(df_sem["periodo_target"].tolist(), df_sem["fecha_corte_features"].tolist())
    ]
    assert all(b == HORIZONTE_MESES for b in brechas), "Violación de horizonte h=6 meses."

    features_fundamentales = cols_micro_feat + cols_macro_feat + COLS_ONEHOT_TIPO
    features_completas = features_fundamentales + FEATURES_HISTORIAL_RATING

    cols_guardar = META_COLS + features_fundamentales
    df_sem_out = df_sem[cols_guardar].copy()
    df_sem_out[features_fundamentales] = df_sem_out[features_fundamentales].replace([np.inf, -np.inf], np.nan)

    X_seq = _construir_tensor_secuencial(df_mensual, df_sem_out)
    assert len(df_sem_out) == X_seq.shape[0], "Desalineación entre panel semestral y X_seq."

    feature_groups: dict[str, Any] = {
        "horizonte_meses": HORIZONTE_MESES,
        "ventana_seq_meses": VENTANA_SEQ_MESES,
        "FEATURES_FUNDAMENTALES": features_fundamentales,
        "FEATURES_HISTORIAL_RATING": FEATURES_HISTORIAL_RATING,
        "FEATURES_COMPLETAS": features_completas,
        "FEATURES_SEQ": FEATURES_SEQ,
        "META_COLS": META_COLS,
        "TARGET_COLS": TARGET_COLS,
    }

    output_features_path.parent.mkdir(parents=True, exist_ok=True)
    df_sem_out.to_parquet(output_features_path, index=False)
    np.save(output_x_seq_path, X_seq)
    with open(output_groups_path, "w", encoding="utf-8") as fh:
        json.dump(feature_groups, fh, indent=2, ensure_ascii=False)

    logger.info(
        "Features semestrales guardados en %s (%d filas × %d features fundamentales) | X_seq=%s.",
        output_features_path,
        len(df_sem_out),
        len(features_fundamentales),
        X_seq.shape,
    )
    return df_sem_out, X_seq, feature_groups


def construir_mapeo_clases_target(
    series_rating: pd.Series,
    min_soporte: int = 15,
    min_clases: int = 5,
) -> tuple[dict[str, Any], pd.Series]:
    """
    Construye el agrupamiento ordinal bancario para `target_model` preservando monotonicidad
    y garantizando soporte suficiente por clase (fusionando bloques adyacentes si alguno
    tiene < `min_soporte` y el número de clases supera `min_clases`).
    """
    ratings_limpios = series_rating.astype(str).str.strip()
    conteo_granular = {
        r: int((ratings_limpios == r).sum())
        for r in MAPEO_ORDINAL_COMPLETO
        if int((ratings_limpios == r).sum()) > 0
    }

    bloques: list[dict[str, Any]] = [
        {"etiqueta": etq, "ratings": list(lista_r)}
        for etq, lista_r in BLOQUES_ORDINALES_BASE
    ]

    def _soporte_bloque(b: dict[str, Any]) -> int:
        return sum(conteo_granular.get(r, 0) for r in b["ratings"])

    # Eliminar bloques base con 0 observaciones en todo el panel solo si son redundantes,
    # o fusionar bloques con soporte < min_soporte con el vecino ordinal más cercano.
    while len(bloques) > min_clases:
        soportes = [_soporte_bloque(b) for b in bloques]
        min_val = min(soportes)
        if min_val >= min_soporte:
            break
        idx_min = soportes.index(min_val)
        if idx_min == 0:
            idx_vecino = 1
        elif idx_min == len(bloques) - 1:
            idx_vecino = len(bloques) - 2
        else:
            idx_vecino = idx_min - 1 if soportes[idx_min - 1] <= soportes[idx_min + 1] else idx_min + 1

        i_lo, i_hi = sorted((idx_min, idx_vecino))
        nuevo_ratings = bloques[i_lo]["ratings"] + bloques[i_hi]["ratings"]
        nueva_etq = f"{bloques[i_lo]['etiqueta']}/{bloques[i_hi]['etiqueta']}"
        bloques[i_lo] = {"etiqueta": nueva_etq, "ratings": nuevo_ratings}
        bloques.pop(i_hi)

    mapeo_rating_a_nivel: dict[str, int] = {}
    etiquetas_nivel: dict[str, str] = {}
    soporte_agrupado: dict[str, int] = {}
    for nivel, b in enumerate(bloques):
        etiquetas_nivel[str(nivel)] = b["etiqueta"]
        soporte_agrupado[f"{nivel} ({b['etiqueta']})"] = _soporte_bloque(b)
        for r in b["ratings"]:
            mapeo_rating_a_nivel[r] = nivel

    target_model = ratings_limpios.map(mapeo_rating_a_nivel)
    if target_model.isna().any():
        desconocidos = sorted(ratings_limpios[target_model.isna()].unique().tolist())
        raise ValueError(f"Calificaciones fuera del mapeo ordinal SBS: {desconocidos}")

    auditoria = {
        "min_soporte_configurado": int(min_soporte),
        "n_clases_model": len(bloques),
        "etiquetas_nivel": etiquetas_nivel,
        "mapeo_rating_a_nivel": mapeo_rating_a_nivel,
        "soporte_granular": conteo_granular,
        "soporte_agrupado": soporte_agrupado,
    }
    return auditoria, target_model.astype(int)


def _agregar_historial_rating_rezagado(df_target: pd.DataFrame) -> pd.DataFrame:
    """
    Agrega `rating_prev_1` (en t-6m), `rating_prev_2` (en t-12m), `delta_rating_prev`
    y `es_downgrade_prev` estrictamente desde periodos anteriores del mismo `entity_id`.
    """
    df_t = df_target.copy()
    df_t = df_t.rename(columns={"periodo": "periodo_target"})
    df_t["periodo_prev_1"] = df_t["periodo_target"].map(lambda p: desplazar_periodo(p, -HORIZONTE_MESES))
    df_t["periodo_prev_2"] = df_t["periodo_target"].map(lambda p: desplazar_periodo(p, -2 * HORIZONTE_MESES))

    lookup = df_t[["entity_id", "periodo_target", "rating_conservador_ord"]].drop_duplicates(
        subset=["entity_id", "periodo_target"]
    )

    df_t = df_t.merge(
        lookup.rename(columns={"periodo_target": "periodo_prev_1", "rating_conservador_ord": "rating_prev_1"}),
        on=["entity_id", "periodo_prev_1"],
        how="left",
    )
    df_t = df_t.merge(
        lookup.rename(columns={"periodo_target": "periodo_prev_2", "rating_conservador_ord": "rating_prev_2"}),
        on=["entity_id", "periodo_prev_2"],
        how="left",
    )

    df_t["delta_rating_prev"] = df_t["rating_prev_1"] - df_t["rating_prev_2"]
    df_t["es_downgrade_prev"] = np.where(
        df_t["delta_rating_prev"].notna(),
        (df_t["delta_rating_prev"] > 0).astype(float),
        np.nan,
    )
    return df_t.drop(columns=["periodo_prev_1", "periodo_prev_2"])


def construir_panel_modelado(
    df_features_sem: pd.DataFrame,
    X_seq_sem: np.ndarray,
    df_target: pd.DataFrame,
    feature_groups: dict[str, Any],
    min_soporte: int = 15,
    output_panel_path: Path = PANEL_MODEL_PATH,
    output_x_seq_path: Path = X_SEQ_RAW_PATH,
    output_groups_path: Path = FEATURE_GROUPS_PATH,
    output_mapeo_path: Path = MAPEO_CLASES_TARGET_PATH,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    """
    Une `df_features_sem` con `df_target` oficial (`sbs_target_clean.parquet`), añade
    el historial rezagado de rating (`t-6m`, `t-12m`), construye `target_model` y
    persiste `panel_model.parquet`, `X_seq_raw.npy`, `feature_groups.json` y
    `reports/mapeo_clases_target.json`.
    """
    assert len(df_features_sem) == X_seq_sem.shape[0]
    df_f = df_features_sem.copy()
    df_f["_seq_idx"] = np.arange(len(df_f), dtype=int)

    df_t = _agregar_historial_rating_rezagado(df_target)
    cols_target_join = [
        "entity_id",
        "periodo_target",
        "rating_conservador",
        "rating_conservador_ord",
        "rating_mediana",
        "n_clasificadoras",
        "dispersion_clasificadoras",
        *FEATURES_HISTORIAL_RATING,
    ]
    df_panel = df_f.merge(df_t[cols_target_join], on=["entity_id", "periodo_target"], how="inner")
    if df_panel.empty:
        raise RuntimeError("El cruce entre features semestrales y target oficial devolvió 0 filas.")

    df_panel = df_panel.rename(
        columns={
            "rating_conservador": "rating_raw",
            "rating_conservador_ord": "target_granular",
        }
    )
    df_panel = df_panel.sort_values(["periodo_target", "entity_id"]).reset_index(drop=True)

    # Alinear 1-a-1 X_seq_raw con el orden final del panel tabular
    indices_seq = df_panel["_seq_idx"].to_numpy(dtype=int)
    X_seq_aligned = X_seq_sem[indices_seq].copy()
    df_panel = df_panel.drop(columns=["_seq_idx"])

    mapeo_audit, target_model = construir_mapeo_clases_target(df_panel["rating_raw"], min_soporte=min_soporte)
    df_panel["target_model"] = target_model

    # Verificación estricta de no-leakage y alineación
    brechas = [
        diferencia_meses(pt, fc)
        for pt, fc in zip(df_panel["periodo_target"].tolist(), df_panel["fecha_corte_features"].tolist())
    ]
    assert all(b == HORIZONTE_MESES for b in brechas)
    assert len(df_panel) == X_seq_aligned.shape[0]

    cols_finales = META_COLS + TARGET_COLS + feature_groups["FEATURES_COMPLETAS"]
    df_panel = df_panel[cols_finales]

    output_panel_path.parent.mkdir(parents=True, exist_ok=True)
    output_mapeo_path.parent.mkdir(parents=True, exist_ok=True)
    df_panel.to_parquet(output_panel_path, index=False)
    np.save(output_x_seq_path, X_seq_aligned)
    with open(output_groups_path, "w", encoding="utf-8") as fh:
        json.dump(feature_groups, fh, indent=2, ensure_ascii=False)
    with open(output_mapeo_path, "w", encoding="utf-8") as fh:
        json.dump(mapeo_audit, fh, indent=2, ensure_ascii=False)

    logger.info(
        "Panel modelado guardado en %s (%d filas, %d entidades, %d clases target_model) | X_seq=%s.",
        output_panel_path,
        len(df_panel),
        df_panel["entity_id"].nunique(),
        mapeo_audit["n_clases_model"],
        X_seq_aligned.shape,
    )
    return df_panel, X_seq_aligned, mapeo_audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Construye el panel temporal semestral (h=6m), features y tensor 3D X_seq."
    )
    parser.add_argument("--desde-target", default="2012-03", help="Primer periodo_target semestral (YYYY-MM).")
    parser.add_argument("--hasta-target", default="2026-03", help="Último periodo_target semestral (YYYY-MM).")
    parser.add_argument("--min-soporte", type=int, default=15, help="Soporte mínimo por clase en target_model.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    df_sem, X_seq_sem, groups = construir_features_semestrales(
        desde_target=args.desde_target,
        hasta_target=args.hasta_target,
    )
    print(
        f"FEATURES SEMESTRALES OK | Panel={df_sem.shape} | X_seq={X_seq_sem.shape} | "
        f"Fundamentales={len(groups['FEATURES_FUNDAMENTALES'])} | "
        f"Completas={len(groups['FEATURES_COMPLETAS'])} | Canales_Seq={len(groups['FEATURES_SEQ'])}"
    )

    if not TARGET_CLEAN_PATH.exists():
        logger.warning(
            "No existe %s (target oficial SBS pendiente de descarga local por bloqueo WAF Imperva Incapsula). "
            "Se generaron `features_panel_semestral.parquet`, `X_seq_features_raw.npy` y `feature_groups.json` "
            "con datos 100%% reales; NO se genera `panel_model.parquet` sintético.",
            TARGET_CLEAN_PATH,
        )
        return 0

    df_target = pd.read_parquet(TARGET_CLEAN_PATH)
    df_panel, X_seq, mapeo = construir_panel_modelado(
        df_features_sem=df_sem,
        X_seq_sem=X_seq_sem,
        df_target=df_target,
        feature_groups=groups,
        min_soporte=args.min_soporte,
    )
    print(
        f"PANEL MODELADO OK | Panel={df_panel.shape} | X_seq_raw={X_seq.shape} | "
        f"Clases target_model={mapeo['n_clases_model']} | Distribución={mapeo['soporte_agrupado']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
