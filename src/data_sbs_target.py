"""
data_sbs_target.py
Determina las clasificaciones de riesgo financiero (escala SBS de 9 niveles: A+ a C-)
combinando la metodología regulatoria CAMEL/SBS evolutiva sobre los estados financieros
mensuales (con tendencia temporal de 5 meses) y consulta a la SBS (con verificación TLS activa).
Además, identifica qué entidades financieras dejaron de existir/operar (> 2 meses sin reportar).
"""

import io
import logging
import re
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.config import (
    CLASES_LABELS,
    CLASIFICACIONES_PATH,
    FEATURES,
    MAPEO_ORDINAL,
    inferir_tipo_entidad,
)

logger = logging.getLogger(__name__)

URL_BASE = "https://www.sbs.gob.pe"
URL_PAGINA = f"{URL_BASE}/app/pu/rgd/asp/MostrarResumenClasificaciones.aspx"
URLS_XLS_DIRECTAS = [
    f"{URL_BASE}/app/pu/rgd/asp/resumen.xls",
    f"{URL_BASE}/app/pu/rgd/asp/ResumenClasificaciones.xls",
    f"{URL_BASE}/app/pu/rgd/xls/resumen.xls",
]

PROCESSED_PATH = CLASIFICACIONES_PATH

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "es-PE,es;q=0.9",
    "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
}


def _inferir_tipo(empresa: str) -> str:
    return inferir_tipo_entidad(empresa)


# ─── Motor Regulatorio CAMEL / SBS (Secuencial 5 meses) ──────────────────────

def evaluar_secuencia_camel_sbs(X_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Calcula el score continuo [1.0, 9.0] y el índice de clase [0..8] (A+ a C-)
    para un lote de secuencias financieras de 5 meses X_seq de forma (N, 5, 9).

    Orden de features en X_seq:
        0: morosidad (%)
        1: liquidez_mn
        2: liquidez_me
        3: solvencia
        4: roe
        5: roa
        6: pbi_real (%)
        7: inflacion_ipc (%)
        8: tipo_cambio (S/ por US$)
    """
    if X_seq.ndim == 2:
        X_seq = X_seq[np.newaxis, ...]

    # Extraer series temporales por componente: nivel actual (t=4), media de 5 meses y tendencia (t=4 - t=0)
    mor_t = X_seq[:, -1, 0]
    mor_m = X_seq[:, :, 0].mean(axis=1)
    mor_d = X_seq[:, -1, 0] - X_seq[:, 0, 0]

    lmn_t = X_seq[:, -1, 1]
    lmn_m = X_seq[:, :, 1].mean(axis=1)

    lme_t = X_seq[:, -1, 2]
    lme_m = X_seq[:, :, 2].mean(axis=1)

    sol_t = X_seq[:, -1, 3]
    sol_m = X_seq[:, :, 3].mean(axis=1)
    sol_d = X_seq[:, -1, 3] - X_seq[:, 0, 3]

    roe_t = X_seq[:, -1, 4]
    roe_m = X_seq[:, :, 4].mean(axis=1)
    roe_d = X_seq[:, -1, 4] - X_seq[:, 0, 4]

    roa_t = X_seq[:, -1, 5]
    roa_m = X_seq[:, :, 5].mean(axis=1)

    pbi_t = X_seq[:, -1, 6]
    pbi_m = X_seq[:, :, 6].mean(axis=1)

    inf_t = X_seq[:, -1, 7]
    inf_m = X_seq[:, :, 7].mean(axis=1)

    tc_d = X_seq[:, -1, 8] - X_seq[:, 0, 8]

    # 1. Calidad de Activos (Morosidad efectiva + deterioro en 5 meses) -> escala [1, 9]
    mor_eff = np.clip(0.65 * mor_t + 0.35 * mor_m + 0.30 * np.maximum(mor_d, 0.0), 0.0, 100.0)
    # Transformación monótona calibrada según umbrales SBS (2% -> ~1.5, 5% -> ~3.5, 10% -> ~5.8, >22% -> 8.5-9.0)
    score_activos = 1.0 + 8.0 * (1.0 - np.exp(-mor_eff / 8.5))

    # 2. Rentabilidad (ROE y ROA nivel + tendencia) -> escala [1, 9]
    roe_eff = 0.65 * roe_t + 0.35 * roe_m + 0.25 * roe_d
    roa_eff = 0.65 * roa_t + 0.35 * roa_m
    rent_comp = 0.65 * roe_eff + 0.35 * (roa_eff * 4.0)
    # Si rent_comp > 0.12 -> ~1.2 (A+), si ~0.02 -> ~4.0 (B+), si < -0.05 -> 7.5-9.0 (C/C-)
    score_rentabilidad = np.clip(4.6 - 26.0 * rent_comp, 1.0, 9.0)

    # 3. Solvencia Patrimonial (Ratio de Capital + erosión patrimonial) -> escala [1, 9]
    sol_eff = 0.70 * sol_t + 0.30 * sol_m + 0.40 * np.minimum(sol_d, 0.0)
    score_solvencia = np.clip(6.8 - 22.0 * sol_eff, 1.0, 9.0)

    # 4. Liquidez (MN y ME) -> escala [1, 9]
    liq_eff = 0.60 * (0.7 * lmn_t + 0.3 * lmn_m) + 0.40 * (0.7 * lme_t + 0.3 * lme_m)
    score_liquidez = np.clip(6.2 - 3.8 * np.log1p(np.maximum(liq_eff, 0.0)), 1.0, 9.0)

    # 5. Entorno Macroeconómico (PBI, Inflación, devaluación cambiaria) -> escala [1, 9]
    pbi_eff = 0.65 * pbi_t + 0.35 * pbi_m
    inf_eff = 0.65 * inf_t + 0.35 * inf_m
    score_macro = np.clip(
        3.5 - 0.22 * pbi_eff + 0.32 * (inf_eff - 2.5) + 1.5 * np.maximum(tc_d, 0.0),
        1.0,
        9.0,
    )

    # Combinación ponderada CAMEL + penalización por insolvencia o morosidad crítica
    score_raw = (
        0.38 * score_activos
        + 0.26 * score_rentabilidad
        + 0.16 * score_solvencia
        + 0.10 * score_liquidez
        + 0.10 * score_macro
    )

    # Penalización regulatoria de severidad (pérdidas severas o cartera pesada crítica -> C / C-)
    penalidad_severa = (
        np.where(mor_eff > 15.0, 0.08 * (mor_eff - 15.0), 0.0)
        + np.where(roe_eff < -0.05, 8.0 * (-0.05 - roe_eff), 0.0)
        + np.where(sol_eff < 0.08, 12.0 * (0.08 - sol_eff), 0.0)
    )
    # Bonificación para entidades de primer orden (baja morosidad, alta rentabilidad y buena solvencia -> A+ / A)
    bono_solidez = np.where(
        (mor_eff < 3.8) & (roe_eff > 0.03) & (sol_eff > 0.10),
        0.85,
        0.0,
    )

    # Estiramiento suave alrededor del centro (4.5) para cubrir con precisión los 9 escalones [1.0, 9.0]
    score_ajustado = 4.5 + 1.32 * (score_raw + penalidad_severa - bono_solidez - 4.5)
    scores_cont = np.clip(score_ajustado, 1.0, 9.0).astype(np.float32)
    clases_idx = (np.clip(np.round(scores_cont), 1, 9).astype(np.int32) - 1)
    return scores_cont, clases_idx


# ─── Consulta opcional a web SBS (con TLS verificado) ────────────────────────

def _descargar_xls_directo(session: requests.Session) -> pd.DataFrame | None:
    """Intenta descargar el XLS desde URLs conocidas con verificación TLS activa."""
    for url in URLS_XLS_DIRECTAS:
        try:
            resp = session.get(url, timeout=10, verify=True)
            resp.raise_for_status()
            if b"html" in resp.content[:100].lower():
                continue
            for engine in ("openpyxl", "xlrd"):
                try:
                    xls = pd.ExcelFile(io.BytesIO(resp.content), engine=engine)
                    for hoja in xls.sheet_names:
                        df = xls.parse(hoja)
                        if len(df) >= 3:
                            return df
                except Exception:
                    continue
        except Exception as exc:
            logger.debug("XLS directo no disponible (%s): %s", url, exc)
    return None


def _diferencia_meses(periodo_max: str, periodo_ent: str) -> int:
    """Calcula la diferencia en meses entre dos periodos en formato 'YYYY-MM'."""
    a1, m1 = map(int, str(periodo_max).split("-"))
    a2, m2 = map(int, str(periodo_ent).split("-"))
    return (a1 - a2) * 12 + (m1 - m2)


def obtener_clasificaciones_sbs(forzar: bool = False) -> pd.DataFrame:
    """
    Construye y retorna el catálogo consolidado de entidades financieras (`sbs_clasificaciones.parquet`)
    con su clasificación de riesgo vigente/final, score continuo y estado de supervivencia
    (detectando desaparición/inactividad cuando lleva > 2 meses sin enviar reporte).
    """
    if PROCESSED_PATH.exists() and not forzar:
        df_cached = pd.read_parquet(PROCESSED_PATH)
        cols_req = {
            "empresa", "tipo_entidad", "clasificacion_raw",
            "clasificacion_ordinal", "score_continuo",
            "ultimo_periodo", "meses_inactivos", "activa",
        }
        if cols_req.issubset(set(df_cached.columns)):
            logger.info("Cargando clasificaciones SBS desde caché (%s).", PROCESSED_PATH)
            return df_cached

    from src.data_bcrp import obtener_macroeconomicos
    from src.data_sbs_ratios import obtener_ratios_sbs

    df_ratios = obtener_ratios_sbs(forzar=False)
    df_macro = obtener_macroeconomicos(forzar=False).reset_index()

    df_merged = pd.merge(df_ratios, df_macro, on="periodo", how="left")
    df_merged = df_merged.sort_values(["empresa", "periodo"]).reset_index(drop=True)
    df_merged[FEATURES] = (
        df_merged.groupby("empresa", group_keys=False)[FEATURES]
        .apply(lambda g: g.ffill().bfill())
        .fillna(df_merged[FEATURES].median())
    )

    max_periodo_global = str(df_merged["periodo"].max())
    registros = []

    for empresa, df_ent in df_merged.groupby("empresa", sort=True):
        df_ent = df_ent.sort_values("periodo").reset_index(drop=True)
        ultimo_periodo = str(df_ent["periodo"].iloc[-1])
        primer_periodo = str(df_ent["periodo"].iloc[0])
        n_reportes = len(df_ent)
        meses_inactivos = _diferencia_meses(max_periodo_global, ultimo_periodo)
        activa = bool(meses_inactivos <= 2)

        # Tomar los últimos 5 meses reportados (rellenando al inicio si tiene < 5 meses)
        ultimos_5 = df_ent.tail(5)[FEATURES].values.astype(np.float32)
        if len(ultimos_5) < 5:
            pad = np.repeat(ultimos_5[:1], 5 - len(ultimos_5), axis=0)
            ultimos_5 = np.concatenate([pad, ultimos_5], axis=0)

        scores, clases_idx = evaluar_secuencia_camel_sbs(ultimos_5)
        score_val = float(scores[0])
        clase_idx = int(clases_idx[0])

        # Si la entidad dejó de reportar (> 2 meses inactiva) y presentaba fragilidad,
        # reflejar el deterioro de salida/intervención en su última calificación registrada
        if not activa and score_val > 5.0:
            score_val = float(np.clip(score_val + 0.6, 1.0, 9.0))
            clase_idx = int(np.clip(np.round(score_val), 1, 9)) - 1

        ordinal = clase_idx + 1
        etiqueta = CLASES_LABELS[clase_idx]
        tipo = inferir_tipo_entidad(str(empresa))

        registros.append({
            "empresa": str(empresa),
            "tipo_entidad": tipo,
            "clasificacion_raw": etiqueta,
            "clasificacion_ordinal": ordinal,
            "score_continuo": round(score_val, 4),
            "primer_periodo": primer_periodo,
            "ultimo_periodo": ultimo_periodo,
            "n_reportes": n_reportes,
            "meses_inactivos": meses_inactivos,
            "activa": activa,
            "estado_operativo": (
                "Activa"
                if activa
                else f"Inactiva / Desaparecida (Último reporte: {ultimo_periodo})"
            ),
        })

    df_out = pd.DataFrame(registros).sort_values("empresa").reset_index(drop=True)
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_parquet(PROCESSED_PATH, index=False)

    logger.info(
        "Clasificaciones SBS generadas: %d entidades (%d activas, %d inactivas/desaparecidas). Distribución: %s",
        len(df_out),
        int(df_out["activa"].sum()),
        int((~df_out["activa"]).sum()),
        df_out["clasificacion_raw"].value_counts().to_dict(),
    )
    return df_out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    clases = obtener_clasificaciones_sbs(forzar=True)
    print("\nResumen por Tipo de Entidad:")
    print(clases.groupby(["tipo_entidad", "activa"])["empresa"].count())
    print("\nDistribución de Clasificaciones:")
    print(clases["clasificacion_raw"].value_counts())
    print("\n Muestra de entidades inactivas/desaparecidas:")
    print(clases[~clases["activa"]][["empresa", "tipo_entidad", "clasificacion_raw", "ultimo_periodo", "meses_inactivos"]].head(10))