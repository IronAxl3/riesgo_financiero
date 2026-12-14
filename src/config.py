"""
config.py
Fuente única de configuración, rutas y constantes del proyecto de Riesgo Financiero.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

RAW_ESF_PATH = DATA_RAW_DIR / "dataset_sf_esf.csv"
RAW_ER_PATH = DATA_RAW_DIR / "dataset_sf_er.csv"

BCRP_MACRO_PATH = DATA_PROCESSED_DIR / "bcrp_macro.parquet"
FINANCIALS_CLEAN_PATH = DATA_PROCESSED_DIR / "sbs_financials_clean.parquet"
CLASIF_RAW_PATH = DATA_PROCESSED_DIR / "sbs_clasificaciones_raw.parquet"
TARGET_CLEAN_PATH = DATA_PROCESSED_DIR / "sbs_target_clean.parquet"
SBS_ANUAL_INDICADORES_PATH = DATA_PROCESSED_DIR / "sbs_anual_indicadores.parquet"
FEATURES_PANEL_SEMESTRAL_PATH = DATA_PROCESSED_DIR / "features_panel_semestral.parquet"
X_SEQ_FEATURES_RAW_PATH = DATA_PROCESSED_DIR / "X_seq_features_raw.npy"
PANEL_MODEL_PATH = DATA_PROCESSED_DIR / "panel_model.parquet"
X_SEQ_RAW_PATH = DATA_PROCESSED_DIR / "X_seq_raw.npy"
FEATURE_GROUPS_PATH = DATA_PROCESSED_DIR / "feature_groups.json"
MAPEO_CLASES_TARGET_PATH = REPORTS_DIR / "mapeo_clases_target.json"

MAPEO_ORDINAL_COMPLETO: dict[str, int] = {
    "A+": 1, "A": 2, "A-": 3,
    "B+": 4, "B": 5, "B-": 6,
    "C+": 7, "C": 8, "C-": 9,
    "D": 10, "E": 11,
}

COLORES_CLASE: dict[str, str] = {
    "A+/A": "#1a9850",
    "A-": "#66bd63",
    "B+": "#a6d96a",
    "B": "#fdae61",
    "B-": "#f46d43",
    "C+/C/C-/D/E": "#d73027",
}

_MESES_MAP: dict[str, int] = {
    "Ene": 1, "Feb": 2, "Mar": 3, "Abr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Ago": 8, "Set": 9, "Sep": 9, "Oct": 10, "Nov": 11, "Dic": 12,
}

_PATRONES_TIPO_ENTIDAD = [
    (r"\bCMAC\b|\bCMCP\b|CAJA MUN|CAJA METROPOLITANA", "Caja Municipal"),
    (r"\bCRAC\b|CAJA RUR|CAJA CAT|\bINCASA\b", "Caja Rural"),
    (r"\bEDPYME\b|^EC\s|EMPRESA DE CREDITOS", "Edpyme / Emp. Crédito"),
    (r"LEASING|FACTORING|FIDU|CORFID", "Especializada (Leasing/Factoring)"),
    (r"ADMINISTRADORA HIPOTECARIA|\bEAH\b", "Administradora Hipotecaria"),
    (
        r"^\s*(?:BANCO|B\.|BCO\.?\b)|(?<!FINANCIERA\s)\bBANK\b|\bBANCOM\b|\bBCI\b|CITIBANK|INTERBANK|SCOTIABANK|MIBANCO|MORGAN|AGROBANCO|COFIDE|MIVIVIENDA|\bNACION\b|ALFIN BANCO|COMPARTAMOS BANCO",
        "Banco",
    ),
    (r"FINANCIER|MITSUI AUTO|\bSURGIR\b", "Financiera"),
]


def formatear_periodo(p: object) -> str | float:
    """Convierte 'Jul-2010' o '2010-7' al estándar ISO ordenable 'YYYY-MM' ('2010-07')."""
    if pd.isna(p):
        return np.nan
    s = str(p).strip()
    try:
        partes = s.replace(".", "-").split("-")
        if len(partes) != 2:
            return np.nan
        p0, p1 = partes[0].strip(), partes[1].strip()
        if p0.isdigit() and len(p0) == 4:
            anio = int(p0)
            mes = int(p1) if p1.isdigit() else _MESES_MAP.get(p1[:3].capitalize(), 0)
        else:
            mes = _MESES_MAP.get(p0[:3].capitalize(), 0)
            anio = int(p1)
        if 1990 <= anio <= 2100 and 1 <= mes <= 12:
            return f"{anio:04d}-{mes:02d}"
    except (ValueError, TypeError, AttributeError):
        return np.nan
    return np.nan


def inferir_tipo_entidad(empresa: str) -> str:
    """Infiere el subsistema financiero peruano a partir del nombre de la entidad."""
    emp = str(empresa).strip().upper()
    for patron, tipo in _PATRONES_TIPO_ENTIDAD:
        if re.search(patron, emp):
            return tipo
    raise ValueError(f"No se pudo inferir el tipo de entidad para: {empresa!r}")
