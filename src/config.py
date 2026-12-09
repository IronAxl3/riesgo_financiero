"""
config.py
Fuente única de configuración, rutas y constantes del proyecto de Riesgo Financiero.
"""

import re
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

RAW_ESF_PATH = DATA_RAW_DIR / "dataset_sf_esf.csv"
RAW_ER_PATH = DATA_RAW_DIR / "dataset_sf_er.csv"

RATIOS_PATH = DATA_PROCESSED_DIR / "sbs_ratios.parquet"
CLASIFICACIONES_PATH = DATA_PROCESSED_DIR / "sbs_clasificaciones.parquet"
BCRP_MACRO_PATH = DATA_PROCESSED_DIR / "bcrp_macro.parquet"
DATASET_PATH = DATA_PROCESSED_DIR / "dataset_lstm.parquet"
HISTORIA_PATH = DATA_PROCESSED_DIR / "historia_entidades.parquet"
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

SCALER_PATH = MODELS_DIR / "scaler.joblib"
MODEL_LSTM_PATH = MODELS_DIR / "modelo_riesgo_lstm.keras"
MODEL_GRU_PATH = MODELS_DIR / "modelo_riesgo_gru.keras"
MODEL_CNN_PATH = MODELS_DIR / "modelo_riesgo_cnn1d.keras"
MODEL_MLP_PATH = MODELS_DIR / "modelo_riesgo_mlp.keras"
METRICS_PATH = MODELS_DIR / "metricas_modelos.json"

MAPEO_ORDINAL: dict[str, int] = {
    "A+": 1, "A": 2, "A-": 3,
    "B+": 4, "B": 5, "B-": 6,
    "C+": 7, "C": 8, "C-": 9,
}
MAPEO_ORDINAL_COMPLETO: dict[str, int] = {
    "A+": 1, "A": 2, "A-": 3,
    "B+": 4, "B": 5, "B-": 6,
    "C+": 7, "C": 8, "C-": 9,
    "D": 10, "E": 11,
}
CLASES_LABELS: list[str] = list(MAPEO_ORDINAL.keys())
N_CLASES: int = len(CLASES_LABELS)

FEATURES_MICRO: list[str] = [
    "morosidad",
    "liquidez_mn",
    "liquidez_me",
    "solvencia",
    "roe",
    "roa",
]
FEATURES_MACRO: list[str] = [
    "pbi_real",
    "inflacion_ipc",
    "tipo_cambio",
]
FEATURES: list[str] = FEATURES_MICRO + FEATURES_MACRO
N_FEATURES: int = len(FEATURES)
N_TIMESTEPS: int = 5

TARGET_CLASE: str = "clasificacion_ordinal"
TARGET_CONT: str = "score_continuo"

COLORES_CLASE: dict[str, str] = {
    "A+": "#1a9850", "A": "#66bd63", "A-": "#a6d96a",
    "B+": "#fdae61", "B": "#f46d43", "B-": "#d73027",
    "C+": "#a50026", "C": "#7a0026", "C-": "#4d0020",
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


def inferir_tipo_entidad(empresa: str) -> str:
    """Infiere el subsistema financiero peruano a partir del nombre de la entidad."""
    emp = str(empresa).strip().upper()
    for patron, tipo in _PATRONES_TIPO_ENTIDAD:
        if re.search(patron, emp):
            return tipo
    raise ValueError(f"No se pudo inferir el tipo de entidad para: {empresa!r}")
