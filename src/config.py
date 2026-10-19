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

RAW_ESF_PATH = DATA_RAW_DIR / "dataset_sf_esf.csv"
RAW_ER_PATH = DATA_RAW_DIR / "dataset_sf_er.csv"

RATIOS_PATH = DATA_PROCESSED_DIR / "sbs_ratios.parquet"
CLASIFICACIONES_PATH = DATA_PROCESSED_DIR / "sbs_clasificaciones.parquet"
BCRP_MACRO_PATH = DATA_PROCESSED_DIR / "bcrp_macro.parquet"
DATASET_PATH = DATA_PROCESSED_DIR / "dataset_lstm.parquet"
HISTORIA_PATH = DATA_PROCESSED_DIR / "historia_entidades.parquet"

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
    (r"\bCMAC\b|\bCMCP\b|CAJA MUN", "Caja Municipal"),
    (r"\bCRAC\b|CAJA RUR|CAJA CAT|\bINCASA\b", "Caja Rural"),
    (r"\bEDPYME\b|^EC\s", "Edpyme / Emp. Crédito"),
    (r"FINANCIER|MITSUI AUTO|ADMINISTRADORA HIPOTECARIA|\bEAH\b", "Financiera"),
    (r"LEASING|FACTORING|FIDU|CORFID", "Especializada (Leasing/Factoring)"),
    (r"BANCO|\bBCO\b|\bBANK\b|\bBCI\b|CITIBANK|INTERBANK|SCOTIABANK|MIBANCO|MORGAN|AGROBANCO|COFIDE|MIVIVIENDA|\bNACION\b", "Banco"),
]


def inferir_tipo_entidad(empresa: str) -> str:
    """Infiere el subsistema financiero peruano a partir del nombre de la entidad."""
    emp = str(empresa).strip().upper()
    for patron, tipo in _PATRONES_TIPO_ENTIDAD:
        if re.search(patron, emp):
            return tipo
    return "Financiera"
