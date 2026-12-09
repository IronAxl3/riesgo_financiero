"""
base.py
Contrato común para entrenamiento, predicción OOF, alineación de probabilidades
multiclase y balanceo por pesos de muestra para las 4 familias de modelos.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight

from src.config import MODELS_DIR, REPORTS_DIR

OOF_DIR = REPORTS_DIR / "oof"
FIGURES_DIR = REPORTS_DIR / "figures"

COLS_OOF_BASE = [
    "fold",
    "periodo_target",
    "entity_id",
    "nombre_canonico",
    "tipo_entidad",
    "y_true",
    "y_pred",
    "y_score_continuo",
]


@dataclass
class ResultadoModelo:
    """Salida estandarizada de cada familia de modelo sobre un esquema y régimen."""

    nombre_modelo: str
    familia: str
    esquema: str
    regimen: str
    df_oof: pd.DataFrame
    feature_importance: pd.DataFrame
    artefacto_path: Path | None = None
    mejores_hiperparametros: list[dict[str, Any]] | None = None


def calcular_sample_weights_balanceados(y: np.ndarray) -> np.ndarray:
    """Pesos de muestra inversamente proporcionales a la frecuencia de cada clase en `y`."""
    y_arr = np.asarray(y, dtype=int)
    if len(np.unique(y_arr)) < 2:
        return np.ones(len(y_arr), dtype=np.float64)
    return compute_sample_weight(class_weight="balanced", y=y_arr).astype(np.float64)


def alinear_probabilidades(
    probs_parciales: np.ndarray,
    clases_modelo: np.ndarray,
    n_clases: int,
) -> np.ndarray:
    """
    Proyecta una matriz de probabilidades `(N, len(clases_modelo))` al espacio completo
    `(N, n_clases)` cuando alguna clase minoritaria estuvo ausente en el fold de train.
    """
    probs_in = np.asarray(probs_parciales, dtype=np.float64)
    n_muestras = probs_in.shape[0]
    probs_full = np.zeros((n_muestras, n_clases), dtype=np.float64)

    for col_src, clase_id in enumerate(np.asarray(clases_modelo, dtype=int)):
        if 0 <= clase_id < n_clases:
            probs_full[:, clase_id] = probs_in[:, col_src]

    probs_full = np.clip(probs_full, 0.0, 1.0)
    sumas = probs_full.sum(axis=1, keepdims=True)
    # Si alguna fila sumara 0 por redondeo extremo, distribución uniforme sobre clases presentes
    ceros = (sumas[:, 0] <= 0.0)
    if np.any(ceros):
        probs_full[ceros, :] = 1.0 / float(n_clases)
        sumas = probs_full.sum(axis=1, keepdims=True)
    return probs_full / sumas


def construir_df_oof(
    fold_id: int,
    df_test_meta: pd.DataFrame,
    y_true: np.ndarray,
    probs: np.ndarray,
    n_clases: int,
    y_prev_model: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Construye el DataFrame OOF con el esquema estandarizado obligatorio:
    fold, periodo_target, entity_id, nombre_canonico, tipo_entidad,
    y_true, y_pred, y_score_continuo, proba_c0..proba_c{K-1} (+ y_prev_model opcional).
    """
    probs_arr = np.asarray(probs, dtype=np.float64)
    assert probs_arr.shape == (len(df_test_meta), n_clases), (
        f"Forma inválida de probs: {probs_arr.shape} vs esperado {(len(df_test_meta), n_clases)}"
    )

    y_pred = np.argmax(probs_arr, axis=1).astype(int)
    escala = np.arange(n_clases, dtype=np.float64)
    y_score = (probs_arr @ escala).astype(np.float64)

    tipo_col = (
        df_test_meta["tipo_entidad_vigente"].astype(str).to_numpy()
        if "tipo_entidad_vigente" in df_test_meta.columns
        else df_test_meta["tipo_entidad"].astype(str).to_numpy()
    )

    datos: dict[str, Any] = {
        "fold": np.full(len(df_test_meta), int(fold_id), dtype=int),
        "periodo_target": df_test_meta["periodo_target"].astype(str).to_numpy(),
        "entity_id": df_test_meta["entity_id"].astype(str).to_numpy(),
        "nombre_canonico": df_test_meta["nombre_canonico"].astype(str).to_numpy(),
        "tipo_entidad": tipo_col,
        "y_true": np.asarray(y_true, dtype=int),
        "y_pred": y_pred,
        "y_score_continuo": np.round(y_score, 6),
    }
    if y_prev_model is not None:
        datos["y_prev_model"] = np.asarray(y_prev_model, dtype=float)

    for c in range(n_clases):
        datos[f"proba_c{c}"] = probs_arr[:, c]

    return pd.DataFrame(datos)


def guardar_oof(df_oof: pd.DataFrame, nombre_modelo: str, esquema: str, regimen: str, oof_dir: Path = OOF_DIR) -> Path:
    """Guarda las predicciones OOF de un modelo/esquema/régimen en `reports/oof/`."""
    oof_dir.mkdir(parents=True, exist_ok=True)
    slug = nombre_modelo.lower().replace(" ", "_")
    ruta = oof_dir / f"oof_{slug}_{esquema}_{regimen}.parquet"
    df_oof.to_parquet(ruta, index=False)
    return ruta


def asegurar_dirs_modelos(models_dir: Path = MODELS_DIR, oof_dir: Path = OOF_DIR, figures_dir: Path = FIGURES_DIR) -> None:
    models_dir.mkdir(parents=True, exist_ok=True)
    oof_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
