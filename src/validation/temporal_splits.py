"""
temporal_splits.py
Esquemas oficiales de validación temporal para datos de panel (`Expanding Window`
y `Rolling Window`) y preprocesamiento estricto por fold sin fuga de datos.

Garantías:
- En todos los folds: `max(periodo_train) < min(periodo_test)`.
- Cuando se habilita validación interna (`con_validacion_interna=True`):
  `max(periodo_train) < min(periodo_val) <= max(periodo_val) < min(periodo_test)`.
- `fit_transform_fold` (2D) y `fit_transform_fold_3d` (3D) ajustan `SimpleImputer(median)`
  y `StandardScaler()` EXCLUSIVAMENTE sobre `X_train` del fold.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from src.config import FEATURES_PANEL_SEMESTRAL_PATH, PANEL_MODEL_PATH

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TemporalFold:
    """Representa una partición temporal estrictamente ordenada hacia adelante."""

    fold_id: int
    esquema: str
    train_periodos: list[str]
    val_periodos: list[str]
    test_periodos: list[str]
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray


def _resolver_indices_test(
    periodos_ordenados: list[str],
    n_test_periodos: int,
    min_historia_previa: int,
) -> list[int]:
    """Determina los índices de los últimos `n_test_periodos` cortes futuros evaluables."""
    n_total = len(periodos_ordenados)
    disponibles_test = n_total - min_historia_previa
    if disponibles_test < 1:
        raise ValueError(
            f"Insuficientes periodos ({n_total}) para historia previa mínima={min_historia_previa}."
        )
    k_eval = min(n_test_periodos, disponibles_test)
    inicio_test = n_total - k_eval
    return list(range(inicio_test, n_total))


def generar_splits_expanding(
    df: pd.DataFrame,
    col_periodo: str = "periodo_target",
    n_test_periodos: int = 8,
    min_train_periodos: int = 6,
    con_validacion_interna: bool = True,
    desde_periodo: str | None = None,
) -> list[TemporalFold]:
    """
    Esquema principal Expanding Window: entrena desde el primer corte disponible
    hasta `t_k` y evalúa out-of-time en `t_{k+1}`, avanzando semestre a semestre.
    """
    serie_p = df[col_periodo].astype(str)
    periodos = sorted(serie_p.unique().tolist())
    if desde_periodo is not None:
        periodos = [p for p in periodos if p >= desde_periodo]

    min_prev = min_train_periodos + (1 if con_validacion_interna else 0)
    indices_test = _resolver_indices_test(periodos, n_test_periodos=n_test_periodos, min_historia_previa=min_prev)

    folds: list[TemporalFold] = []
    for fold_num, idx_t in enumerate(indices_test, start=1):
        if con_validacion_interna:
            p_train = periodos[: idx_t - 1]
            p_val = [periodos[idx_t - 1]]
        else:
            p_train = periodos[:idx_t]
            p_val = []
        p_test = [periodos[idx_t]]

        assert max(p_train) < min(p_test), "Fuga temporal detectada en Expanding Window."
        if p_val:
            assert max(p_train) < min(p_val) <= max(p_val) < min(p_test)

        train_idx = np.flatnonzero(serie_p.isin(p_train).to_numpy())
        val_idx = np.flatnonzero(serie_p.isin(p_val).to_numpy()) if p_val else np.array([], dtype=int)
        test_idx = np.flatnonzero(serie_p.isin(p_test).to_numpy())

        folds.append(
            TemporalFold(
                fold_id=fold_num,
                esquema="expanding",
                train_periodos=p_train,
                val_periodos=p_val,
                test_periodos=p_test,
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
            )
        )
    return folds


def generar_splits_rolling(
    df: pd.DataFrame,
    col_periodo: str = "periodo_target",
    ventana_train_semestres: int = 10,
    n_test_periodos: int = 8,
    con_validacion_interna: bool = True,
    desde_periodo: str | None = None,
) -> list[TemporalFold]:
    """
    Esquema comparativo Rolling Window: usa una ventana móvil fija de los últimos
    `ventana_train_semestres` semestres (por defecto 10 semestres = 5 años) sobre
    exactamente los mismos cortes futuros de test del Expanding Window.
    """
    serie_p = df[col_periodo].astype(str)
    periodos = sorted(serie_p.unique().tolist())
    if desde_periodo is not None:
        periodos = [p for p in periodos if p >= desde_periodo]

    min_prev = max(ventana_train_semestres, 2 if con_validacion_interna else 1)
    indices_test = _resolver_indices_test(periodos, n_test_periodos=n_test_periodos, min_historia_previa=min_prev)

    folds: list[TemporalFold] = []
    for fold_num, idx_t in enumerate(indices_test, start=1):
        inicio_vent = max(0, idx_t - ventana_train_semestres)
        ventana = periodos[inicio_vent:idx_t]
        if con_validacion_interna:
            p_train = ventana[:-1]
            p_val = [ventana[-1]]
        else:
            p_train = ventana
            p_val = []
        p_test = [periodos[idx_t]]

        assert max(p_train) < min(p_test), "Fuga temporal detectada en Rolling Window."
        if p_val:
            assert max(p_train) < min(p_val) <= max(p_val) < min(p_test)

        train_idx = np.flatnonzero(serie_p.isin(p_train).to_numpy())
        val_idx = np.flatnonzero(serie_p.isin(p_val).to_numpy()) if p_val else np.array([], dtype=int)
        test_idx = np.flatnonzero(serie_p.isin(p_test).to_numpy())

        folds.append(
            TemporalFold(
                fold_id=fold_num,
                esquema="rolling",
                train_periodos=p_train,
                val_periodos=p_val,
                test_periodos=p_test,
                train_idx=train_idx,
                val_idx=val_idx,
                test_idx=test_idx,
            )
        )
    return folds


def resumir_folds(folds: list[TemporalFold]) -> pd.DataFrame:
    """Retorna un DataFrame resumen auditable de los periodos y tamaños por fold."""
    filas = []
    for f in folds:
        filas.append({
            "fold_id": f.fold_id,
            "esquema": f.esquema,
            "train_inicio": f.train_periodos[0],
            "train_fin": f.train_periodos[-1],
            "n_sem_train": len(f.train_periodos),
            "val_periodo": f.val_periodos[0] if f.val_periodos else "-",
            "test_periodo": f.test_periodos[0],
            "n_train": int(len(f.train_idx)),
            "n_val": int(len(f.val_idx)),
            "n_test": int(len(f.test_idx)),
        })
    return pd.DataFrame(filas)


def separar_validacion_interna_temporal(
    periodos_train: pd.Series | np.ndarray,
    n_val_semestres: int = 2,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """
    Divide un conjunto de entrenamiento en `(inner_train_pos, inner_val_pos)` reservando
    estrictamente los últimos `n_val_semestres` cortes cronológicos como validación interna
    para tuning y early stopping (garantizando `max(inner_train) < min(inner_val)`).
    """
    p_arr = np.asarray(periodos_train, dtype=str)
    unicos = sorted(set(p_arr.tolist()))
    if len(unicos) < 2:
        raise ValueError(f"Se requieren al menos 2 periodos para validación interna; hay {len(unicos)}.")

    n_val = min(n_val_semestres, len(unicos) - 1)
    p_val = unicos[-n_val:]
    p_tr = unicos[:-n_val]
    assert max(p_tr) < min(p_val), "Fuga temporal en separación de validación interna."

    inner_train_pos = np.flatnonzero(np.isin(p_arr, p_tr))
    inner_val_pos = np.flatnonzero(np.isin(p_arr, p_val))
    return inner_train_pos, inner_val_pos, p_tr, p_val


def fit_transform_fold(
    X_train: np.ndarray | pd.DataFrame,
    X_val: np.ndarray | pd.DataFrame | None = None,
    X_test: np.ndarray | pd.DataFrame | None = None,
) -> dict[str, Any]:
    """
    Ajusta `SimpleImputer(strategy='median')` y `StandardScaler()` EXCLUSIVAMENTE sobre
    `X_train` y aplica la transformación a `X_val` y `X_test` sin tocar sus estadísticas.
    """
    X_tr_arr = np.asarray(X_train, dtype=np.float64)
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()

    X_tr_imp = imputer.fit_transform(X_tr_arr)
    X_tr_sc = scaler.fit_transform(X_tr_imp).astype(np.float32)

    X_va_sc: np.ndarray | None = None
    if X_val is not None and len(X_val) > 0:
        X_va_arr = np.asarray(X_val, dtype=np.float64)
        X_va_sc = scaler.transform(imputer.transform(X_va_arr)).astype(np.float32)

    X_te_sc: np.ndarray | None = None
    if X_test is not None and len(X_test) > 0:
        X_te_arr = np.asarray(X_test, dtype=np.float64)
        X_te_sc = scaler.transform(imputer.transform(X_te_arr)).astype(np.float32)

    return {
        "X_train": X_tr_sc,
        "X_val": X_va_sc,
        "X_test": X_te_sc,
        "imputer": imputer,
        "scaler": scaler,
    }


def fit_transform_fold_3d(
    X_seq_train: np.ndarray,
    X_seq_val: np.ndarray | None = None,
    X_seq_test: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Equivalente 3D para tensores secuenciales `(N, T, F)`: ajusta `SimpleImputer(median)`
    y `StandardScaler()` únicamente sobre los pasos de `X_seq_train` y transforma val/test.
    """
    X_tr = np.asarray(X_seq_train, dtype=np.float64)
    n_tr, t_steps, n_feat = X_tr.shape

    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    scaler = StandardScaler()

    X_tr_2d = scaler.fit_transform(imputer.fit_transform(X_tr.reshape(n_tr * t_steps, n_feat)))
    X_tr_sc = X_tr_2d.reshape(n_tr, t_steps, n_feat).astype(np.float32)

    X_va_sc: np.ndarray | None = None
    if X_seq_val is not None and len(X_seq_val) > 0:
        X_va = np.asarray(X_seq_val, dtype=np.float64)
        n_va = X_va.shape[0]
        X_va_sc = scaler.transform(
            imputer.transform(X_va.reshape(n_va * t_steps, n_feat))
        ).reshape(n_va, t_steps, n_feat).astype(np.float32)

    X_te_sc: np.ndarray | None = None
    if X_seq_test is not None and len(X_seq_test) > 0:
        X_te = np.asarray(X_seq_test, dtype=np.float64)
        n_te = X_te.shape[0]
        X_te_sc = scaler.transform(
            imputer.transform(X_te.reshape(n_te * t_steps, n_feat))
        ).reshape(n_te, t_steps, n_feat).astype(np.float32)

    return {
        "X_train": X_tr_sc,
        "X_val": X_va_sc,
        "X_test": X_te_sc,
        "imputer": imputer,
        "scaler": scaler,
    }


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    ruta = PANEL_MODEL_PATH if PANEL_MODEL_PATH.exists() else FEATURES_PANEL_SEMESTRAL_PATH
    if not ruta.exists():
        raise FileNotFoundError(
            f"No existe {PANEL_MODEL_PATH} ni {FEATURES_PANEL_SEMESTRAL_PATH}. "
            "Ejecuta primero `python -m src.features.build_panel`."
        )
    df = pd.read_parquet(ruta)
    # Limitar a cortes hasta 2025-09 si usamos features_panel_semestral (2026-03 es corte futuro aún en curso)
    df_eval = df[df["periodo_target"] <= "2025-09"].reset_index(drop=True) if ruta == FEATURES_PANEL_SEMESTRAL_PATH else df

    folds_exp = generar_splits_expanding(df_eval, n_test_periodos=8, con_validacion_interna=True)
    folds_rol = generar_splits_rolling(df_eval, ventana_train_semestres=10, n_test_periodos=8, con_validacion_interna=True)

    print(f"Fuente de calendario: {ruta.name} ({len(df_eval)} filas, {df_eval['periodo_target'].nunique()} cortes semestrales)")
    print("\n=== EXPANDING WINDOW ===")
    print(resumir_folds(folds_exp).to_string(index=False))
    print("\n=== ROLLING WINDOW (ventana fija 10 semestres = 5 años) ===")
    print(resumir_folds(folds_rol).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
