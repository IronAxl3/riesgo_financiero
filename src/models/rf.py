"""
rf.py
Modelo 2 — Random Forest regularizado para datos de panel financiero.

Usa `class_weight='balanced_subsample'`, tuning ligero de `(max_depth, min_samples_leaf)`
estrictamente en validación interna temporal (últimos 2 semestres del train fold),
e importancia de variables por Gini + Permutation Importance en validación interna.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score

from src.config import MODELS_DIR
from src.models.base import (
    OOF_DIR,
    ResultadoModelo,
    alinear_probabilidades,
    construir_df_oof,
    guardar_oof,
)
from src.validation.temporal_splits import (
    TemporalFold,
    fit_transform_fold,
    separar_validacion_interna_temporal,
)

logger = logging.getLogger(__name__)

GRILLA_RF_DEFAULT: tuple[tuple[int, int], ...] = (
    (8, 3),
    (10, 2),
    (12, 2),
    (14, 1),
)


def aplicar_temperatura_probabilidades(probs: np.ndarray, temperatura: float) -> np.ndarray:
    """Aplica Temperature Scaling `softmax(log(p) / T)` preservando `argmax` y suma == 1."""
    t_val = max(float(temperatura), 1e-4)
    p_clip = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0)
    z = np.log(p_clip) / t_val
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)
    sumas = exp_z.sum(axis=1, keepdims=True)
    return exp_z / np.where(sumas > 0.0, sumas, 1.0)


def calibrar_temperatura_temporal(
    probs_val: np.ndarray,
    y_val: np.ndarray,
    bounds: tuple[float, float] = (0.15, 2.0),
) -> float:
    """Optimiza `T` sobre validación interna temporal minimizando log-loss multiclase."""
    y_arr = np.asarray(y_val, dtype=int)
    if len(y_arr) < 2:
        return 1.0
    p_clip = np.clip(np.asarray(probs_val, dtype=np.float64), 1e-6, 1.0)
    log_p = np.log(p_clip)
    idx_rows = np.arange(len(y_arr))

    def _nll(temp: float) -> float:
        z = log_p / temp
        z = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z)
        q = exp_z / exp_z.sum(axis=1, keepdims=True)
        return -float(np.mean(np.log(np.clip(q[idx_rows, y_arr], 1e-9, 1.0))))

    res = minimize_scalar(_nll, bounds=bounds, method="bounded")
    return float(res.x) if res.success else 1.0


class TemperatureScaledClassifier:
    """Wrapper calibrado por temperatura que preserva la interfaz de `RandomForestClassifier`."""

    def __init__(self, estimator: Any, n_clases: int, temperatura: float = 1.0) -> None:
        self.estimator = estimator
        self.n_clases = int(n_clases)
        self.temperatura = float(temperatura)
        self.classes_ = np.arange(self.n_clases, dtype=int)

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.estimator.feature_importances_

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs_raw = alinear_probabilidades(
            self.estimator.predict_proba(X),
            self.estimator.classes_,
            self.n_clases,
        )
        return aplicar_temperatura_probabilidades(probs_raw, self.temperatura)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1).astype(int)


def entrenar_random_forest(
    df_panel: pd.DataFrame,
    feature_cols: list[str],
    folds: list[TemporalFold],
    n_clases: int,
    esquema: str,
    regimen: str,
    n_estimators: int = 300,
    grilla_params: tuple[tuple[int, int], ...] = GRILLA_RF_DEFAULT,
    n_val_semestres: int = 2,
    random_state: int = 42,
    guardar_artefactos: bool = True,
    models_dir: Path = MODELS_DIR,
    oof_dir: Path = OOF_DIR,
) -> ResultadoModelo:
    """Entrena y evalúa OOF `RandomForest` bajo el esquema temporal dado."""
    X_all = df_panel[feature_cols].to_numpy(dtype=np.float64)
    y_all = df_panel["target_model"].to_numpy(dtype=int)
    y_prev_all = df_panel["y_prev_model"].to_numpy(dtype=float) if "y_prev_model" in df_panel.columns else None

    oofs: list[pd.DataFrame] = []
    mejores_params: list[dict[str, Any]] = []

    for fold in folds:
        tr_idx = np.concatenate([fold.train_idx, fold.val_idx]) if len(fold.val_idx) > 0 else fold.train_idx
        te_idx = fold.test_idx

        periodos_tr = df_panel.iloc[tr_idx]["periodo_target"].to_numpy()
        in_tr_pos, in_va_pos, _, _ = separar_validacion_interna_temporal(periodos_tr, n_val_semestres=n_val_semestres)
        in_tr_idx = tr_idx[in_tr_pos]
        in_va_idx = tr_idx[in_va_pos]

        prep_in = fit_transform_fold(X_all[in_tr_idx], X_all[in_va_idx])
        mejor_cfg = grilla_params[0]
        mejor_f1 = -1.0
        mejor_probs_va: np.ndarray | None = None
        for max_d, min_leaf in grilla_params:
            rf = RandomForestClassifier(
                n_estimators=min(n_estimators, 200),
                max_depth=max_d,
                min_samples_leaf=min_leaf,
                max_features="sqrt",
                class_weight="balanced_subsample",
                n_jobs=1,
                random_state=random_state,
            )
            rf.fit(prep_in["X_train"], y_all[in_tr_idx])
            probs_va = alinear_probabilidades(rf.predict_proba(prep_in["X_val"]), rf.classes_, n_clases)
            f1_va = float(f1_score(y_all[in_va_idx], np.argmax(probs_va, axis=1), average="macro", zero_division=0))
            if f1_va > mejor_f1:
                mejor_f1 = f1_va
                mejor_cfg = (max_d, min_leaf)
                mejor_probs_va = probs_va

        temp_fold = (
            calibrar_temperatura_temporal(mejor_probs_va, y_all[in_va_idx])
            if mejor_probs_va is not None
            else 1.0
        )
        mejores_params.append({
            "fold": fold.fold_id,
            "max_depth": mejor_cfg[0],
            "min_samples_leaf": mejor_cfg[1],
            "temperatura_T": round(temp_fold, 4),
        })

        # Reentrenar en todo el pasado del fold (< test_periodo), calibrar y predecir test
        prep_fold = fit_transform_fold(X_all[tr_idx], X_test=X_all[te_idx])
        rf_fold = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=mejor_cfg[0],
            min_samples_leaf=mejor_cfg[1],
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=random_state,
        )
        rf_fold.fit(prep_fold["X_train"], y_all[tr_idx])
        cal_fold = TemperatureScaledClassifier(rf_fold, n_clases=n_clases, temperatura=temp_fold)
        probs_te = cal_fold.predict_proba(prep_fold["X_test"])

        y_prev_te = y_prev_all[te_idx] if y_prev_all is not None else None
        oofs.append(construir_df_oof(fold.fold_id, df_panel.iloc[te_idx], y_all[te_idx], probs_te, n_clases, y_prev_te))

    df_oof = pd.concat(oofs, ignore_index=True)

    # Selección de hiperparámetro modal para el modelo final + Permutation Importance en validación interna
    cfg_final = pd.Series([(p["max_depth"], p["min_samples_leaf"]) for p in mejores_params]).mode().iloc[0]
    in_tr_f, in_va_f, _, _ = separar_validacion_interna_temporal(df_panel["periodo_target"].to_numpy(), n_val_semestres=n_val_semestres)
    prep_perm = fit_transform_fold(X_all[in_tr_f], X_all[in_va_f])
    rf_perm = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=int(cfg_final[0]),
        min_samples_leaf=int(cfg_final[1]),
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=1,
        random_state=random_state,
    )
    rf_perm.fit(prep_perm["X_train"], y_all[in_tr_f])
    perm = permutation_importance(
        rf_perm,
        prep_perm["X_val"],
        y_all[in_va_f],
        scoring="f1_macro",
        n_repeats=5,
        random_state=random_state,
        n_jobs=1,
    )

    # Modelo final calibrado sobre toda la historia disponible
    probs_va_perm = alinear_probabilidades(rf_perm.predict_proba(prep_perm["X_val"]), rf_perm.classes_, n_clases)
    temp_final = calibrar_temperatura_temporal(probs_va_perm, y_all[in_va_f])

    prep_full = fit_transform_fold(X_all)
    rf_final = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=int(cfg_final[0]),
        min_samples_leaf=int(cfg_final[1]),
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=1,
        random_state=random_state,
    )
    rf_final.fit(prep_full["X_train"], y_all)
    rf_cal_final = TemperatureScaledClassifier(rf_final, n_clases=n_clases, temperatura=temp_final)

    imp_df = pd.concat(
        [
            pd.DataFrame({
                "modelo": "RandomForest",
                "esquema": esquema,
                "regimen": regimen,
                "metodo": "gini_importance",
                "feature": feature_cols,
                "importancia": rf_cal_final.feature_importances_,
            }),
            pd.DataFrame({
                "modelo": "RandomForest",
                "esquema": esquema,
                "regimen": regimen,
                "metodo": "permutation_f1_macro",
                "feature": feature_cols,
                "importancia": perm.importances_mean,
            }),
        ],
        ignore_index=True,
    ).sort_values(["metodo", "importancia"], ascending=[True, False]).reset_index(drop=True)

    artefacto: Path | None = None
    if guardar_artefactos:
        guardar_oof(df_oof, "RandomForest", esquema, regimen, oof_dir=oof_dir)
        models_dir.mkdir(parents=True, exist_ok=True)
        if esquema == "expanding":
            artefacto = models_dir / f"modelo_rf_{regimen}.joblib"
            joblib.dump(
                {
                    "modelo": rf_cal_final,
                    "imputer": prep_full["imputer"],
                    "scaler": prep_full["scaler"],
                    "feature_cols": feature_cols,
                    "n_clases": n_clases,
                    "max_depth": int(cfg_final[0]),
                    "min_samples_leaf": int(cfg_final[1]),
                    "temperatura_T": round(temp_final, 4),
                },
                artefacto,
            )

    return ResultadoModelo(
        nombre_modelo="RandomForest",
        familia="Random Forest",
        esquema=esquema,
        regimen=regimen,
        df_oof=df_oof,
        feature_importance=imp_df,
        artefacto_path=artefacto,
        mejores_hiperparametros=mejores_params,
    )
