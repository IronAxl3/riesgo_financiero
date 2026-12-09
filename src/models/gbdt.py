"""
gbdt.py
Modelo 3 — Gradient Boosting:
1. `LightGBM` (`LGBMClassifier`)
2. `XGBoost` (`XGBClassifier`)

Características metodológicas:
- Manejo explícito de desbalanceo mediante `compute_sample_weight('balanced', y_train)`.
- Regularización L1/L2 y profundidad acotada para panel financiero.
- Early stopping monitoreando EXCLUSIVAMENTE la validación interna temporal
  (últimos 2 semestres del fold de train; PROHIBIDO tocar el test fold).
- Remapeo seguro de clases presentes en cada fold para evitar fallos cuando una
  clase minoritaria aún no aparece en los primeros cortes históricos.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.inspection import permutation_importance

from src.config import MODELS_DIR
from src.models.base import (
    OOF_DIR,
    ResultadoModelo,
    alinear_probabilidades,
    calcular_sample_weights_balanceados,
    construir_df_oof,
    guardar_oof,
)
from src.validation.temporal_splits import (
    TemporalFold,
    fit_transform_fold,
    separar_validacion_interna_temporal,
)

logger = logging.getLogger(__name__)


def _mapear_clases_densas(y_tr: np.ndarray, y_va: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Remapea las clases presentes en `y_tr` a índices contiguos `0..M-1` (requisito de XGBoost)
    y filtra las muestras de `y_va` cuyas clases existen en `y_tr` para evaluar early stopping.
    """
    clases_tr = np.sort(np.unique(y_tr))
    mapa = {int(c): i for i, c in enumerate(clases_tr)}
    y_tr_denso = np.array([mapa[int(v)] for v in y_tr], dtype=int)
    mask_va_valido = np.isin(y_va, clases_tr)
    y_va_denso = np.array([mapa[int(v)] for v in y_va[mask_va_valido]], dtype=int)
    return clases_tr, y_tr_denso, y_va_denso, mask_va_valido


def _ajustar_lgbm(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    n_clases: int,
    n_estimators: int,
    random_state: int,
) -> tuple[lgb.LGBMClassifier, np.ndarray]:
    clases_tr, y_tr_d, y_va_d, mask_va = _mapear_clases_densas(y_tr, y_va)
    m_clases = len(clases_tr)
    sw_tr = calcular_sample_weights_balanceados(y_tr_d)

    es_binario = m_clases == 2
    modelo = lgb.LGBMClassifier(
        objective="binary" if es_binario else "multiclass",
        num_class=None if es_binario else m_clases,
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=15,
        max_depth=5,
        min_child_samples=max(5, min(15, len(y_tr_d) // 10)),
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=random_state,
        n_jobs=1,
        verbosity=-1,
    )

    fit_kwargs: dict[str, Any] = {"sample_weight": sw_tr}
    if np.any(mask_va) and len(np.unique(y_va_d)) >= 2:
        sw_va = calcular_sample_weights_balanceados(y_va_d)
        fit_kwargs["eval_set"] = [(X_va[mask_va], y_va_d)]
        fit_kwargs["eval_sample_weight"] = [sw_va]
        fit_kwargs["callbacks"] = [lgb.early_stopping(stopping_rounds=30, verbose=False)]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        modelo.fit(X_tr, y_tr_d, **fit_kwargs)
    return modelo, clases_tr


def _ajustar_xgb(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    n_clases: int,
    n_estimators: int,
    random_state: int,
) -> tuple[xgb.XGBClassifier, np.ndarray]:
    clases_tr, y_tr_d, y_va_d, mask_va = _mapear_clases_densas(y_tr, y_va)
    m_clases = len(clases_tr)
    sw_tr = calcular_sample_weights_balanceados(y_tr_d)

    es_binario = m_clases == 2
    usar_es = bool(np.any(mask_va) and len(np.unique(y_va_d)) >= 2)
    modelo = xgb.XGBClassifier(
        objective="binary:logistic" if es_binario else "multi:softprob",
        num_class=None if es_binario else m_clases,
        n_estimators=n_estimators,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        tree_method="hist",
        eval_metric="logloss" if es_binario else "mlogloss",
        early_stopping_rounds=30 if usar_es else None,
        random_state=random_state,
        n_jobs=1,
    )

    fit_kwargs: dict[str, Any] = {"sample_weight": sw_tr, "verbose": False}
    if usar_es:
        sw_va = calcular_sample_weights_balanceados(y_va_d)
        fit_kwargs["eval_set"] = [(X_va[mask_va], y_va_d)]
        fit_kwargs["sample_weight_eval_set"] = [sw_va]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        modelo.fit(X_tr, y_tr_d, **fit_kwargs)
    return modelo, clases_tr


def entrenar_modelos_gbdt(
    df_panel: pd.DataFrame,
    feature_cols: list[str],
    folds: list[TemporalFold],
    n_clases: int,
    esquema: str,
    regimen: str,
    n_estimators: int = 400,
    n_val_semestres: int = 2,
    random_state: int = 42,
    guardar_artefactos: bool = True,
    models_dir: Path = MODELS_DIR,
    oof_dir: Path = OOF_DIR,
) -> dict[str, ResultadoModelo]:
    """Entrena y evalúa OOF `LightGBM` y `XGBoost` sobre los folds temporales."""
    X_all = df_panel[feature_cols].to_numpy(dtype=np.float64)
    y_all = df_panel["target_model"].to_numpy(dtype=int)
    y_prev_all = df_panel["y_prev_model"].to_numpy(dtype=float) if "y_prev_model" in df_panel.columns else None

    oofs_lgb: list[pd.DataFrame] = []
    oofs_xgb: list[pd.DataFrame] = []
    meta_lgb: list[dict[str, Any]] = []
    meta_xgb: list[dict[str, Any]] = []

    for fold in folds:
        tr_idx = np.concatenate([fold.train_idx, fold.val_idx]) if len(fold.val_idx) > 0 else fold.train_idx
        te_idx = fold.test_idx

        periodos_tr = df_panel.iloc[tr_idx]["periodo_target"].to_numpy()
        in_tr_pos, in_va_pos, _, _ = separar_validacion_interna_temporal(periodos_tr, n_val_semestres=n_val_semestres)
        in_tr_idx = tr_idx[in_tr_pos]
        in_va_idx = tr_idx[in_va_pos]

        # Preprocesador ajustado SOLO en inner_train; early stopping SOLO en inner_val (nunca test)
        prep = fit_transform_fold(X_all[in_tr_idx], X_all[in_va_idx], X_all[te_idx])

        mod_lgb, cls_lgb = _ajustar_lgbm(
            prep["X_train"], y_all[in_tr_idx], prep["X_val"], y_all[in_va_idx],
            n_clases=n_clases, n_estimators=n_estimators, random_state=random_state,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            probs_lgb = alinear_probabilidades(mod_lgb.predict_proba(prep["X_test"]), cls_lgb, n_clases)
        meta_lgb.append({"fold": fold.fold_id, "best_iteration": int(getattr(mod_lgb, "best_iteration_", n_estimators) or n_estimators)})

        mod_xgb, cls_xgb = _ajustar_xgb(
            prep["X_train"], y_all[in_tr_idx], prep["X_val"], y_all[in_va_idx],
            n_clases=n_clases, n_estimators=n_estimators, random_state=random_state,
        )
        probs_xgb = alinear_probabilidades(mod_xgb.predict_proba(prep["X_test"]), cls_xgb, n_clases)
        meta_xgb.append({"fold": fold.fold_id, "best_iteration": int(getattr(mod_xgb, "best_iteration", n_estimators) or n_estimators)})

        y_prev_te = y_prev_all[te_idx] if y_prev_all is not None else None
        df_meta_te = df_panel.iloc[te_idx]
        oofs_lgb.append(construir_df_oof(fold.fold_id, df_meta_te, y_all[te_idx], probs_lgb, n_clases, y_prev_te))
        oofs_xgb.append(construir_df_oof(fold.fold_id, df_meta_te, y_all[te_idx], probs_xgb, n_clases, y_prev_te))

    df_oof_lgb = pd.concat(oofs_lgb, ignore_index=True)
    df_oof_xgb = pd.concat(oofs_xgb, ignore_index=True)

    # Modelos finales entrenados con early stopping interno en últimos 2 semestres + Permutation Importance
    in_tr_f, in_va_f, _, _ = separar_validacion_interna_temporal(df_panel["periodo_target"].to_numpy(), n_val_semestres=n_val_semestres)
    prep_f = fit_transform_fold(X_all[in_tr_f], X_all[in_va_f])

    lgb_final, cls_lgb_f = _ajustar_lgbm(
        prep_f["X_train"], y_all[in_tr_f], prep_f["X_val"], y_all[in_va_f],
        n_clases=n_clases, n_estimators=n_estimators, random_state=random_state,
    )
    xgb_final, cls_xgb_f = _ajustar_xgb(
        prep_f["X_train"], y_all[in_tr_f], prep_f["X_val"], y_all[in_va_f],
        n_clases=n_clases, n_estimators=n_estimators, random_state=random_state,
    )

    # Importancias nativas + permutation importance sobre validación interna
    _, _, y_va_lgb_d, mask_va_lgb = _mapear_clases_densas(y_all[in_tr_f], y_all[in_va_f])
    _, _, y_va_xgb_d, mask_va_xgb = _mapear_clases_densas(y_all[in_tr_f], y_all[in_va_f])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        perm_lgb = permutation_importance(
            lgb_final, prep_f["X_val"][mask_va_lgb], y_va_lgb_d,
            scoring="f1_macro", n_repeats=5, random_state=random_state, n_jobs=1,
        )
        perm_xgb = permutation_importance(
            xgb_final, prep_f["X_val"][mask_va_xgb], y_va_xgb_d,
            scoring="f1_macro", n_repeats=5, random_state=random_state, n_jobs=1,
        )

    imp_lgb = pd.concat(
        [
            pd.DataFrame({
                "modelo": "LightGBM",
                "esquema": esquema,
                "regimen": regimen,
                "metodo": "split_gain_importance",
                "feature": feature_cols,
                "importancia": lgb_final.feature_importances_,
            }),
            pd.DataFrame({
                "modelo": "LightGBM",
                "esquema": esquema,
                "regimen": regimen,
                "metodo": "permutation_f1_macro",
                "feature": feature_cols,
                "importancia": perm_lgb.importances_mean,
            }),
        ],
        ignore_index=True,
    ).sort_values(["metodo", "importancia"], ascending=[True, False]).reset_index(drop=True)

    imp_xgb = pd.concat(
        [
            pd.DataFrame({
                "modelo": "XGBoost",
                "esquema": esquema,
                "regimen": regimen,
                "metodo": "gain_importance",
                "feature": feature_cols,
                "importancia": xgb_final.feature_importances_,
            }),
            pd.DataFrame({
                "modelo": "XGBoost",
                "esquema": esquema,
                "regimen": regimen,
                "metodo": "permutation_f1_macro",
                "feature": feature_cols,
                "importancia": perm_xgb.importances_mean,
            }),
        ],
        ignore_index=True,
    ).sort_values(["metodo", "importancia"], ascending=[True, False]).reset_index(drop=True)

    art_lgb: Path | None = None
    art_xgb: Path | None = None
    if guardar_artefactos:
        guardar_oof(df_oof_lgb, "LightGBM", esquema, regimen, oof_dir=oof_dir)
        guardar_oof(df_oof_xgb, "XGBoost", esquema, regimen, oof_dir=oof_dir)
        models_dir.mkdir(parents=True, exist_ok=True)
        if esquema == "expanding":
            art_lgb = models_dir / f"modelo_lgbm_{regimen}.joblib"
            art_xgb = models_dir / f"modelo_xgb_{regimen}.joblib"
            joblib.dump(
                {
                    "modelo": lgb_final,
                    "clases_modelo": cls_lgb_f,
                    "imputer": prep_f["imputer"],
                    "scaler": prep_f["scaler"],
                    "feature_cols": feature_cols,
                    "n_clases": n_clases,
                },
                art_lgb,
            )
            joblib.dump(
                {
                    "modelo": xgb_final,
                    "clases_modelo": cls_xgb_f,
                    "imputer": prep_f["imputer"],
                    "scaler": prep_f["scaler"],
                    "feature_cols": feature_cols,
                    "n_clases": n_clases,
                },
                art_xgb,
            )

    return {
        "LightGBM": ResultadoModelo(
            nombre_modelo="LightGBM",
            familia="Gradient Boosting",
            esquema=esquema,
            regimen=regimen,
            df_oof=df_oof_lgb,
            feature_importance=imp_lgb,
            artefacto_path=art_lgb,
            mejores_hiperparametros=meta_lgb,
        ),
        "XGBoost": ResultadoModelo(
            nombre_modelo="XGBoost",
            familia="Gradient Boosting",
            esquema=esquema,
            regimen=regimen,
            df_oof=df_oof_xgb,
            feature_importance=imp_xgb,
            artefacto_path=art_xgb,
            mejores_hiperparametros=meta_xgb,
        ),
    }
