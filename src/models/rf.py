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
    (6, 5),
    (8, 5),
    (10, 3),
    (12, 8),
)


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

        mejores_params.append({
            "fold": fold.fold_id,
            "max_depth": mejor_cfg[0],
            "min_samples_leaf": mejor_cfg[1],
        })

        # Reentrenar en todo el pasado del fold (< test_periodo) y predecir test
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
        probs_te = alinear_probabilidades(rf_fold.predict_proba(prep_fold["X_test"]), rf_fold.classes_, n_clases)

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

    # Modelo final sobre toda la historia disponible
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

    imp_df = pd.concat(
        [
            pd.DataFrame({
                "modelo": "RandomForest",
                "esquema": esquema,
                "regimen": regimen,
                "metodo": "gini_importance",
                "feature": feature_cols,
                "importancia": rf_final.feature_importances_,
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
                    "modelo": rf_final,
                    "imputer": prep_full["imputer"],
                    "scaler": prep_full["scaler"],
                    "feature_cols": feature_cols,
                    "n_clases": n_clases,
                    "max_depth": int(cfg_final[0]),
                    "min_samples_leaf": int(cfg_final[1]),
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
