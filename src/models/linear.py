"""
linear.py
Modelo 1 — Línea Base Lineal / Estadística:
1. `LogReg_Multinomial`: Regresión Logística Multinomial regularizada (`class_weight='balanced'`).
2. `LogReg_Ordinal_FH`: Clasificador Ordinal de Umbrales Acumulados (Frank & Hall) mediante
   K-1 regresiones logísticas binarias balanceadas que estiman P(Y > k).

La selección de `C` se realiza estrictamente en validación interna temporal (últimos
2 semestres de cada fold de entrenamiento; jamás toca `test`).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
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

GRILLA_C_DEFAULT: tuple[float, ...] = (0.01, 0.1, 0.5, 1.0, 5.0)


class OrdinalFrankHallClassifier:
    """
    Clasificador ordinal por umbrales acumulados (Frank & Hall, 2001).
    Para K clases ordenadas `0..K-1`, entrena K-1 clasificadores binarios `I(Y > k)`
    con `LogisticRegression(class_weight='balanced')` y reconstruye probabilidades
    monotónicas P(Y = k) = P(Y > k-1) - P(Y > k).
    """

    def __init__(self, C: float = 1.0, max_iter: int = 2000, random_state: int = 42) -> None:
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.random_state = int(random_state)
        self.n_clases_: int = 0
        self.clasificadores_: list[LogisticRegression | float] = []

    def fit(self, X: np.ndarray, y: np.ndarray, n_clases: int) -> "OrdinalFrankHallClassifier":
        y_arr = np.asarray(y, dtype=int)
        self.n_clases_ = int(n_clases)
        self.clasificadores_ = []

        for k in range(self.n_clases_ - 1):
            y_bin = (y_arr > k).astype(int)
            clases_bin = np.unique(y_bin)
            if len(clases_bin) < 2:
                # Si todos son <= k o todos > k en este fold, probabilidad constante observada
                self.clasificadores_.append(float(clases_bin[0]))
            else:
                clf = LogisticRegression(
                    C=self.C,
                    class_weight="balanced",
                    max_iter=self.max_iter,
                    random_state=self.random_state,
                )
                clf.fit(X, y_bin)
                self.clasificadores_.append(clf)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n_muestras = X.shape[0]
        k_umbrales = self.n_clases_ - 1
        p_gt = np.zeros((n_muestras, k_umbrales), dtype=np.float64)

        for k, est in enumerate(self.clasificadores_):
            if isinstance(est, float):
                p_gt[:, k] = est
            else:
                p_gt[:, k] = est.predict_proba(X)[:, 1]

        # Asegurar monotonicidad P(Y > 0) >= P(Y > 1) >= ... >= P(Y > K-2)
        for k in range(1, k_umbrales):
            p_gt[:, k] = np.minimum(p_gt[:, k], p_gt[:, k - 1])

        probs = np.zeros((n_muestras, self.n_clases_), dtype=np.float64)
        probs[:, 0] = 1.0 - p_gt[:, 0]
        for k in range(1, k_umbrales):
            probs[:, k] = p_gt[:, k - 1] - p_gt[:, k]
        probs[:, self.n_clases_ - 1] = p_gt[:, k_umbrales - 1]

        probs = np.clip(probs, 0.0, 1.0)
        sumas = probs.sum(axis=1, keepdims=True)
        ceros = sumas[:, 0] <= 0.0
        if np.any(ceros):
            probs[ceros, :] = 1.0 / float(self.n_clases_)
            sumas = probs.sum(axis=1, keepdims=True)
        return probs / sumas

    def importancia_coeficientes(self) -> np.ndarray:
        """Promedio de |coef| estandarizados a través de los K-1 clasificadores binarios."""
        coefs = [np.abs(est.coef_[0]) for est in self.clasificadores_ if isinstance(est, LogisticRegression)]
        if not coefs:
            return np.array([], dtype=np.float64)
        return np.mean(np.vstack(coefs), axis=0)


def _seleccionar_c_multinomial(
    X_in_tr: np.ndarray,
    y_in_tr: np.ndarray,
    X_in_va: np.ndarray,
    y_in_va: np.ndarray,
    n_clases: int,
    grilla_c: tuple[float, ...],
    random_state: int,
) -> float:
    mejor_c = grilla_c[0]
    mejor_score = -1.0
    for c_val in grilla_c:
        clf = LogisticRegression(C=c_val, class_weight="balanced", max_iter=2000, random_state=random_state)
        clf.fit(X_in_tr, y_in_tr)
        probs = alinear_probabilidades(clf.predict_proba(X_in_va), clf.classes_, n_clases)
        score = float(f1_score(y_in_va, np.argmax(probs, axis=1), average="macro", zero_division=0))
        if score > mejor_score:
            mejor_score = score
            mejor_c = float(c_val)
    return mejor_c


def _seleccionar_c_ordinal(
    X_in_tr: np.ndarray,
    y_in_tr: np.ndarray,
    X_in_va: np.ndarray,
    y_in_va: np.ndarray,
    n_clases: int,
    grilla_c: tuple[float, ...],
    random_state: int,
) -> float:
    mejor_c = grilla_c[0]
    mejor_score = -1.0
    for c_val in grilla_c:
        clf = OrdinalFrankHallClassifier(C=c_val, max_iter=2000, random_state=random_state)
        clf.fit(X_in_tr, y_in_tr, n_clases=n_clases)
        probs = clf.predict_proba(X_in_va)
        score = float(f1_score(y_in_va, np.argmax(probs, axis=1), average="macro", zero_division=0))
        if score > mejor_score:
            mejor_score = score
            mejor_c = float(c_val)
    return mejor_c


def entrenar_modelos_lineales(
    df_panel: pd.DataFrame,
    feature_cols: list[str],
    folds: list[TemporalFold],
    n_clases: int,
    esquema: str,
    regimen: str,
    grilla_c: tuple[float, ...] = GRILLA_C_DEFAULT,
    n_val_semestres: int = 2,
    random_state: int = 42,
    guardar_artefactos: bool = True,
    models_dir: Path = MODELS_DIR,
    oof_dir: Path = OOF_DIR,
) -> dict[str, ResultadoModelo]:
    """
    Entrena y evalúa OOF `LogReg_Multinomial` y `LogReg_Ordinal_FH` sobre los folds temporales
    dados, ajustando preprocesamiento e hiperparámetros estrictamente dentro del train fold.
    """
    X_all = df_panel[feature_cols].to_numpy(dtype=np.float64)
    y_all = df_panel["target_model"].to_numpy(dtype=int)
    y_prev_all = df_panel["y_prev_model"].to_numpy(dtype=float) if "y_prev_model" in df_panel.columns else None

    oofs_multi: list[pd.DataFrame] = []
    oofs_ord: list[pd.DataFrame] = []
    params_multi: list[dict[str, Any]] = []
    params_ord: list[dict[str, Any]] = []

    for fold in folds:
        tr_idx = np.concatenate([fold.train_idx, fold.val_idx]) if len(fold.val_idx) > 0 else fold.train_idx
        te_idx = fold.test_idx

        periodos_tr = df_panel.iloc[tr_idx]["periodo_target"].to_numpy()
        in_tr_pos, in_va_pos, _, _ = separar_validacion_interna_temporal(periodos_tr, n_val_semestres=n_val_semestres)
        in_tr_idx = tr_idx[in_tr_pos]
        in_va_idx = tr_idx[in_va_pos]

        # Preprocesamiento estricto dentro del inner_train para elegir C
        prep_in = fit_transform_fold(X_all[in_tr_idx], X_all[in_va_idx])
        c_multi = _seleccionar_c_multinomial(
            prep_in["X_train"], y_all[in_tr_idx], prep_in["X_val"], y_all[in_va_idx],
            n_clases=n_clases, grilla_c=grilla_c, random_state=random_state,
        )
        c_ord = _seleccionar_c_ordinal(
            prep_in["X_train"], y_all[in_tr_idx], prep_in["X_val"], y_all[in_va_idx],
            n_clases=n_clases, grilla_c=grilla_c, random_state=random_state,
        )
        params_multi.append({"fold": fold.fold_id, "C": c_multi})
        params_ord.append({"fold": fold.fold_id, "C": c_ord})

        # Reentrenar en todo el pasado del fold (< test_periodo) y predecir test
        prep_fold = fit_transform_fold(X_all[tr_idx], X_test=X_all[te_idx])
        X_tr_sc, X_te_sc = prep_fold["X_train"], prep_fold["X_test"]
        y_tr, y_te = y_all[tr_idx], y_all[te_idx]

        clf_multi = LogisticRegression(C=c_multi, class_weight="balanced", max_iter=2000, random_state=random_state)
        clf_multi.fit(X_tr_sc, y_tr)
        probs_multi = alinear_probabilidades(clf_multi.predict_proba(X_te_sc), clf_multi.classes_, n_clases)

        clf_ord = OrdinalFrankHallClassifier(C=c_ord, max_iter=2000, random_state=random_state)
        clf_ord.fit(X_tr_sc, y_tr, n_clases=n_clases)
        probs_ord = clf_ord.predict_proba(X_te_sc)

        y_prev_te = y_prev_all[te_idx] if y_prev_all is not None else None
        df_meta_te = df_panel.iloc[te_idx]
        oofs_multi.append(construir_df_oof(fold.fold_id, df_meta_te, y_te, probs_multi, n_clases, y_prev_te))
        oofs_ord.append(construir_df_oof(fold.fold_id, df_meta_te, y_te, probs_ord, n_clases, y_prev_te))

    df_oof_multi = pd.concat(oofs_multi, ignore_index=True)
    df_oof_ord = pd.concat(oofs_ord, ignore_index=True)

    # Entrenamiento final sobre toda la historia disponible para inferencia/explicabilidad
    c_multi_final = float(pd.Series([p["C"] for p in params_multi]).mode().iloc[0])
    c_ord_final = float(pd.Series([p["C"] for p in params_ord]).mode().iloc[0])
    prep_full = fit_transform_fold(X_all)

    clf_multi_final = LogisticRegression(C=c_multi_final, class_weight="balanced", max_iter=2000, random_state=random_state)
    clf_multi_final.fit(prep_full["X_train"], y_all)
    imp_multi = pd.DataFrame({
        "modelo": "LogReg_Multinomial",
        "esquema": esquema,
        "regimen": regimen,
        "metodo": "coef_abs_mean",
        "feature": feature_cols,
        "importancia": np.mean(np.abs(clf_multi_final.coef_), axis=0),
    }).sort_values("importancia", ascending=False).reset_index(drop=True)

    clf_ord_final = OrdinalFrankHallClassifier(C=c_ord_final, max_iter=2000, random_state=random_state)
    clf_ord_final.fit(prep_full["X_train"], y_all, n_clases=n_clases)
    imp_ord_vals = clf_ord_final.importancia_coeficientes()
    imp_ord = pd.DataFrame({
        "modelo": "LogReg_Ordinal_FH",
        "esquema": esquema,
        "regimen": regimen,
        "metodo": "coef_ordinal_abs_mean",
        "feature": feature_cols,
        "importancia": imp_ord_vals if len(imp_ord_vals) == len(feature_cols) else np.zeros(len(feature_cols)),
    }).sort_values("importancia", ascending=False).reset_index(drop=True)

    art_multi: Path | None = None
    art_ord: Path | None = None
    if guardar_artefactos:
        guardar_oof(df_oof_multi, "LogReg_Multinomial", esquema, regimen, oof_dir=oof_dir)
        guardar_oof(df_oof_ord, "LogReg_Ordinal_FH", esquema, regimen, oof_dir=oof_dir)
        models_dir.mkdir(parents=True, exist_ok=True)
        if esquema == "expanding":
            art_multi = models_dir / f"modelo_linear_multinomial_{regimen}.joblib"
            art_ord = models_dir / f"modelo_linear_ordinal_{regimen}.joblib"
            joblib.dump(
                {
                    "modelo": clf_multi_final,
                    "imputer": prep_full["imputer"],
                    "scaler": prep_full["scaler"],
                    "feature_cols": feature_cols,
                    "n_clases": n_clases,
                    "C": c_multi_final,
                },
                art_multi,
            )
            joblib.dump(
                {
                    "modelo": clf_ord_final,
                    "imputer": prep_full["imputer"],
                    "scaler": prep_full["scaler"],
                    "feature_cols": feature_cols,
                    "n_clases": n_clases,
                    "C": c_ord_final,
                },
                art_ord,
            )

    return {
        "LogReg_Multinomial": ResultadoModelo(
            nombre_modelo="LogReg_Multinomial",
            familia="Lineal/Estadístico",
            esquema=esquema,
            regimen=regimen,
            df_oof=df_oof_multi,
            feature_importance=imp_multi,
            artefacto_path=art_multi,
            mejores_hiperparametros=params_multi,
        ),
        "LogReg_Ordinal_FH": ResultadoModelo(
            nombre_modelo="LogReg_Ordinal_FH",
            familia="Lineal/Estadístico",
            esquema=esquema,
            regimen=regimen,
            df_oof=df_oof_ord,
            feature_importance=imp_ord,
            artefacto_path=art_ord,
            mejores_hiperparametros=params_ord,
        ),
    }
