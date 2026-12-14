"""
Pruebas de integración extremo-a-extremo para las 4 familias de modelos (`src/models/`)
y el motor de evaluación (`src/evaluation/metrics.py`), ejecutadas en `tmp_path`
sin escribir datos ficticios en `reports/` ni `models/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.clean.entity_catalog import TIPOLOGIAS_VALIDAS
from src.evaluation.metrics import calcular_metricas_bloque, evaluar_todos_los_oof
from src.features.build_panel import COLS_ONEHOT_TIPO, FEATURES_HISTORIAL_RATING
from src.models.linear import OrdinalFrankHallClassifier
from src.models.nn import _ajustar_pca_fold
from src.models.rf import TemperatureScaledClassifier
from src.models.train_all import ejecutar_entrenamiento_completo


def _crear_panel_prueba_en_tmp(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Genera un panel temporal reducido en `tmp_path` con 14 semestres y las 4 tipologías."""
    rng = np.random.default_rng(7)
    periodos = [
        "2019-03", "2019-09", "2020-03", "2020-09", "2021-03", "2021-09",
        "2022-03", "2022-09", "2023-03", "2023-09", "2024-03", "2024-09",
        "2025-03", "2025-09",
    ]
    entidades = [
        ("B1", "Banco Uno", "Banco"),
        ("B2", "Banco Dos", "Banco"),
        ("B3", "Banco Tres", "Banco"),
        ("F1", "Financiera Uno", "Financiera"),
        ("F2", "Financiera Dos", "Financiera"),
        ("F3", "Financiera Tres", "Financiera"),
        ("M1", "CMAC Uno", "Caja Municipal"),
        ("M2", "CMAC Dos", "Caja Municipal"),
        ("M3", "CMAC Tres", "Caja Municipal"),
        ("R1", "CRAC Uno", "Caja Rural"),
        ("R2", "CRAC Dos", "Caja Rural"),
        ("R3", "CRAC Tres", "Caja Rural"),
    ]
    feat_num = ["morosidad_lag0", "roe_ltm_lag0", "patrimonio_activo_lag0", "liquidez_mn_lag0", "pbi_real", "inflacion_ipc"]
    features_fund = feat_num + COLS_ONEHOT_TIPO
    features_comp = features_fund + FEATURES_HISTORIAL_RATING

    filas = []
    for p_idx, per in enumerate(periodos):
        for e_idx, (eid, nom, tipo) in enumerate(entidades):
            base = (e_idx % 5) + rng.normal(0.0, 0.35)
            mor = float(np.clip(2.0 + base * 2.5, 0.5, 25.0))
            roe = float(18.0 - base * 4.0 + rng.normal(0, 1.5))
            sol = float(np.clip(0.18 - base * 0.02, 0.06, 0.35))
            liq = float(np.clip(0.45 - base * 0.05, 0.08, 1.0))
            pbi = float(3.0 + np.sin(p_idx) * 2.0)
            inf = float(2.5 + np.cos(p_idx) * 1.0)
            y_cls = int(np.clip(round(base), 0, 4))
            r_prev1 = float(np.clip(y_cls + rng.choice([-1, 0, 0, 1]), 0, 4) + 1) if p_idx >= 1 else np.nan
            r_prev2 = float(np.clip(y_cls + rng.choice([-1, 0, 0, 1]), 0, 4) + 1) if p_idx >= 2 else np.nan
            delta_p = (r_prev1 - r_prev2) if (not np.isnan(r_prev1) and not np.isnan(r_prev2)) else np.nan
            es_dg = float(delta_p > 0) if not np.isnan(delta_p) else np.nan

            filas.append({
                "entity_id": eid,
                "nombre_canonico": nom,
                "tipo_entidad": tipo,
                "tipo_entidad_vigente": tipo,
                "fecha_corte_features": periodos[max(0, p_idx - 1)],
                "periodo_target": per,
                "rating_raw": ["A", "A-", "B+", "B", "C"][y_cls],
                "target_granular": [2, 3, 4, 5, 8][y_cls],
                "target_model": y_cls,
                "rating_mediana": ["A", "A-", "B+", "B", "C"][y_cls],
                "n_clasificadoras": 2,
                "dispersion_clasificadoras": 0,
                "morosidad_lag0": mor if not (p_idx == 2 and e_idx == 0) else np.nan,
                "roe_ltm_lag0": roe,
                "patrimonio_activo_lag0": sol,
                "liquidez_mn_lag0": liq,
                "pbi_real": pbi,
                "inflacion_ipc": inf,
                "tipo_banco": float(tipo == "Banco"),
                "tipo_financiera": float(tipo == "Financiera"),
                "tipo_caja_municipal": float(tipo == "Caja Municipal"),
                "tipo_caja_rural": float(tipo == "Caja Rural"),
                "rating_prev_1": r_prev1,
                "rating_prev_2": r_prev2,
                "delta_rating_prev": delta_p,
                "es_downgrade_prev": es_dg,
            })

    df_panel = pd.DataFrame(filas)
    X_seq = rng.normal(size=(len(df_panel), 6, 6)).astype(np.float32)
    X_seq[0, 0, 0] = np.nan

    panel_path = tmp_path / "panel_model.parquet"
    seq_path = tmp_path / "X_seq_raw.npy"
    groups_path = tmp_path / "feature_groups.json"
    mapeo_path = tmp_path / "mapeo_clases_target.json"

    df_panel.to_parquet(panel_path, index=False)
    np.save(seq_path, X_seq)
    with open(groups_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "FEATURES_FUNDAMENTALES": features_fund,
                "FEATURES_HISTORIAL_RATING": FEATURES_HISTORIAL_RATING,
                "FEATURES_COMPLETAS": features_comp,
                "FEATURES_SEQ": feat_num,
            },
            fh,
        )
    with open(mapeo_path, "w", encoding="utf-8") as fh:
        json.dump(
            {
                "n_clases_model": 5,
                "etiquetas_nivel": {"0": "A+/A", "1": "A-", "2": "B+", "3": "B", "4": "C"},
                "mapeo_rating_a_nivel": {"A+": 0, "A": 0, "A-": 1, "B+": 2, "B": 3, "B-": 4, "C+": 4, "C": 4, "C-": 4, "D": 4, "E": 4},
            },
            fh,
        )
    return panel_path, seq_path, groups_path, mapeo_path


def test_ordinal_frank_hall_probabilidades_validas():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(150, 4))
    y = np.clip(np.floor((X[:, 0] + 2.5) / 1.25).astype(int), 0, 4)

    clf = OrdinalFrankHallClassifier(C=1.0).fit(X, y, n_clases=5)
    probs = clf.predict_proba(X[:20])
    assert probs.shape == (20, 5)
    assert np.all(probs >= 0.0)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)


def test_calcular_metricas_seguro_con_clase_ausente_y_transiciones():
    # Solo aparecen clases 0 y 2 en y_true (falta clase 1 y clase 3)
    y_true = np.array([0, 0, 2, 2, 0, 2])
    y_pred = np.array([0, 1, 2, 2, 0, 2])
    y_prev = np.array([0.0, 0.0, 1.0, 2.0, 1.0, 2.0])
    probs = np.array([
        [0.8, 0.1, 0.1, 0.0],
        [0.3, 0.5, 0.2, 0.0],
        [0.1, 0.2, 0.7, 0.0],
        [0.05, 0.15, 0.8, 0.0],
        [0.7, 0.2, 0.1, 0.0],
        [0.1, 0.1, 0.8, 0.0],
    ])
    y_score = probs @ np.arange(4)

    m = calcular_metricas_bloque(y_true, y_pred, y_score, probs, y_prev=y_prev)
    assert not np.isnan(m["roc_auc_macro_ovr"])
    assert not np.isnan(m["pr_auc_macro"])
    assert m["n_downgrades_reales"] == 1
    assert m["n_upgrades_reales"] == 1
    assert m["downgrade_recall"] == 1.0
    assert m["upgrade_recall"] == 1.0


def test_pipeline_4_familias_y_evaluacion_completa_en_tmp(tmp_path: Path):
    panel_path, seq_path, groups_path, mapeo_path = _crear_panel_prueba_en_tmp(tmp_path)
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    oof_dir = reports_dir / "oof"

    resultados = ejecutar_entrenamiento_completo(
        panel_path=panel_path,
        x_seq_path=seq_path,
        groups_path=groups_path,
        mapeo_path=mapeo_path,
        models_dir=models_dir,
        oof_dir=oof_dir,
        reports_dir=reports_dir,
        n_test_periodos=2,
        ventana_rolling=8,
        regimen_rolling="ambos",
        rf_estimators=25,
        gbdt_estimators=25,
        nn_epochs=2,
        random_state=42,
    )

    # 7 modelos × 4 escenarios (expanding/rolling × fundamentales/completo) = 28
    assert len(resultados) == 28
    assert len(list(oof_dir.glob("oof_*.parquet"))) == 28
    assert (reports_dir / "feature_importance.csv").exists()
    assert (models_dir / "modelo_linear_multinomial_fundamentales.joblib").exists()
    assert (models_dir / "modelo_linear_ordinal_fundamentales.joblib").exists()
    assert (models_dir / "modelo_rf_fundamentales.joblib").exists()
    assert (models_dir / "modelo_lgbm_fundamentales.joblib").exists()
    assert (models_dir / "modelo_xgb_fundamentales.joblib").exists()
    assert (models_dir / "modelo_nn_mlp_fundamentales.keras").exists()
    assert (models_dir / "modelo_nn_lstm_fundamentales.keras").exists()

    # Verificar esquema exacto de los OOF y suma de probabilidades
    for r in resultados:
        cols_req = {"fold", "periodo_target", "entity_id", "nombre_canonico", "tipo_entidad", "y_true", "y_pred", "y_score_continuo"}
        assert cols_req.issubset(set(r.df_oof.columns))
        p_cols = [f"proba_c{c}" for c in range(5)]
        assert set(p_cols).issubset(set(r.df_oof.columns))
        assert np.allclose(r.df_oof[p_cols].sum(axis=1).to_numpy(), 1.0, atol=1e-5)

    # Evaluar todos los OOF (28 modelos + 4 consensos = 32) y validar reportes y PNGs
    eval_res = evaluar_todos_los_oof(
        oof_dir=oof_dir,
        reports_dir=reports_dir,
        figures_dir=reports_dir / "figures",
        mapeo_path=mapeo_path,
    )
    assert len(eval_res["globales"]) == 32
    assert "Consenso_4Familias" in set(eval_res["globales"]["modelo"])
    assert set(eval_res["tipologia"]["tipo_entidad"].unique()) == set(TIPOLOGIAS_VALIDAS)
    assert (reports_dir / "metricas_globales.json").exists()
    assert (reports_dir / "metricas_globales.csv").exists()
    assert (reports_dir / "metricas_por_tipologia.csv").exists()
    assert (reports_dir / "metricas_por_periodo.csv").exists()
    assert (reports_dir / "matrices_confusion.json").exists()
    assert (reports_dir / "figures" / "comparativa_por_tipologia.png").exists()
    assert (reports_dir / "figures" / "evolucion_temporal_macro_f1.png").exists()
    assert (reports_dir / "figures" / "comparativa_expanding_vs_rolling.png").exists()
    assert (reports_dir / "figures" / "feature_importance_top15.png").exists()


def test_temperature_scaled_y_pca_fold_invariante():
    class _DummyEst:
        classes_ = np.array([0, 1, 2])
        feature_importances_ = np.array([0.5, 0.3, 0.2])

        def predict_proba(self, X):
            return np.tile([0.2, 0.5, 0.3], (len(X), 1))

    cal = TemperatureScaledClassifier(_DummyEst(), n_clases=3, temperatura=0.5)
    probs = cal.predict_proba(np.zeros((4, 3)))
    assert probs.shape == (4, 3)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert np.all(cal.predict(np.zeros((4, 3))) == 1)

    rng = np.random.default_rng(7)
    X_tr = rng.normal(size=(50, 8))
    X_te_a = rng.normal(size=(10, 8))
    X_te_b = np.full((10, 8), 1e5)
    tr_a, _, _, pca_a = _ajustar_pca_fold(X_tr, X_te=X_te_a, random_state=42)
    tr_b, _, _, pca_b = _ajustar_pca_fold(X_tr, X_te=X_te_b, random_state=42)
    assert np.allclose(tr_a, tr_b)
    assert np.allclose(pca_a.components_, pca_b.components_)


def test_train_all_rechaza_ejecucion_sin_panel_real(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        ejecutar_entrenamiento_completo(
            panel_path=tmp_path / "inexistente.parquet",
            x_seq_path=tmp_path / "inexistente.npy",
        )
