"""
Suite automatizada anti-leakage (Fase 3).

Verifica las 6 garantías obligatorias:
1. Brecha exacta de 6 meses (`fecha_corte_features < periodo_target`) en el 100% de las filas.
2. Orden temporal estricto en todos los folds (`expanding` y `rolling`): `max(train) < min(test)`.
3. Cero columnas del target actual o del futuro en `FEATURES_FUNDAMENTALES` y `FEATURES_COMPLETAS`.
4. Invariancia total de `SimpleImputer` y `StandardScaler` frente a cambios en `X_test` (2D y 3D).
5. Presencia exclusiva de las 4 tipologías objetivo, sin `Banco Financiero` mal clasificado ni fuga societaria.
6. Alineación exacta 1-a-1 entre panel tabular y `X_seq` (6 meses `[t-11m..t-6m]`) y consolidación de `target_model`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    FEATURE_GROUPS_PATH,
    FEATURES_PANEL_SEMESTRAL_PATH,
    FINANCIALS_CLEAN_PATH,
    MAPEO_ORDINAL_COMPLETO,
    X_SEQ_FEATURES_RAW_PATH,
)
from src.features.build_panel import (
    FEATURES_HISTORIAL_RATING,
    FEATURES_SEQ,
    HORIZONTE_MESES,
    TARGET_COLS,
    construir_mapeo_clases_target,
    construir_panel_modelado,
    desplazar_periodo,
    diferencia_meses,
)
from src.validation.temporal_splits import (
    fit_transform_fold,
    fit_transform_fold_3d,
    generar_splits_expanding,
    generar_splits_rolling,
)


def _cargar_panel_features_real() -> tuple[pd.DataFrame, np.ndarray, dict]:
    df = pd.read_parquet(FEATURES_PANEL_SEMESTRAL_PATH)
    X_seq = np.load(X_SEQ_FEATURES_RAW_PATH)
    with open(FEATURE_GROUPS_PATH, "r", encoding="utf-8") as fh:
        groups = json.load(fh)
    return df, X_seq, groups


def test_1_brecha_exacta_6_meses_en_todas_las_filas():
    df, _, _ = _cargar_panel_features_real()
    assert len(df) > 0
    assert (df["fecha_corte_features"] < df["periodo_target"]).all()

    brechas = [
        diferencia_meses(pt, fc)
        for pt, fc in zip(df["periodo_target"].tolist(), df["fecha_corte_features"].tolist())
    ]
    assert all(b == HORIZONTE_MESES for b in brechas)
    assert set(df["periodo_target"].str.slice(5, 7).unique()) == {"03", "09"}


def test_2_folds_expanding_y_rolling_sin_fuga_temporal():
    df, _, _ = _cargar_panel_features_real()
    df_eval = df[df["periodo_target"] <= "2025-09"].reset_index(drop=True)

    folds_exp = generar_splits_expanding(df_eval, n_test_periodos=8, con_validacion_interna=True)
    folds_rol = generar_splits_rolling(df_eval, ventana_train_semestres=10, n_test_periodos=8, con_validacion_interna=True)

    assert len(folds_exp) >= 6
    assert len(folds_rol) == len(folds_exp)

    for fe, fr in zip(folds_exp, folds_rol):
        # Mismos cortes de test para comparación justa entre esquemas
        assert fe.test_periodos == fr.test_periodos

        for fold in (fe, fr):
            p_tr = df_eval.iloc[fold.train_idx]["periodo_target"]
            p_va = df_eval.iloc[fold.val_idx]["periodo_target"]
            p_te = df_eval.iloc[fold.test_idx]["periodo_target"]

            assert p_tr.max() < p_te.min()
            assert p_tr.max() < p_va.min() <= p_va.max() < p_te.min()
            assert len(set(fold.train_idx) & set(fold.test_idx)) == 0
            assert len(set(fold.val_idx) & set(fold.test_idx)) == 0

        # Rolling Window nunca excede 10 semestres (9 train + 1 val)
        assert len(fr.train_periodos) + len(fr.val_periodos) <= 10


def test_3_cero_columnas_target_o_futuro_en_features():
    _, _, groups = _cargar_panel_features_real()
    fund = set(groups["FEATURES_FUNDAMENTALES"])
    comp = set(groups["FEATURES_COMPLETAS"])
    prohibidas_target = set(TARGET_COLS) | {
        "periodo_target",
        "rating_conservador",
        "rating_conservador_ord",
        "rating_mediana_ord",
        "clasificadoras_detalle",
        "score_continuo",
        "clasificacion_ordinal",
    }

    assert fund.isdisjoint(prohibidas_target)
    assert comp.isdisjoint(prohibidas_target)
    assert fund.isdisjoint(set(FEATURES_HISTORIAL_RATING))
    assert set(FEATURES_HISTORIAL_RATING).issubset(comp)
    assert {"tamano_log_activo_lag3m", "tamano_log_activo_lag6m", "tamano_log_activo_lag12m"}.isdisjoint(fund)
    assert {"tamano_log_activo_lag0", "tamano_log_creditos_lag0", "crec_activos_12m", "crec_creditos_12m"}.issubset(fund)


def test_4_imputer_y_scaler_de_fold_invariantes_a_test_2d_y_3d():
    rng = np.random.default_rng(123)
    X_tr = rng.normal(loc=5.0, scale=2.0, size=(120, 8))
    X_tr[0, 0] = np.nan
    X_tr[10, 3] = np.nan

    X_va_a = rng.normal(loc=5.0, scale=2.0, size=(30, 8))
    X_te_a = rng.normal(loc=5.0, scale=2.0, size=(30, 8))

    # Alterar drásticamente val y test (outliers gigantes y NaNs)
    X_va_b = X_va_a * 1e6
    X_te_b = np.full_like(X_te_a, 1e9)
    X_te_b[:15, :] = np.nan

    res_a = fit_transform_fold(X_tr, X_va_a, X_te_a)
    res_b = fit_transform_fold(X_tr, X_va_b, X_te_b)

    assert np.array_equal(res_a["X_train"], res_b["X_train"])
    assert np.array_equal(res_a["imputer"].statistics_, res_b["imputer"].statistics_)
    assert np.array_equal(res_a["scaler"].mean_, res_b["scaler"].mean_)
    assert np.array_equal(res_a["scaler"].scale_, res_b["scaler"].scale_)

    # Equivalente 3D (N, 6, F)
    S_tr = rng.normal(loc=2.0, scale=1.5, size=(40, 6, 5)).astype(np.float32)
    S_tr[2, 0, 1] = np.nan
    S_va_a = rng.normal(size=(10, 6, 5)).astype(np.float32)
    S_te_a = rng.normal(size=(10, 6, 5)).astype(np.float32)
    S_te_b = np.full_like(S_te_a, -1e8)
    S_te_b[:, :3, :] = np.nan

    r3_a = fit_transform_fold_3d(S_tr, S_va_a, S_te_a)
    r3_b = fit_transform_fold_3d(S_tr, S_va_a * 1e5, S_te_b)

    assert np.array_equal(r3_a["X_train"], r3_b["X_train"])
    assert np.array_equal(r3_a["imputer"].statistics_, r3_b["imputer"].statistics_)
    assert np.array_equal(r3_a["scaler"].mean_, r3_b["scaler"].mean_)
    assert np.array_equal(r3_a["scaler"].scale_, r3_b["scaler"].scale_)


def test_5_cuatro_tipologias_y_sin_fuga_de_cambio_societario():
    df, _, _ = _cargar_panel_features_real()
    esperadas = {"Banco", "Financiera", "Caja Municipal", "Caja Rural"}

    assert set(df["tipo_entidad"].unique()) == esperadas
    assert set(df["tipo_entidad_vigente"].unique()) == esperadas

    # Banco Financiero (unificado en BANCO_PICHINCHA) siempre es Banco, nunca Financiera
    pichincha = df[df["entity_id"] == "BANCO_PICHINCHA"]
    assert len(pichincha) > 0
    assert (pichincha["tipo_entidad_vigente"] == "Banco").all()
    assert (pichincha["tipo_banco"] == 1.0).all()
    assert (pichincha["tipo_financiera"] == 0.0).all()

    # Compartamos en cortes <= 2024-09 (fecha_corte_features) debe tener one-hot de Financiera (sin fuga 2025)
    comp_prev = df[(df["entity_id"] == "COMPARTAMOS") & (df["fecha_corte_features"] <= "2024-09")]
    assert len(comp_prev) > 0
    assert (comp_prev["tipo_entidad_vigente"] == "Financiera").all()
    assert (comp_prev["tipo_financiera"] == 1.0).all()
    assert (comp_prev["tipo_banco"] == 0.0).all()


def test_6_alineacion_1a1_con_x_seq_y_ensamblado_panel_modelado(tmp_path: Path):
    df_sem, X_seq_sem, groups = _cargar_panel_features_real()
    df_fin = pd.read_parquet(FINANCIALS_CLEAN_PATH)

    assert len(df_sem) == X_seq_sem.shape[0]
    assert X_seq_sem.shape[1] == 6
    assert X_seq_sem.shape[2] == len(FEATURES_SEQ)

    # Verificar 1-a-1 el paso final (t=-1 == fecha_corte_features) y paso inicial (t=0 == fecha_corte - 5m)
    idx_mor = FEATURES_SEQ.index("morosidad")
    muestra = df_sem[(df_sem["entity_id"] == "BANCO_CREDITO") & (df_sem["periodo_target"] == "2024-09")]
    assert len(muestra) == 1
    pos = int(muestra.index[0])
    fecha_corte = str(muestra["fecha_corte_features"].iloc[0])  # 2024-03
    assert fecha_corte == "2024-03"
    assert np.isclose(X_seq_sem[pos, -1, idx_mor], muestra["morosidad_lag0"].iloc[0], atol=1e-4)

    fecha_t0 = desplazar_periodo(fecha_corte, -5)  # 2023-10 (periodo_target - 11m)
    mor_t0_real = float(
        df_fin[(df_fin["entity_id"] == "BANCO_CREDITO") & (df_fin["periodo"] == fecha_t0)]["morosidad"].iloc[0]
    )
    assert np.isclose(X_seq_sem[pos, 0, idx_mor], mor_t0_real, atol=1e-4)

    # Probar extremo-a-extremo `construir_panel_modelado` y `construir_mapeo_clases_target` en tmp_path
    ratings_ciclo = ["A+", "A", "A-", "B+", "B", "B-", "C+", "C", "D"]
    filas_target = []
    for idx_r, row in df_sem[df_sem["periodo_target"] <= "2025-09"].head(180).iterrows():
        rt = ratings_ciclo[idx_r % len(ratings_ciclo)]
        filas_target.append({
            "entity_id": row["entity_id"],
            "periodo": row["periodo_target"],
            "rating_conservador": rt,
            "rating_conservador_ord": MAPEO_ORDINAL_COMPLETO[rt],
            "rating_mediana": rt,
            "n_clasificadoras": 2,
            "dispersion_clasificadoras": 0,
        })
    df_target_tmp = pd.DataFrame(filas_target)

    df_panel, X_seq_panel, mapeo = construir_panel_modelado(
        df_features_sem=df_sem,
        X_seq_sem=X_seq_sem,
        df_target=df_target_tmp,
        feature_groups=groups,
        min_soporte=15,
        output_panel_path=tmp_path / "panel_model.parquet",
        output_x_seq_path=tmp_path / "X_seq_raw.npy",
        output_groups_path=tmp_path / "feature_groups.json",
        output_mapeo_path=tmp_path / "mapeo_clases_target.json",
    )

    assert len(df_panel) == X_seq_panel.shape[0] == len(df_target_tmp)
    assert (tmp_path / "mapeo_clases_target.json").exists()
    assert mapeo["n_clases_model"] >= 5

    # Verificar monotonicidad ordinal del mapeo (A+ <= A <= A- <= ... <= D <= E)
    niveles_ordenados = [mapeo["mapeo_rating_a_nivel"][r] for r in MAPEO_ORDINAL_COMPLETO]
    assert niveles_ordenados == sorted(niveles_ordenados)

    # Verificar que rating_prev_1 corresponde exactamente al periodo t-6m del mismo entity_id
    lookup_t = df_target_tmp.set_index(["entity_id", "periodo"])["rating_conservador_ord"].to_dict()
    for r in df_panel.itertuples(index=False):
        p_prev = desplazar_periodo(r.periodo_target, -6)
        esperado = lookup_t.get((r.entity_id, p_prev))
        if esperado is None:
            assert np.isnan(r.rating_prev_1)
        else:
            assert r.rating_prev_1 == esperado

    # Verificar alineación 1-a-1 tras el inner join y reordenamiento
    assert np.allclose(
        X_seq_panel[:, -1, idx_mor],
        df_panel["morosidad_lag0"].to_numpy(dtype=np.float32),
        equal_nan=True,
        atol=1e-4,
    )
