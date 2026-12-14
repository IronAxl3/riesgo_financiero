"""
train_all.py
Orquestador de entrenamiento, experimento de ablación y validación temporal
para las 4 familias obligatorias de la rúbrica:
  1. Lineal/Estadístico (`LogReg_Multinomial`, `LogReg_Ordinal_FH`)
  2. Random Forest (`RandomForest`)
  3. Gradient Boosting (`LightGBM`, `XGBoost`)
  4. Red Neuronal (`MLP_Tabular`, `LSTM_Secuencial`)

Ejecuta:
- Expanding Window — Régimen A (`fundamentales`, sin rating previo)
- Expanding Window — Régimen B (`completo`, con historial rezagado de rating)
- Rolling Window (ventana fija 10 semestres = 5 años) — sobre el régimen principal
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    FEATURE_GROUPS_PATH,
    MAPEO_CLASES_TARGET_PATH,
    MAPEO_ORDINAL_COMPLETO,
    MODELS_DIR,
    PANEL_MODEL_PATH,
    REPORTS_DIR,
    X_SEQ_RAW_PATH,
)
from src.models.base import OOF_DIR, ResultadoModelo, asegurar_dirs_modelos
from src.models.gbdt import entrenar_modelos_gbdt
from src.models.linear import entrenar_modelos_lineales
from src.models.nn import entrenar_modelos_nn
from src.models.rf import entrenar_random_forest
from src.validation.temporal_splits import generar_splits_expanding, generar_splits_rolling

logger = logging.getLogger(__name__)


def _agregar_y_prev_model(df_panel: pd.DataFrame, mapeo_clases: dict[str, Any] | None) -> pd.DataFrame:
    """Mapea `rating_prev_1` (escala 1..11) al nivel ordinal de `target_model` (0..K-1) para auditar transiciones."""
    df = df_panel.copy()
    if "rating_prev_1" not in df.columns or mapeo_clases is None:
        return df

    ord_a_rating = {v: k for k, v in MAPEO_ORDINAL_COMPLETO.items()}
    rating_a_nivel = mapeo_clases.get("mapeo_rating_a_nivel", {})
    ord_a_nivel = {ord_val: rating_a_nivel[rat] for ord_val, rat in ord_a_rating.items() if rat in rating_a_nivel}
    df["y_prev_model"] = df["rating_prev_1"].map(ord_a_nivel)
    return df


def ejecutar_entrenamiento_completo(
    panel_path: Path = PANEL_MODEL_PATH,
    x_seq_path: Path = X_SEQ_RAW_PATH,
    groups_path: Path = FEATURE_GROUPS_PATH,
    mapeo_path: Path = MAPEO_CLASES_TARGET_PATH,
    models_dir: Path = MODELS_DIR,
    oof_dir: Path = OOF_DIR,
    reports_dir: Path = REPORTS_DIR,
    n_test_periodos: int = 8,
    ventana_rolling: int = 10,
    regimen_rolling: str = "ambos",
    rf_estimators: int = 300,
    gbdt_estimators: int = 400,
    nn_epochs: int = 80,
    random_state: int = 42,
) -> list[ResultadoModelo]:
    """Ejecuta todos los experimentos temporales y persiste OOF, importancias y artefactos."""
    if not panel_path.exists() or not x_seq_path.exists():
        raise FileNotFoundError(
            f"No existe {panel_path} o {x_seq_path}. "
            "Falta consolidar el target oficial SBS (`sbs_target_clean.parquet`, bloqueado por WAF "
            "Imperva Incapsula en Fase 1) y ejecutar `python -m src.features.build_panel`. "
            "Por política estricta de cero datos sintéticos, no se entrena sobre etiquetas simuladas."
        )

    asegurar_dirs_modelos(models_dir=models_dir, oof_dir=oof_dir, figures_dir=reports_dir / "figures")

    df_panel = pd.read_parquet(panel_path)
    X_seq = np.load(x_seq_path)
    with open(groups_path, "r", encoding="utf-8") as fh:
        groups = json.load(fh)

    mapeo_clases = None
    if mapeo_path.exists():
        with open(mapeo_path, "r", encoding="utf-8") as fh:
            mapeo_clases = json.load(fh)

    df_panel = _agregar_y_prev_model(df_panel, mapeo_clases)
    n_clases = int(mapeo_clases["n_clases_model"]) if mapeo_clases else int(df_panel["target_model"].max()) + 1

    # Folds externos (sin val fija de 1 semestre porque cada modelo hace val interna de 2 semestres)
    folds_exp = generar_splits_expanding(
        df_panel,
        n_test_periodos=n_test_periodos,
        min_train_periodos=6,
        con_validacion_interna=False,
    )
    folds_rol = generar_splits_rolling(
        df_panel,
        ventana_train_semestres=ventana_rolling,
        n_test_periodos=n_test_periodos,
        con_validacion_interna=False,
    )

    escenarios: list[tuple[str, str, list[str], list[Any]]] = [
        ("expanding", "fundamentales", groups["FEATURES_FUNDAMENTALES"], folds_exp),
        ("expanding", "completo", groups["FEATURES_COMPLETAS"], folds_exp),
    ]
    if regimen_rolling == "ambos":
        escenarios.extend([
            ("rolling", "fundamentales", groups["FEATURES_FUNDAMENTALES"], folds_rol),
            ("rolling", "completo", groups["FEATURES_COMPLETAS"], folds_rol),
        ])
    else:
        cols_rol = groups["FEATURES_FUNDAMENTALES"] if regimen_rolling == "fundamentales" else groups["FEATURES_COMPLETAS"]
        escenarios.append(("rolling", regimen_rolling, cols_rol, folds_rol))

    resultados: list[ResultadoModelo] = []
    importancias: list[pd.DataFrame] = []

    for esquema, regimen, feat_cols, folds in escenarios:
        logger.info(
            "=== Entrenando 4 familias | esquema=%s | regimen=%s | features=%d | folds=%d ===",
            esquema, regimen, len(feat_cols), len(folds),
        )
        res_lin = entrenar_modelos_lineales(
            df_panel, feat_cols, folds, n_clases, esquema, regimen,
            random_state=random_state, models_dir=models_dir, oof_dir=oof_dir,
        )
        res_rf = entrenar_random_forest(
            df_panel, feat_cols, folds, n_clases, esquema, regimen,
            n_estimators=rf_estimators, random_state=random_state, models_dir=models_dir, oof_dir=oof_dir,
        )
        res_gbdt = entrenar_modelos_gbdt(
            df_panel, feat_cols, folds, n_clases, esquema, regimen,
            n_estimators=gbdt_estimators, random_state=random_state, models_dir=models_dir, oof_dir=oof_dir,
        )
        res_nn = entrenar_modelos_nn(
            df_panel, feat_cols, X_seq, folds, n_clases, esquema, regimen,
            epochs=nn_epochs, random_state=random_state, models_dir=models_dir, oof_dir=oof_dir,
        )

        bloque = [*res_lin.values(), res_rf, *res_gbdt.values(), *res_nn.values()]
        resultados.extend(bloque)
        for r in bloque:
            if not r.feature_importance.empty:
                importancias.append(r.feature_importance)

    if importancias:
        df_imp = pd.concat(importancias, ignore_index=True)
        df_imp.to_csv(reports_dir / "feature_importance.csv", index=False, encoding="utf-8-sig")
        logger.info("Importancia de variables guardada en %s.", reports_dir / "feature_importance.csv")

    return resultados


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Orquestador de entrenamiento de las 4 familias de modelos (Expanding y Rolling)."
    )
    parser.add_argument("--n-test-periodos", type=int, default=8, help="Cortes futuros de evaluación OOF.")
    parser.add_argument("--ventana-rolling", type=int, default=10, help="Semestres de ventana fija Rolling.")
    parser.add_argument("--regimen-rolling", choices=("ambos", "fundamentales", "completo"), default="ambos")
    parser.add_argument("--nn-epochs", type=int, default=80, help="Épocas máximas de MLP/LSTM.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    try:
        resultados = ejecutar_entrenamiento_completo(
            n_test_periodos=args.n_test_periodos,
            ventana_rolling=args.ventana_rolling,
            regimen_rolling=args.regimen_rolling,
            nn_epochs=args.nn_epochs,
        )
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    print(f"ENTRENAMIENTO OK | Corridas completadas={len(resultados)} | OOF guardados en {OOF_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
