"""
Pruebas de integridad de artefactos finales, reportes, notebooks y renderizado de `app.py`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.clean.entity_catalog import TIPOLOGIAS_VALIDAS
from src.config import (
    BCRP_MACRO_PATH,
    FINANCIALS_CLEAN_PATH,
    PANEL_MODEL_PATH,
    REPORTS_DIR,
    TARGET_CLEAN_PATH,
    X_SEQ_RAW_PATH,
)


def test_artefactos_pipeline_y_entregables_existen():
    rutas_requeridas = [
        Path("run_pipeline.py"),
        Path("app.py"),
        Path("README.md"),
        TARGET_CLEAN_PATH,
        FINANCIALS_CLEAN_PATH,
        BCRP_MACRO_PATH,
        PANEL_MODEL_PATH,
        X_SEQ_RAW_PATH,
        REPORTS_DIR / "metricas_globales.csv",
        REPORTS_DIR / "metricas_globales.json",
        REPORTS_DIR / "metricas_por_tipologia.csv",
        REPORTS_DIR / "metricas_por_periodo.csv",
        REPORTS_DIR / "matrices_confusion.json",
        REPORTS_DIR / "feature_importance.csv",
        REPORTS_DIR / "INFORME_FINAL.md",
        REPORTS_DIR / "figures" / "comparativa_expanding_vs_rolling.png",
        REPORTS_DIR / "figures" / "comparativa_por_tipologia.png",
        REPORTS_DIR / "figures" / "evolucion_temporal_macro_f1.png",
        REPORTS_DIR / "figures" / "feature_importance_top15.png",
        Path("notebooks/01_eda_fuentes_y_limpieza.ipynb"),
        Path("notebooks/02_ingenieria_y_validacion_temporal.ipynb"),
        Path("notebooks/03_comparacion_modelos_y_limitaciones.ipynb"),
    ]
    for ruta in rutas_requeridas:
        assert ruta.exists(), f"Falta artefacto obligatorio: {ruta}"


def test_consistencia_metricas_globales_y_tipologias():
    df_g = pd.read_csv(REPORTS_DIR / "metricas_globales.csv")
    df_t = pd.read_csv(REPORTS_DIR / "metricas_por_tipologia.csv")

    assert len(df_g) == 32
    assert not df_g[["macro_f1", "balanced_accuracy", "cohen_kappa_quadratic"]].isna().any().any()
    assert set(df_g["esquema"].unique()) == {"expanding", "rolling"}
    assert set(df_g["regimen"].unique()) == {"fundamentales", "completo"}
    assert "Consenso_4Familias" in set(df_g["modelo"])

    assert set(df_t["tipo_entidad"].unique()) == set(TIPOLOGIAS_VALIDAS)
    with open(REPORTS_DIR / "metricas_globales.json", "r", encoding="utf-8") as fh:
        data_json = json.load(fh)
    assert len(data_json) == 32


def test_app_py_sin_referencias_legacy_y_renderiza_sin_errores():
    contenido = Path("app.py").read_text(encoding="utf-8")
    assert re.search(r"\bsrc\.model\b", contenido) is None, "Import legacy src.model encontrado en app.py"
    prohibidos = ("CLASIFICACIONES_PATH", "modelo_riesgo_", "profesor", "use_container_width")
    for p in prohibidos:
        assert p not in contenido, f"Referencia legacy prohibida encontrada en app.py: {p!r}"

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception, f"Excepción al renderizar app.py: {at.exception}"
    assert len(at.tabs) == 5
