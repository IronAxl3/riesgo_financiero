"""
Pruebas unitarias y de integridad contable/anti-leakage para la Fase 2 (`src/clean/`).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from src.clean.entity_catalog import resolver_entidad
from src.clean.target_consolidation import (
    consolidar_target_desde_df,
    estandarizar_calificacion_sbs,
    generar_reporte_target_y_match,
)
from src.config import FINANCIALS_CLEAN_PATH, SBS_ANUAL_INDICADORES_PATH, inferir_tipo_entidad


def test_config_corrige_banco_financiero_y_sin_fallback():
    assert inferir_tipo_entidad("Banco Financiero") == "Banco"
    assert inferir_tipo_entidad("B. Financiero") == "Banco"
    assert inferir_tipo_entidad("Compartamos Financiera") == "Financiera"
    assert inferir_tipo_entidad("Compartamos Banco") == "Banco"

    res = resolver_entidad("Banco Financiero")
    assert res["incluida"] is True
    assert res["entity_id"] == "BANCO_PICHINCHA"
    assert res["tipo_entidad"] == "Banco"

    with pytest.raises(ValueError):
        inferir_tipo_entidad("Entidad Fantasma XYZ")


def test_cadenas_societarias_y_exclusiones():
    assert resolver_entidad("Banco HSBC")["entity_id"] == "BANCO_GNB"
    assert resolver_entidad("Banco GNB")["entity_id"] == "BANCO_GNB"

    assert resolver_entidad("Banco Azteca")["entity_id"] == "BANCO_ALFIN"
    assert resolver_entidad("Alfin Banco")["entity_id"] == "BANCO_ALFIN"

    comp_fin = resolver_entidad("Compartamos Financiera")
    comp_bco = resolver_entidad("Compartamos Banco")
    assert comp_fin["entity_id"] == comp_bco["entity_id"] == "COMPARTAMOS"
    assert comp_fin["tipo_entidad_vigente"] == "Financiera"
    assert comp_bco["tipo_entidad_vigente"] == "Banco"

    cred_cr = resolver_entidad("CRAC Credinka")
    cred_fn = resolver_entidad("Financiera Credinka")
    assert cred_cr["entity_id"] == cred_fn["entity_id"] == "CREDINKA"
    assert cred_cr["tipo_entidad_vigente"] == "Caja Rural"
    assert cred_fn["tipo_entidad_vigente"] == "Financiera"

    cen_bco = resolver_entidad("Banco Cencosud")
    cen_cat = resolver_entidad("CAJA CAT PERU")
    cen_sco = resolver_entidad("CRAC Cencosud Scotia")
    assert cen_bco["entity_id"] == cen_cat["entity_id"] == cen_sco["entity_id"] == "CRAC_CENCOSUD_SCOTIA"
    assert cen_bco["tipo_entidad_vigente"] == "Banco"
    assert cen_sco["tipo_entidad_vigente"] == "Caja Rural"

    assert resolver_entidad("Financiera Uno")["entity_id"] == "FINANCIERA_OH"
    assert resolver_entidad("Financiera Oh!")["entity_id"] == "FINANCIERA_OH"

    sc_fin = resolver_entidad("Financiera Santander Consumer S.A.")
    sc_bco = resolver_entidad("Santander Consumer Bank S.A")
    assert sc_fin["entity_id"] == sc_bco["entity_id"] == "SANTANDER_CONSUMER"
    assert sc_fin["tipo_entidad_vigente"] == "Financiera"
    assert sc_bco["tipo_entidad_vigente"] == "Banco"

    for excluida in (
        "Banco de Crédito Oficina Perú",
        "COFIDE",
        "Agrobanco",
        "Edpyme Raíz",
        "America Factoring",
        "La Positiva Seguros",
    ):
        assert resolver_entidad(excluida)["incluida"] is False


def test_sbs_financials_clean_bcp_2024_y_cero_leakage():
    df = pd.read_parquet(FINANCIALS_CLEAN_PATH)
    anual = pd.read_parquet(SBS_ANUAL_INDICADORES_PATH)

    assert not df.duplicated(subset=["entity_id", "periodo"]).any()
    assert set(df["tipo_entidad"].unique()) == {"Banco", "Financiera", "Caja Municipal", "Caja Rural"}

    bcp_24 = df[(df["entity_id"] == "BANCO_CREDITO") & (df["periodo"].isin(["2024-01", "2024-06", "2024-12"]))]
    assert len(bcp_24) == 3
    assert bcp_24["roe_ltm"].between(19.0, 23.0).all()

    bcp_dic24 = bcp_24[bcp_24["periodo"] == "2024-12"].iloc[0]
    assert np.isclose(bcp_dic24["cobertura_provisiones"], 162.4892, atol=0.1)

    # Cero leakage: 2012 sin RCG previo y 2024 usa exactamente RCG de dic-2023
    assert df[df["anio"] == 2012]["rcg_oficial"].isna().all()
    rcg_bcp_2023 = float(
        anual[(anual["anio"] == 2023) & (anual["entidad_raw"].str.contains("Crédito", case=False))]["rcg_pct"].iloc[0]
    )
    assert np.allclose(
        df[(df["entity_id"] == "BANCO_CREDITO") & (df["anio"] == 2024)]["rcg_oficial"].to_numpy(),
        rcg_bcp_2023,
    )


def test_target_consolidation_regla_multiclasificadora_y_filtros():
    assert estandarizar_calificacion_sbs("A+ (pe)") == "A+"
    assert estandarizar_calificacion_sbs("CP-1") is None
    assert estandarizar_calificacion_sbs("En proceso") is None
    assert estandarizar_calificacion_sbs("-") is None

    df_raw = pd.DataFrame([
        {"periodo": "2024-03", "tipo_entidad_raw": "Bancos", "entidad_raw": "B. De Crédito del Perú", "clasificadora": "Apoyo", "clasificacion_raw": "A"},
        {"periodo": "2024-03", "tipo_entidad_raw": "Bancos", "entidad_raw": "Banco de Crédito", "clasificadora": "Moody's", "clasificacion_raw": "A-"},
        {"periodo": "2024-03", "tipo_entidad_raw": "Bancos", "entidad_raw": "BCP", "clasificadora": "PCR", "clasificacion_raw": "B+"},
        {"periodo": "2024-03", "tipo_entidad_raw": "Bancos", "entidad_raw": "BCP", "clasificadora": "Class", "clasificacion_raw": "En proceso"},
        {"periodo": "2024-03", "tipo_entidad_raw": "Bancos", "entidad_raw": "BCP", "clasificadora": "JCR", "clasificacion_raw": "-"},
        {"periodo": "2024-03", "tipo_entidad_raw": "Seguros", "entidad_raw": "Rimac Seguros", "clasificadora": "Apoyo", "clasificacion_raw": "A"},
        {"periodo": "2024-03", "tipo_entidad_raw": "Cajas Rurales", "entidad_raw": "CRAC Incasur", "clasificadora": "PCR", "clasificacion_raw": "C-"},
    ])

    df_clean = consolidar_target_desde_df(df_raw)
    assert len(df_clean) == 2

    bcp = df_clean[df_clean["entity_id"] == "BANCO_CREDITO"].iloc[0]
    assert bcp["rating_conservador"] == "B+"
    assert bcp["rating_mediana"] == "A-"
    assert bcp["n_clasificadoras"] == 3
    assert bcp["dispersion_clasificadoras"] == 2

    df_fin = pd.read_parquet(FINANCIALS_CLEAN_PATH, columns=["entity_id", "periodo"])
    rep = generar_reporte_target_y_match(df_clean, df_fin)
    assert rep["tasa_match_pct"] == 100.0
    assert rep["entidades_no_matcheadas"] == []


def test_data_sbs_target_sintetico_desactivado():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        from src import data_sbs_target

    with pytest.raises(RuntimeError):
        data_sbs_target.evaluar_secuencia_camel_sbs()
    with pytest.raises(RuntimeError):
        data_sbs_target.obtener_clasificaciones_sbs()
