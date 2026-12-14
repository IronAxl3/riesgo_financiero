"""
Pruebas unitarias e integración local para la capa de extracción oficial (`src/extract/`).
"""

from __future__ import annotations

import warnings
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from src.extract.bcrp_macro import COLUMNAS_MACRO
from src.extract.sbs_anual_parser import consolidar_indicadores_anuales
from src.extract.sbs_clasificaciones import (
    COLUMNAS_SALIDA,
    diagnosticar_respuesta_sbs,
    inspeccionar_formulario_aspnet,
    parsear_corte_clasificaciones,
)


def test_diagnosticar_respuesta_waf_incapsula():
    resp = Mock()
    resp.status_code = 200
    resp.url = "https://www.sbs.gob.pe/app/iece/paginas/MostrarResumenClasificaciones.aspx"
    resp.request = Mock(url=resp.url)
    resp.headers = {"Content-Type": "text/html"}
    payload = (
        '<html><head><META NAME="robots" CONTENT="noindex,nofollow">'
        '<script src="/_Incapsula_Resource?SWJIYLWA=abc"></script><body></body></html>'
    )
    resp.text = payload
    resp.content = payload.encode("utf-8")
    resp.cookies = []

    diag = diagnosticar_respuesta_sbs(resp)
    assert diag["bloqueo_waf"] is True
    assert "Incapsula" in diag["motivo"]
    assert diag["status_code"] == 200


def test_inspeccionar_formulario_aspnet_y_parseo_html(tmp_path: Path):
    html_form = """
    <html><body>
      <form method="post" action="MostrarResumenClasificaciones.aspx">
        <input type="hidden" name="__VIEWSTATE" value="VS123" />
        <input type="hidden" name="__VIEWSTATEGENERATOR" value="GEN45" />
        <input type="hidden" name="__EVENTVALIDATION" value="EV999" />
        <select name="ctl00$cphContenido$ddlPeriodo" id="ddlPeriodo">
          <option value="2011-09">Setiembre 2011</option>
          <option value="2012-03">Marzo 2012</option>
          <option value="2012-06">Junio 2012</option>
          <option value="2025-09">Setiembre 2025</option>
        </select>
        <input type="submit" name="btnConsultar" value="Consultar" />
      </form>
    </body></html>
    """
    info = inspeccionar_formulario_aspnet(html_form)
    assert info["campos_ocultos"]["__VIEWSTATE"] == "VS123"
    assert info["campos_ocultos"]["__VIEWSTATEGENERATOR"] == "GEN45"
    assert info["campos_ocultos"]["__EVENTVALIDATION"] == "EV999"
    periodos = [o["periodo"] for o in info["selector_periodos"]["opciones_semestrales"]]
    assert periodos == ["2012-03", "2025-09"]

    html_corte = """
    <html><body>
      <p>Fecha de información: 31/03/2024</p>
      <table>
        <tr>
          <th>Empresa</th>
          <th>Apoyo & Asociados</th>
          <th>Class & Asociados</th>
          <th>PCR</th>
        </tr>
        <tr><td>EMPRESAS BANCARIAS</td><td></td><td></td><td></td></tr>
        <tr><td>Banco de Crédito</td><td>A+</td><td>A+</td><td>-</td></tr>
        <tr><td>CAJAS MUNICIPALES</td><td></td><td></td><td></td></tr>
        <tr><td>CMAC Arequipa</td><td>A-</td><td></td><td>A</td></tr>
      </table>
    </body></html>
    """
    archivo = tmp_path / "2024-03.html"
    archivo.write_text(html_corte, encoding="utf-8")

    df = parsear_corte_clasificaciones(archivo)
    assert list(df.columns) == COLUMNAS_SALIDA
    assert len(df) == 4
    assert set(df["periodo"]) == {"2024-03"}
    assert set(df["tipo_entidad_raw"]) == {"EMPRESAS BANCARIAS", "CAJAS MUNICIPALES"}
    assert set(df["clasificadora"]) == {"Apoyo & Asociados", "Class & Asociados", "PCR"}
    assert set(df["fecha_informacion"]) == {"31/03/2024"}


def test_sbs_anual_parser_cubre_56_archivos_sin_totales(tmp_path: Path):
    salida = tmp_path / "sbs_anual_test.parquet"
    df = consolidar_indicadores_anuales(output_path=salida)

    assert salida.exists()
    assert set(df["anio"].unique()) == set(range(2012, 2026))
    assert set(df["tipo_sbs"].unique()) == {"Banco", "Financiera", "Caja_Municipal", "Caja_Rural"}
    assert not df["entidad_raw"].str.upper().str.startswith(("TOTAL", "PROMEDIO")).any()
    assert df["rcg_pct"].dropna().between(5.0, 500.0).all()
    assert df["rcg_pct"].isna().mean() < 0.05


def test_modulos_extraccion_activos_y_legacy_eliminados():
    import importlib
    from src.extract.sbs_anual_download import TIPOS_SBS

    assert not Path("src/data_bcrp.py").exists()
    assert not Path("src/data_sbs_anual.py").exists()
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("src.data_bcrp")

    mod_bcrp = importlib.import_module("src.extract.bcrp_macro")
    assert list(mod_bcrp.COLUMNAS_MACRO) == COLUMNAS_MACRO
    assert set(TIPOS_SBS.keys()) == {"Banco", "Financiera", "Caja_Municipal", "Caja_Rural"}


def test_bcrp_macro_parquet_sin_clipping_ni_bfill():
    df = pd.read_parquet("data/processed/bcrp_macro.parquet")
    assert list(df.columns) == ["periodo"] + COLUMNAS_MACRO
    assert df["periodo"].min() == "2010-01"
    assert df["pbi_real"].min() < -30.0
    assert df["pbi_real"].max() > 40.0
    assert df["tasa_referencia"].notna().sum() >= 190
    assert df["embig_peru"].notna().sum() >= 190
