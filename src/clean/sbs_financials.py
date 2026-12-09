"""
sbs_financials.py
Limpieza contable y cálculo de ratios financieros oficiales SBS (sin fuga de datos).

Correcciones respecto al pipeline legacy:
1. Homologación unificada mediante `entity_catalog.py` (64 entity_id canónicos en las
   4 tipologías: Banco, Financiera, Caja Municipal, Caja Rural).
2. Desacumulación exacta de cuentas del Estado de Resultados (YTD -> flujo mensual -> LTM 12m),
   eliminando el diente de sierra artificial de enero-noviembre en ROE, ROA y eficiencia.
3. Integración de `rcg_oficial` desde `sbs_anual_indicadores.parquet` con rezago estricto
   (cierre diciembre año Y-1 aplicado únicamente a los meses del año Y).
4. Prohibición estricta de `.bfill()`, `.ffill()` e imputaciones globales: los `NaN` genuinos
   se conservan intactos para imputarse dentro de cada fold en la Fase 3.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.clean.entity_catalog import resolver_entidad
from src.config import (
    FINANCIALS_CLEAN_PATH,
    RAW_ER_PATH,
    RAW_ESF_PATH,
    SBS_ANUAL_INDICADORES_PATH,
)
from src.data_sbs_ratios import formatear_periodo

logger = logging.getLogger(__name__)

CUENTAS_ER_YTD: tuple[str, ...] = (
    "RESULTADO_NETO_DEL_EJERCICIO",
    "INGRESOS_FINANCIEROS",
    "MARGEN_FINANCIERO_BRUTO",
    "INGRESOS_POR_SERVICIOS_FINANCIEROS",
    "GASTOS_POR_SERVICIOS_FINANCIEROS",
    "GASTOS_ADMINISTRATIVOS",
)

COLUMNAS_RATIOS_FINALES: list[str] = [
    "patrimonio_activo",
    "apalancamiento",
    "rcg_oficial",
    "morosidad",
    "cartera_alto_riesgo",
    "cobertura_provisiones",
    "ratio_cobranza_judicial",
    "roe_ltm",
    "roa_ltm",
    "margen_financiero_ltm",
    "eficiencia_operativa_ltm",
    "liquidez_mn",
    "liquidez_me",
    "dolarizacion_creditos",
    "dolarizacion_depositos",
    "tamano_log_activo",
    "tamano_log_creditos",
]


def _calcular_ltm_por_entidad(df: pd.DataFrame) -> pd.DataFrame:
    """
    Desacumula cuentas YTD del ER dentro de cada `(entity_id, anio)` y calcula
    flujos móviles de 12 meses continuos (LTM) y saldos promedio de 12 meses.
    """
    df = df.sort_values(["entity_id", "periodo"]).reset_index(drop=True)
    df["indice_mes"] = df["anio"] * 12 + df["mes"]

    g_ent = df.groupby("entity_id", sort=False)
    prev_anio = g_ent["anio"].shift(1)
    prev_mes = g_ent["mes"].shift(1)
    es_consecutivo_mismo_anio = (df["anio"] == prev_anio) & (df["mes"] == prev_mes + 1)
    ventana_12m_continua = (df["indice_mes"] - g_ent["indice_mes"].shift(11)) == 11

    cols_extra: dict[str, pd.Series] = {}
    for col in CUENTAS_ER_YTD:
        ytd_prev = g_ent[col].shift(1)
        flujo_mes = pd.Series(
            np.where(
                df["mes"] == 1,
                df[col],
                np.where(es_consecutivo_mismo_anio, df[col] - ytd_prev, np.nan),
            ),
            index=df.index,
            dtype="float64",
        )
        ltm = (
            flujo_mes.groupby(df["entity_id"], sort=False)
            .rolling(12, min_periods=12)
            .sum()
            .reset_index(level=0, drop=True)
        )
        cols_extra[f"{col}_ltm"] = ltm.where(ventana_12m_continua, np.nan)

    pat_prom_12m = (
        df.groupby("entity_id", sort=False)["PATRIMONIO"]
        .rolling(12, min_periods=12)
        .mean()
        .reset_index(level=0, drop=True)
        .where(ventana_12m_continua, np.nan)
    )
    act_prom_12m = (
        df.groupby("entity_id", sort=False)["TOTAL_ACTIVO"]
        .rolling(12, min_periods=12)
        .mean()
        .reset_index(level=0, drop=True)
        .where(ventana_12m_continua, np.nan)
    )

    cols_extra["patrimonio_promedio_12m"] = pat_prom_12m
    cols_extra["activo_promedio_12m"] = act_prom_12m
    return pd.concat([df, pd.DataFrame(cols_extra, index=df.index)], axis=1)


def _cargar_rcg_anual_rezagado(anual_path: Path) -> pd.DataFrame:
    """
    Carga el Ratio de Capital Global oficial de `sbs_anual_indicadores.parquet`
    desplazando `anio -> anio_aplicacion = anio + 1` para evitar toda fuga temporal.
    """
    if not anual_path.exists():
        logger.warning("No existe %s; `rcg_oficial` quedará como NaN.", anual_path)
        return pd.DataFrame(columns=["entity_id", "anio", "rcg_oficial", "anio_rcg_origen"])

    df_anual = pd.read_parquet(
        anual_path,
        columns=["anio", "tipo_sbs", "entidad_raw", "rcg_pct"],
    )
    mapeo = df_anual["entidad_raw"].apply(resolver_entidad).apply(pd.Series)
    df_anual = pd.concat([df_anual, mapeo[["incluida", "entity_id"]]], axis=1)
    df_anual = df_anual[df_anual["incluida"] & df_anual["rcg_pct"].notna()].copy()

    # Cierre diciembre del año Y solo se conoce desde enero del año Y+1
    df_anual["anio_rcg_origen"] = df_anual["anio"].astype(int)
    df_anual["anio"] = df_anual["anio_rcg_origen"] + 1
    df_anual = (
        df_anual.rename(columns={"rcg_pct": "rcg_oficial"})
        .sort_values(["entity_id", "anio", "anio_rcg_origen"])
        .drop_duplicates(subset=["entity_id", "anio"], keep="last")
        .reset_index(drop=True)
    )
    assert not df_anual.duplicated(subset=["entity_id", "anio"]).any()
    return df_anual[["entity_id", "anio", "rcg_oficial", "anio_rcg_origen"]]


_COLS_ESF_REQUERIDAS = [
    "PERIODO",
    "ENTIDAD",
    "TOTAL_ACTIVO",
    "TOTAL_PASIVO",
    "PATRIMONIO",
    "VIGENTES",
    "REFINANCIADOS_Y_REESTRUCTURADOS",
    "ATRASADOS",
    "VIGENTES_ME",
    "REFINANCIADOS_Y_REESTRUCTURADOS_ME",
    "ATRASADOS_ME",
    "PROVISIONES_A_CR",
    "EN_COBRANZA_JUDICIAL",
    "DISPONIBLE_MN",
    "DISPONIBLE_ME",
    "OBLIGACIONES_CON_EL_PUBLICO",
    "OBLIGACIONES_CON_EL_PUBLICO_MN",
    "OBLIGACIONES_CON_EL_PUBLICO_ME",
]

_COLS_ER_REQUERIDAS = [
    "PERIODO",
    "ENTIDAD",
    *CUENTAS_ER_YTD,
]


def construir_financials_limpios(
    esf_path: Path = RAW_ESF_PATH,
    er_path: Path = RAW_ER_PATH,
    anual_path: Path = SBS_ANUAL_INDICADORES_PATH,
    output_path: Path = FINANCIALS_CLEAN_PATH,
) -> pd.DataFrame:
    """Construye y guarda `data/processed/sbs_financials_clean.parquet` sin imputaciones globales."""
    logger.info("Cargando estados financieros crudos SBS (ESF y ER)...")
    df_esf = pd.read_csv(esf_path, encoding="utf-8-sig", usecols=_COLS_ESF_REQUERIDAS, low_memory=False)
    df_er = pd.read_csv(er_path, encoding="utf-8-sig", usecols=_COLS_ER_REQUERIDAS, low_memory=False)

    df = pd.merge(df_esf, df_er, on=["PERIODO", "ENTIDAD"], how="inner", suffixes=("", "_er"))
    df["ENTIDAD"] = df["ENTIDAD"].astype(str).str.strip()
    df["periodo"] = df["PERIODO"].apply(formatear_periodo)
    df = df.dropna(subset=["periodo"]).copy()

    # Homologar entidades únicas antes de expandir al dataframe completo
    unicas = df["ENTIDAD"].unique().tolist()
    tabla_mapeo = pd.DataFrame([resolver_entidad(e) for e in unicas]).rename(
        columns={"entidad_raw": "ENTIDAD"}
    )
    df = df.merge(tabla_mapeo, on="ENTIDAD", how="left")
    df = df[df["incluida"]].copy()

    df["anio"] = df["periodo"].str.slice(0, 4).astype(int)
    df["mes"] = df["periodo"].str.slice(5, 7).astype(int)
    df = df.sort_values(["entity_id", "periodo"]).reset_index(drop=True)

    duplicados = df.duplicated(subset=["entity_id", "periodo"], keep=False)
    if duplicados.any():
        muestra = df.loc[duplicados, ["entity_id", "periodo", "ENTIDAD"]].head(10).to_dict("records")
        raise RuntimeError(f"Se detectaron duplicados (entity_id, periodo) tras homologación: {muestra}")

    df = _calcular_ltm_por_entidad(df)

    # Denominadores contables positivos seguros
    activo_pos = df["TOTAL_ACTIVO"].where(df["TOTAL_ACTIVO"] > 0, np.nan)
    patrimonio_pos = df["PATRIMONIO"].where(df["PATRIMONIO"] > 0, np.nan)

    # Créditos directos totales = Vigentes + Refinanciados/Reestructurados + Atrasados
    vig = df["VIGENTES"].clip(lower=0)
    ref = df["REFINANCIADOS_Y_REESTRUCTURADOS"].clip(lower=0)
    atr = df["ATRASADOS"].clip(lower=0)
    alguna_cartera = vig.notna() | ref.notna() | atr.notna()
    creditos_directos = (vig.fillna(0.0) + ref.fillna(0.0) + atr.fillna(0.0)).where(alguna_cartera, np.nan)
    creditos_directos = creditos_directos.where(creditos_directos > 0, np.nan)

    vig_me = df["VIGENTES_ME"].clip(lower=0)
    ref_me = df["REFINANCIADOS_Y_REESTRUCTURADOS_ME"].clip(lower=0)
    atr_me = df["ATRASADOS_ME"].clip(lower=0)
    alguna_me = vig_me.notna() | ref_me.notna() | atr_me.notna()
    creditos_directos_me = (vig_me.fillna(0.0) + ref_me.fillna(0.0) + atr_me.fillna(0.0)).where(alguna_me, np.nan)

    atrasados_pos = df["ATRASADOS"].where(df["ATRASADOS"] > 0, np.nan)
    ob_pub_mn_pos = df["OBLIGACIONES_CON_EL_PUBLICO_MN"].where(df["OBLIGACIONES_CON_EL_PUBLICO_MN"] > 0, np.nan)
    ob_pub_me_pos = df["OBLIGACIONES_CON_EL_PUBLICO_ME"].where(df["OBLIGACIONES_CON_EL_PUBLICO_ME"] > 0, np.nan)
    ob_pub_pos = df["OBLIGACIONES_CON_EL_PUBLICO"].where(df["OBLIGACIONES_CON_EL_PUBLICO"] > 0, np.nan)

    pat_prom_pos = df["patrimonio_promedio_12m"].where(df["patrimonio_promedio_12m"] > 0, np.nan)
    act_prom_pos = df["activo_promedio_12m"].where(df["activo_promedio_12m"] > 0, np.nan)
    ing_fin_ltm_pos = df["INGRESOS_FINANCIEROS_ltm"].where(df["INGRESOS_FINANCIEROS_ltm"] > 0, np.nan)
    ing_oper_ltm = (
        df["MARGEN_FINANCIERO_BRUTO_ltm"]
        + df["INGRESOS_POR_SERVICIOS_FINANCIEROS_ltm"]
        - df["GASTOS_POR_SERVICIOS_FINANCIEROS_ltm"]
    )
    ing_oper_ltm_pos = ing_oper_ltm.where(ing_oper_ltm > 0, np.nan)

    # Ratios financieros oficiales (manteniendo NaN reales; sin .bfill() ni medianas)
    df_out = pd.DataFrame({
        "entity_id": df["entity_id"].astype(str),
        "nombre_canonico": df["nombre_canonico"].astype(str),
        "entidad_raw": df["ENTIDAD"].astype(str),
        "tipo_entidad": df["tipo_entidad"].astype(str),
        "tipo_entidad_vigente": df["tipo_entidad_vigente"].astype(str),
        "periodo": df["periodo"].astype(str),
        "anio": df["anio"].astype(int),
        "mes": df["mes"].astype(int),
        # Solvencia / apalancamiento
        "patrimonio_activo": df["PATRIMONIO"] / activo_pos,
        "apalancamiento": df["TOTAL_PASIVO"] / patrimonio_pos,
        # Calidad de cartera (%)
        "morosidad": (atr / creditos_directos) * 100.0,
        "cartera_alto_riesgo": ((atr + ref.fillna(0.0)) / creditos_directos) * 100.0,
        "cobertura_provisiones": (df["PROVISIONES_A_CR"].abs() / atrasados_pos) * 100.0,
        "ratio_cobranza_judicial": (df["EN_COBRANZA_JUDICIAL"].clip(lower=0) / creditos_directos) * 100.0,
        # Rentabilidad y eficiencia LTM (%)
        "roe_ltm": (df["RESULTADO_NETO_DEL_EJERCICIO_ltm"] / pat_prom_pos) * 100.0,
        "roa_ltm": (df["RESULTADO_NETO_DEL_EJERCICIO_ltm"] / act_prom_pos) * 100.0,
        "margen_financiero_ltm": (df["MARGEN_FINANCIERO_BRUTO_ltm"] / ing_fin_ltm_pos) * 100.0,
        "eficiencia_operativa_ltm": (df["GASTOS_ADMINISTRATIVOS_ltm"] / ing_oper_ltm_pos) * 100.0,
        # Liquidez y estructura
        "liquidez_mn": df["DISPONIBLE_MN"].clip(lower=0) / ob_pub_mn_pos,
        "liquidez_me": df["DISPONIBLE_ME"].clip(lower=0) / ob_pub_me_pos,
        "dolarizacion_creditos": (creditos_directos_me / creditos_directos) * 100.0,
        "dolarizacion_depositos": (df["OBLIGACIONES_CON_EL_PUBLICO_ME"].clip(lower=0) / ob_pub_pos) * 100.0,
        "tamano_log_activo": np.log1p(activo_pos),
        "tamano_log_creditos": np.log1p(creditos_directos),
    })

    # Integración rezagada de RCG oficial (cierre dic Y-1 -> meses del año Y)
    df_rcg = _cargar_rcg_anual_rezagado(anual_path)
    df_out = df_out.merge(df_rcg, on=["entity_id", "anio"], how="left")

    # Verificación estricta de no-fuga en rcg_oficial
    rcg_validos = df_out["anio_rcg_origen"].notna()
    if rcg_validos.any():
        assert (df_out.loc[rcg_validos, "anio_rcg_origen"] == df_out.loc[rcg_validos, "anio"] - 1).all()

    cols_ordenadas = [
        "entity_id",
        "nombre_canonico",
        "entidad_raw",
        "tipo_entidad",
        "tipo_entidad_vigente",
        "periodo",
        "anio",
        "mes",
        "anio_rcg_origen",
        *COLUMNAS_RATIOS_FINALES,
    ]
    df_out = df_out[cols_ordenadas].sort_values(["entity_id", "periodo"]).reset_index(drop=True)
    df_out[COLUMNAS_RATIOS_FINALES] = df_out[COLUMNAS_RATIOS_FINALES].replace([np.inf, -np.inf], np.nan)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_parquet(output_path, index=False)

    logger.info(
        "sbs_financials_clean guardado en %s: %d filas, %d entity_id, rango [%s -> %s].",
        output_path,
        len(df_out),
        df_out["entity_id"].nunique(),
        df_out["periodo"].min(),
        df_out["periodo"].max(),
    )
    return df_out


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    df = construir_financials_limpios()
    bcp_24 = df[(df["entity_id"] == "BANCO_CREDITO") & (df["periodo"].isin(["2024-01", "2024-06", "2024-12"]))]
    print(
        f"OK | Filas={len(df)} | Entidades={df['entity_id'].nunique()} | "
        f"Rango=[{df['periodo'].min()} -> {df['periodo'].max()}] | "
        f"Tipologías={df.groupby('tipo_entidad')['entity_id'].nunique().to_dict()}"
    )
    print("\nVerificación BCP 2024 (ROE/ROA LTM y RCG rezagado):")
    print(
        bcp_24[["periodo", "roe_ltm", "roa_ltm", "morosidad", "cobertura_provisiones", "rcg_oficial", "anio_rcg_origen"]]
        .round(4)
        .to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
