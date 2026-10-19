"""
data_sbs_ratios.py
Procesa los estados financieros históricos reales de la SBS (ESF y ER)
filtrando exclusivamente las entidades cubiertas por el Fondo de Seguro de Depósitos (FSD)
y calculando los 6 ratios microeconómicos con fórmulas contables SBS y fechas YYYY-MM.
"""

import logging
import numpy as np
import pandas as pd

from src.config import (
    FEATURES_MICRO,
    RATIOS_PATH,
    RAW_ER_PATH,
    RAW_ESF_PATH,
    inferir_tipo_entidad,
)

logger = logging.getLogger(__name__)

PROCESSED_PATH = RATIOS_PATH

_MESES_MAP = {
    "Ene": 1, "Feb": 2, "Mar": 3, "Abr": 4, "May": 5, "Jun": 6,
    "Jul": 7, "Ago": 8, "Set": 9, "Sep": 9, "Oct": 10, "Nov": 11, "Dic": 12,
}

# Límites de dominio financiero (winsorización / acotado de outliers extremos)
_BOUNDS = {
    "morosidad":   (0.0, 100.0),   # Porcentaje de cartera atrasada [0%, 100%]
    "liquidez_mn": (0.0, 5.0),     # Ratio de liquidez en MN [0, 5x]
    "liquidez_me": (0.0, 5.0),     # Ratio de liquidez en ME [0, 5x]
    "solvencia":   (-0.5, 1.0),    # Patrimonio / Activo Total [-50%, 100%]
    "roe":         (-1.0, 1.0),    # Resultado Neto / Patrimonio [-100%, 100%]
    "roa":         (-0.5, 0.5),    # Resultado Neto / Activo Total [-50%, 50%]
}

# Filas contables duplicadas ("Oficina Perú") y bancos mayoristas/corporativos sin cobertura minorista activa del FSD
_EXCLUIR_SIN_COBERTURA_FSD = {
    "Banco de Crédito Oficina Perú",
    "Interbank Oficina Perú",
    "Scotiabank Oficina Perú",
    "BANK OF CHINA (PERU)",
    "BCI Perú",
    "Banco ICBC",
    "Deutsche Bank",
    "Financiera Santander Consumer S.A.",
}


def formatear_periodo(p: object) -> str | float:
    """Convierte 'Jul-2010' o '2010-7' al estándar ISO ordenable 'YYYY-MM' ('2010-07')."""
    if pd.isna(p):
        return np.nan
    s = str(p).strip()
    try:
        partes = s.replace(".", "-").split("-")
        if len(partes) != 2:
            return np.nan
        p0, p1 = partes[0].strip(), partes[1].strip()
        if p0.isdigit() and len(p0) == 4:
            anio = int(p0)
            mes = int(p1) if p1.isdigit() else _MESES_MAP.get(p1[:3].capitalize(), 0)
        else:
            mes = _MESES_MAP.get(p0[:3].capitalize(), 0)
            anio = int(p1)
        if 1990 <= anio <= 2100 and 1 <= mes <= 12:
            return f"{anio:04d}-{mes:02d}"
    except (ValueError, TypeError, AttributeError):
        return np.nan
    return np.nan


def obtener_ratios_sbs(forzar: bool = False) -> pd.DataFrame:
    """
    Extrae y limpia las 6 variables microeconómicas desde los CSV contables crudos,
    conservando únicamente las entidades financieras cubiertas por el
    Fondo de Seguro de Depósitos (FSD).
    """
    if PROCESSED_PATH.exists() and not forzar:
        logger.info("Cargando ratios SBS reales (entidades FSD) desde caché (%s).", PROCESSED_PATH)
        return pd.read_parquet(PROCESSED_PATH)

    logger.info("Procesando estados financieros SBS y filtrando entidades con cobertura FSD...")

    df_esf = pd.read_csv(RAW_ESF_PATH, encoding="utf-8-sig", low_memory=False)
    df_er = pd.read_csv(RAW_ER_PATH, encoding="utf-8-sig", low_memory=False)

    df = pd.merge(df_esf, df_er, on=["PERIODO", "ENTIDAD"], how="inner")
    df["ENTIDAD"] = df["ENTIDAD"].astype(str).str.strip()

    # 1. Eliminar filas duplicadas y bancos corporativos sin cobertura minorista del FSD
    df = df[~df["ENTIDAD"].isin(_EXCLUIR_SIN_COBERTURA_FSD)].copy()

    # 2. Filtrar estrictamente entidades cubiertas por el Fondo de Seguro de Depósitos (FSD):
    #    aquellas que registran aportes en PRIMAS_AL_FONDO_DE_SEGURO_DE_DEPOSITOS (> 0)
    primas_fsd_por_entidad = (
        df.groupby("ENTIDAD")["PRIMAS_AL_FONDO_DE_SEGURO_DE_DEPOSITOS"]
        .apply(lambda s: float(s.fillna(0).abs().sum()))
    )
    entidades_con_fsd = set(primas_fsd_por_entidad[primas_fsd_por_entidad > 0].index)
    n_excluidas = df["ENTIDAD"].nunique() - len(entidades_con_fsd)
    df = df[df["ENTIDAD"].isin(entidades_con_fsd)].copy()
    logger.info(
        "Filtro FSD aplicado: %d entidades cubiertas por el FSD conservadas (%d entidades sin FSD eliminadas).",
        len(entidades_con_fsd),
        n_excluidas,
    )

    # Denominadores contables SBS seguros (> 0 para evitar divisiones explosivas)
    activo_total = df["TOTAL_ACTIVO"].where(df["TOTAL_ACTIVO"] > 100.0, np.nan)
    patrimonio = df["PATRIMONIO"].where(df["PATRIMONIO"] > 100.0, np.nan)

    # Colocaciones brutas totales SBS = Vigentes + Refinanciados/Reestructurados + Atrasados
    creditos_brutos = (
        df["VIGENTES"].clip(lower=0).fillna(0)
        + df["REFINANCIADOS_Y_REESTRUCTURADOS"].clip(lower=0).fillna(0)
        + df["ATRASADOS"].clip(lower=0).fillna(0)
    )
    creditos_brutos = creditos_brutos.where(creditos_brutos > 100.0, np.nan)

    # Pasivos exigibles en MN y ME: Obligaciones con el público, o Pasivo Total como respaldo
    ob_mn = df["OBLIGACIONES_CON_EL_PUBLICO_MN"].where(
        df["OBLIGACIONES_CON_EL_PUBLICO_MN"] > 1000.0,
        df["TOTAL_PASIVO_MN"].where(df["TOTAL_PASIVO_MN"] > 1000.0, np.nan),
    )
    ob_me = df["OBLIGACIONES_CON_EL_PUBLICO_ME"].where(
        df["OBLIGACIONES_CON_EL_PUBLICO_ME"] > 1000.0,
        df["TOTAL_PASIVO_ME"].where(df["TOTAL_PASIVO_ME"] > 1000.0, np.nan),
    )

    morosidad = (df["ATRASADOS"].clip(lower=0) / creditos_brutos) * 100.0
    liquidez_mn = df["DISPONIBLE_MN"].clip(lower=0) / ob_mn
    liquidez_me = df["DISPONIBLE_ME"].clip(lower=0) / ob_me
    solvencia = df["PATRIMONIO"] / activo_total

    roe_raw = df["RESULTADO_NETO_DEL_EJERCICIO"] / patrimonio
    roe = np.where(
        (df["PATRIMONIO"] <= 0) & (df["RESULTADO_NETO_DEL_EJERCICIO"] < 0),
        -1.0,
        roe_raw,
    )
    roa = df["RESULTADO_NETO_DEL_EJERCICIO"] / activo_total

    empresas_limpias = df["ENTIDAD"]
    periodos_iso = df["PERIODO"].apply(formatear_periodo)
    prima_fsd_mes = df["PRIMAS_AL_FONDO_DE_SEGURO_DE_DEPOSITOS"].fillna(0).abs()

    df_final = pd.DataFrame({
        "empresa": empresas_limpias,
        "tipo_entidad": [inferir_tipo_entidad(e) for e in empresas_limpias],
        "periodo": periodos_iso,
        "morosidad": morosidad,
        "liquidez_mn": liquidez_mn,
        "liquidez_me": liquidez_me,
        "solvencia": solvencia,
        "roe": roe,
        "roa": roa,
        "prima_fsd": prima_fsd_mes,
    })

    df_final.dropna(subset=["periodo", "empresa"], inplace=True)
    df_final = (
        df_final.drop_duplicates(subset=["empresa", "periodo"], keep="last")
        .sort_values(["empresa", "periodo"])
        .reset_index(drop=True)
    )

    df_final[FEATURES_MICRO] = df_final[FEATURES_MICRO].replace([np.inf, -np.inf], np.nan)
    for col, (lo, hi) in _BOUNDS.items():
        df_final[col] = df_final[col].clip(lower=lo, upper=hi)

    df_final[FEATURES_MICRO] = (
        df_final.groupby("empresa", group_keys=False)[FEATURES_MICRO]
        .apply(lambda g: g.ffill().bfill())
    )
    for col in FEATURES_MICRO:
        mediana_tipo = df_final.groupby("tipo_entidad")[col].transform("median")
        df_final[col] = df_final[col].fillna(mediana_tipo).fillna(df_final[col].median())

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_parquet(PROCESSED_PATH, index=False)

    logger.info(
        "Ratios SBS (FSD) procesados: %d registros, %d entidades con FSD, rango [%s → %s].",
        len(df_final),
        df_final["empresa"].nunique(),
        df_final["periodo"].min(),
        df_final["periodo"].max(),
    )
    return df_final


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    df_prueba = obtener_ratios_sbs(forzar=True)
    print(df_prueba.groupby("tipo_entidad")["empresa"].nunique())
    print(df_prueba[FEATURES_MICRO].describe().T[["min", "mean", "std", "50%", "max"]])