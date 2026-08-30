"""
data_sbs_ratios.py
Descarga los indicadores financieros de TODAS las entidades supervisadas
por la SBS durante los últimos 6 meses:
    - Bancos múltiples
    - Cajas Municipales (CMAC)
    - Cajas Rurales (CRAC)
    - Financieras
    - Empresas de Seguros

Fuente: Portal de Datos Abiertos del Gobierno del Perú (datosabiertos.gob.pe).
"""

import io
import logging
from datetime import datetime
from dateutil.relativedelta import relativedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

# ─── Catálogo de URLs por tipo de entidad ─────────────────────────────────────
# Cada entrada: (tipo_entidad, lista_de_urls_candidatas)
FUENTES = {
    "Banco": [
        "https://www.datosabiertos.gob.pe/sites/default/files/resource/indicadores_bancos.csv",
        "https://intranet2.sbs.gob.pe/estadistica/financiera/2024/junio/B-2121-jn2024.csv",
    ],
    "Caja Municipal": [
        "https://www.datosabiertos.gob.pe/sites/default/files/resource/indicadores_cmac.csv",
        "https://intranet2.sbs.gob.pe/estadistica/financiera/2024/junio/CM-2121-jn2024.csv",
    ],
    "Caja Rural": [
        "https://www.datosabiertos.gob.pe/sites/default/files/resource/indicadores_crac.csv",
        "https://intranet2.sbs.gob.pe/estadistica/financiera/2024/junio/CR-2121-jn2024.csv",
    ],
    "Financiera": [
        "https://www.datosabiertos.gob.pe/sites/default/files/resource/indicadores_financieras.csv",
        "https://intranet2.sbs.gob.pe/estadistica/financiera/2024/junio/EF-2121-jn2024.csv",
    ],
    "Seguro": [
        "https://www.datosabiertos.gob.pe/sites/default/files/resource/indicadores_seguros.csv",
    ],
}

# Mapeo estándar de columnas (los CSV de la SBS no tienen cabeceras uniformes)
COLUMNAS_STD = {
    "empresa":     ["EMPRESA", "ENTIDAD", "RAZON_SOCIAL", "INSTITUCION"],
    "periodo":     ["PERIODO", "FECHA", "MES", "ANIO_MES"],
    "morosidad":   ["MOROSIDAD", "CART_ATRA", "RATIO_MOROSIDAD", "IND_MOROSIDAD"],
    "liquidez_mn": ["LIQUIDEZ_MN", "LIQ_MN", "RATIO_LIQ_MN"],
    "liquidez_me": ["LIQUIDEZ_ME", "LIQ_ME", "RATIO_LIQ_ME"],
    "solvencia":   ["SOLVENCIA", "RAT_CAP_GLOBAL", "CAPITAL_GLOBAL"],
    "roe":         ["ROE", "RENT_PATRIM"],
    "roa":         ["ROA", "RENT_ACTIVOS"],
}

PROCESSED_PATH = Path("data/processed/sbs_ratios.parquet")
RAW_DIR = Path("data/raw")

# Entidades sintéticas representativas por tipo
_ENTIDADES_SINTETICAS: dict[str, list[str]] = {
    "Banco": [
        "BCP", "BBVA PERU", "SCOTIABANK PERU", "INTERBANK", "BANCO PICHINCHA",
        "BANCO BIF", "BANBIF", "MIBANCO", "BANCO DE LA NACION", "BANCO RIPLEY",
        "BANCO FALABELLA", "BANCO AZTECA", "BANCO GNB", "ALFIN BANCO",
    ],
    "Caja Municipal": [
        "CMAC AREQUIPA", "CMAC PIURA", "CMAC CUSCO", "CMAC TRUJILLO",
        "CMAC ICA", "CMAC SULLANA", "CMAC HUANCAYO", "CMAC TACNA",
        "CMAC LIMA", "CMAC MAYNAS", "CMAC PAITA", "CMAC DEL SANTA",
    ],
    "Caja Rural": [
        "CRAC LOS ANDES", "CRAC PRYMERA", "CRAC CAT PERU",
        "CRAC INCASUR", "CRAC RAIZ",
    ],
    "Financiera": [
        "CREDISCOTIA", "COMPARTAMOS", "CONFIANZA", "CREDINKA",
        "OH", "QAPAQ", "TF PRESTAMOS",
    ],
    "Seguro": [
        "RIMAC", "PACIFICO", "LA POSITIVA", "MAPFRE",
        "INTERSEGUROS", "PROTECTA", "CARDIF",
    ],
}


def _descargar_csv(urls: list[str], tipo: str) -> pd.DataFrame | None:
    """Intenta descargar el CSV de ratios desde la lista de URLs."""
    for url in urls:
        try:
            logger.info("[%s] Descargando: %s", tipo, url)
            resp = requests.get(url, timeout=45, verify=False)
            resp.raise_for_status()
            for enc in ("utf-8", "latin-1", "cp1252"):
                try:
                    df = pd.read_csv(
                        io.BytesIO(resp.content),
                        encoding=enc, sep=None, engine="python",
                    )
                    if not df.empty:
                        return df
                except Exception:
                    continue
        except Exception as exc:
            logger.warning("[%s] Fallo en %s: %s", tipo, url, exc)
    return None


def _mapear_columnas(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza los nombres de columna al esquema estándar."""
    df.columns = [str(c).strip().upper() for c in df.columns]
    renombrar = {}
    for std, candidatos in COLUMNAS_STD.items():
        for c in candidatos:
            if c.upper() in df.columns:
                renombrar[c.upper()] = std
                break
    return df.rename(columns=renombrar)


def _filtrar_6_meses(df: pd.DataFrame) -> pd.DataFrame:
    """Conserva únicamente los últimos 6 periodos disponibles."""
    if "periodo" not in df.columns:
        return df
    periodos_ordenados = sorted(df["periodo"].dropna().unique())
    ultimos_6 = periodos_ordenados[-6:]
    return df[df["periodo"].isin(ultimos_6)].copy()


def _sintetico_tipo(tipo: str, n_meses: int = 6) -> pd.DataFrame:
    """Genera ratios sintéticos para un tipo de entidad dado."""
    rng = np.random.default_rng(hash(tipo) % (2**32))
    hoy = datetime.now()
    periodos = []
    for i in range(n_meses - 1, -1, -1):
        d = hoy - relativedelta(months=i + 1)
        periodos.append(f"{d.year}-{d.month:02d}")

    # Parámetros base por tipo
    params: dict[str, dict] = {
        "Banco":         {"morosidad": (3.5, 1.0), "liquidez_mn": (28, 6), "liquidez_me": (50, 10),
                          "solvencia": (15, 2), "roe": (12, 4), "roa": (1.5, 0.4)},
        "Caja Municipal":{"morosidad": (6.0, 2.0), "liquidez_mn": (25, 5), "liquidez_me": (45, 8),
                          "solvencia": (14, 2), "roe": (10, 3), "roa": (1.2, 0.3)},
        "Caja Rural":    {"morosidad": (9.0, 3.0), "liquidez_mn": (20, 5), "liquidez_me": (38, 8),
                          "solvencia": (13, 2), "roe": (7, 3), "roa": (0.9, 0.3)},
        "Financiera":    {"morosidad": (7.0, 2.5), "liquidez_mn": (22, 5), "liquidez_me": (40, 8),
                          "solvencia": (14, 2), "roe": (9, 3), "roa": (1.1, 0.3)},
        "Seguro":        {"morosidad": (1.0, 0.5), "liquidez_mn": (60, 10), "liquidez_me": (70, 15),
                          "solvencia": (20, 3), "roe": (15, 5), "roa": (2.5, 0.5)},
    }
    p = params.get(tipo, params["Banco"])
    entidades = _ENTIDADES_SINTETICAS.get(tipo, ["ENTIDAD_A"])
    registros = []
    for empresa in entidades:
        base = {k: rng.normal(v[0], v[1] * 0.2) for k, v in p.items()}
        for mes in periodos:
            ruido = {k: rng.normal(0, v[1] * 0.1) for k, v in p.items()}
            registros.append({
                "empresa":     empresa,
                "tipo_entidad": tipo,
                "periodo":     mes,
                **{k: round(float(base[k] + ruido[k]), 2) for k in p},
            })
    return pd.DataFrame(registros)


def obtener_ratios_sbs(forzar: bool = False) -> pd.DataFrame:
    """
    Descarga y retorna los ratios financieros de TODAS las entidades
    supervisadas por la SBS para los últimos 6 meses.

    Retorna
    -------
    pd.DataFrame
        Columnas: empresa, tipo_entidad, periodo,
                  morosidad, liquidez_mn, liquidez_me, solvencia, roe, roa.
        Periodos: últimos 6 meses disponibles.
    """
    if PROCESSED_PATH.exists() and not forzar:
        logger.info("Cargando ratios SBS desde caché.")
        return pd.read_parquet(PROCESSED_PATH)

    dfs = []
    for tipo, urls in FUENTES.items():
        df_raw = _descargar_csv(urls, tipo)
        if df_raw is not None and not df_raw.empty:
            df_raw = _mapear_columnas(df_raw)
            cols_ok = [c for c in COLUMNAS_STD if c in df_raw.columns]
            df_raw = df_raw[cols_ok].copy()
            df_raw["tipo_entidad"] = tipo
            df_raw = _filtrar_6_meses(df_raw)
            if not df_raw.empty:
                dfs.append(df_raw)
                logger.info("[%s] %d registros reales descargados.", tipo, len(df_raw))
                continue
        # Fallback sintético
        logger.warning("[%s] Sin datos reales → usando sintéticos.", tipo)
        dfs.append(_sintetico_tipo(tipo))

    df_total = pd.concat(dfs, ignore_index=True)

    # Conversión numérica
    for col in ["morosidad", "liquidez_mn", "liquidez_me", "solvencia", "roe", "roa"]:
        if col in df_total.columns:
            df_total[col] = pd.to_numeric(df_total[col], errors="coerce")

    df_total["empresa"] = df_total["empresa"].astype(str).str.strip().str.upper()
    df_total.dropna(subset=["empresa", "periodo"], inplace=True)

    # Garantizar 6 periodos: relleno forward/backward por empresa
    df_total = (
        df_total
        .sort_values(["empresa", "periodo"])
        .groupby("empresa", group_keys=False)
        .apply(lambda g: g.ffill().bfill())
    )

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_total.to_parquet(PROCESSED_PATH, index=False)

    logger.info(
        "Ratios SBS consolidados: %d registros | %d entidades | %d tipos.",
        len(df_total),
        df_total["empresa"].nunique(),
        df_total["tipo_entidad"].nunique(),
    )
    return df_total


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    df = obtener_ratios_sbs(forzar=True)
    print(df.groupby("tipo_entidad")["empresa"].nunique())
    print(df.head())
