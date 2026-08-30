"""
data_sbs_target.py
Extrae la tabla de clasificaciones de riesgo de entidades financieras
publicada por la SBS en MostrarResumenClasificaciones.aspx mediante
web scraping con requests y BeautifulSoup.

Fuente: https://www.sbs.gob.pe/app/pu/rgd/asp/MostrarResumenClasificaciones.aspx

Mapeo ordinal de clasificaciones (1 = menor riesgo, 9 = mayor riesgo):
    A+ → 1, A → 2, A- → 3
    B+ → 4, B → 5, B- → 6
    C+ → 7, C → 8, C- → 9
"""

import logging
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

URL_CLASIFICACIONES = (
    "https://www.sbs.gob.pe/app/pu/rgd/asp/MostrarResumenClasificaciones.aspx"
)

MAPEO_ORDINAL: dict[str, int] = {
    "A+": 1, "A": 2, "A-": 3,
    "B+": 4, "B": 5, "B-": 6,
    "C+": 7, "C": 8, "C-": 9,
}

FALLBACK_PATH = Path("data/clasificaciones_historicas.csv")
PROCESSED_PATH = Path("data/processed/sbs_clasificaciones.parquet")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "es-PE,es;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}


def _scrape_clasificaciones() -> pd.DataFrame | None:
    """
    Realiza web scraping de la página de clasificaciones SBS.
    Retorna None si falla o no encuentra tablas válidas.
    """
    try:
        session = requests.Session()
        session.headers.update(HEADERS)
        logger.info("Scraping clasificaciones SBS: %s", URL_CLASIFICACIONES)
        resp = session.get(URL_CLASIFICACIONES, timeout=30, verify=False)
        resp.raise_for_status()
    except Exception as exc:
        logger.warning("Error al conectar con SBS: %s", exc)
        return None

    soup = BeautifulSoup(resp.content, "lxml")
    tablas = soup.find_all("table")

    if not tablas:
        logger.warning("No se encontraron tablas en la página de clasificaciones SBS.")
        return None

    # La tabla más grande suele contener las clasificaciones
    tabla_objetivo = max(tablas, key=lambda t: len(t.find_all("tr")))

    try:
        df = pd.read_html(str(tabla_objetivo))[0]
    except Exception as exc:
        logger.warning("Error al parsear tabla HTML: %s", exc)
        return None

    logger.info("Tabla de clasificaciones extraída: %d filas x %d cols.", *df.shape)
    return df


def _normalizar_tabla(df: pd.DataFrame) -> pd.DataFrame:
    """Normaliza y limpia la tabla extraída al esquema del proyecto."""
    # Aplanar columnas multinivel si las hay
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["_".join(str(c) for c in col).strip() for col in df.columns]

    df.columns = [str(c).strip().upper() for c in df.columns]

    # Identificar columnas de empresa y clasificadoras
    col_empresa = None
    for cand in ["EMPRESA", "ENTIDAD", "INSTITUCION", df.columns[0]]:
        if cand in df.columns:
            col_empresa = cand
            break

    if col_empresa is None:
        col_empresa = df.columns[0]

    df = df.rename(columns={col_empresa: "empresa"})
    df["empresa"] = df["empresa"].astype(str).str.strip().str.upper()

    # Identificar columnas de agencias clasificadoras
    agencias_posibles = ["APOYO", "EQUILIBRIUM", "FITCH", "CLASE", "CLASIFICACION", "RATING"]
    cols_agencias = [c for c in df.columns if any(ag in c for ag in agencias_posibles)]

    if not cols_agencias:
        # Tomar la segunda columna como clasificación principal
        cols_agencias = [df.columns[1]] if len(df.columns) > 1 else []

    if cols_agencias:
        # Usar la primera agencia disponible como clasificación principal
        df = df.rename(columns={cols_agencias[0]: "clasificacion_raw"})
        df["clasificacion_raw"] = (
            df["clasificacion_raw"].astype(str)
            .str.strip()
            .str.upper()
            .str.replace(r"\s+", "", regex=True)
        )
        # Registrar todas las agencias disponibles
        for ag_col in cols_agencias[1:]:
            df[ag_col.lower()] = df[ag_col]
    else:
        df["clasificacion_raw"] = "N/D"

    return df[["empresa", "clasificacion_raw"] + [c.lower() for c in cols_agencias[1:]]]


def _mapear_ordinal(df: pd.DataFrame) -> pd.DataFrame:
    """Añade columna numérica ordinal basada en la clasificación de texto."""
    df["clasificacion_ordinal"] = df["clasificacion_raw"].map(MAPEO_ORDINAL)
    # Valores no mapeados: asignar 5 (riesgo medio) y loguear
    no_mapeados = df["clasificacion_ordinal"].isna()
    if no_mapeados.any():
        logger.warning(
            "Clasificaciones no mapeadas (se asigna valor 5): %s",
            df.loc[no_mapeados, "clasificacion_raw"].unique().tolist(),
        )
        df.loc[no_mapeados, "clasificacion_ordinal"] = 5
    df["clasificacion_ordinal"] = df["clasificacion_ordinal"].astype(int)
    return df


def _generar_datos_sinteticos() -> pd.DataFrame:
    """Genera clasificaciones históricas sintéticas si scraping y fallback fallan."""
    import numpy as np
    logger.warning("Generando clasificaciones sintéticas (fallback final).")
    rng = np.random.default_rng(42)
    entidades = [
        "BBVA PERU", "BCP", "SCOTIABANK PERU", "INTERBANK",
        "BANCO PICHINCHA", "BANCO BIF", "BANBIF", "MIBANCO",
        "BANCO DE LA NACION", "BANCO RIPLEY",
    ]
    clasificaciones = ["A+", "A", "A-", "B+", "B"]
    probs = [0.30, 0.30, 0.20, 0.15, 0.05]
    registros = [
        {
            "empresa": e,
            "clasificacion_raw": rng.choice(clasificaciones, p=probs),
        }
        for e in entidades
    ]
    return pd.DataFrame(registros)


def obtener_clasificaciones_sbs() -> pd.DataFrame:
    """
    Retorna las clasificaciones de riesgo actuales de la SBS con mapeo ordinal.

    Flujo:
        1. Scraping de MostrarResumenClasificaciones.aspx
        2. Si falla → carga clasificaciones_historicas.csv local
        3. Si falla → genera datos sintéticos representativos

    Retorna
    -------
    pd.DataFrame
        Columnas: empresa, clasificacion_raw, clasificacion_ordinal
    """
    if PROCESSED_PATH.exists():
        logger.info("Cargando clasificaciones desde caché: %s", PROCESSED_PATH)
        return pd.read_parquet(PROCESSED_PATH)

    df = _scrape_clasificaciones()

    if df is not None:
        df = _normalizar_tabla(df)
    elif FALLBACK_PATH.exists():
        logger.info("Cargando clasificaciones desde fallback CSV: %s", FALLBACK_PATH)
        df = pd.read_csv(FALLBACK_PATH)
        if "empresa" not in df.columns:
            df = df.rename(columns={df.columns[0]: "empresa", df.columns[1]: "clasificacion_raw"})
        df["empresa"] = df["empresa"].str.strip().str.upper()
    else:
        df = _generar_datos_sinteticos()

    df = _mapear_ordinal(df)
    df.drop_duplicates(subset=["empresa"], keep="last", inplace=True)

    # Persistir
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED_PATH, index=False)

    logger.info("Clasificaciones listas: %d entidades.", len(df))
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    clases = obtener_clasificaciones_sbs()
    print(clases)
    print(f"\nMapeo ordinal usado: {MAPEO_ORDINAL}")
