"""
data_sbs_target.py
Descarga el archivo resumen.xls de clasificaciones de riesgo publicado
por la SBS en MostrarResumenClasificaciones.aspx.

Flujo:
    1. GET a la página principal para obtener cookies de sesión y ViewState
    2. Buscar el enlace/botón de descarga XLS en el HTML
    3. Descargar el XLS y leer con pandas (openpyxl / xlrd)
    4. Si falla → scraping HTML de la tabla de la misma página
    5. Si falla → datos sintéticos representativos

Mapeo ordinal (1 = menor riesgo, 9 = mayor riesgo):
    A+ → 1  A → 2  A- → 3
    B+ → 4  B → 5  B- → 6
    C+ → 7  C → 8  C- → 9
"""

import io
import logging
import re
from pathlib import Path
from urllib.parse import urljoin

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

URL_BASE = "https://www.sbs.gob.pe"
URL_PAGINA = f"{URL_BASE}/app/pu/rgd/asp/MostrarResumenClasificaciones.aspx"

# Posibles rutas directas del XLS (la SBS suele publicarlo aquí)
URLS_XLS_DIRECTAS = [
    f"{URL_BASE}/app/pu/rgd/asp/resumen.xls",
    f"{URL_BASE}/app/pu/rgd/asp/ResumenClasificaciones.xls",
    f"{URL_BASE}/app/pu/rgd/xls/resumen.xls",
]

MAPEO_ORDINAL: dict[str, int] = {
    "A+": 1, "A": 2, "A-": 3,
    "B+": 4, "B": 5, "B-": 6,
    "C+": 7, "C": 8, "C-": 9,
}

PROCESSED_PATH = Path("data/processed/sbs_clasificaciones.parquet")

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "es-PE,es;q=0.9",
    "Accept": "text/html,application/xhtml+xml,*/*;q=0.8",
}

# Tipos de entidad a conservar en la columna tipo_entidad
_TIPO_MAP = {
    r"BANCO|BCO\.": "Banco",
    r"CAJA MUN|CMAC":  "Caja Municipal",
    r"CAJA RUR|CRAC":  "Caja Rural",
    r"FINANCIER|EDPYME": "Financiera",
    r"SEGUR|ASEGURADOR": "Seguro",
}


def _inferir_tipo(empresa: str) -> str:
    emp = str(empresa).upper()
    for patron, tipo in _TIPO_MAP.items():
        if re.search(patron, emp):
            return tipo
    return "Banco"  # default


# ─── Estrategia 1: descarga directa XLS ──────────────────────────────────────

def _descargar_xls_directo(session: requests.Session) -> pd.DataFrame | None:
    """Intenta descargar el XLS desde URLs conocidas."""
    for url in URLS_XLS_DIRECTAS:
        try:
            logger.info("Intentando XLS directo: %s", url)
            resp = session.get(url, timeout=30, verify=False)
            resp.raise_for_status()
            if b"html" in resp.content[:100].lower():
                continue  # Nos devolvió HTML, no XLS
            return _leer_xls_bytes(resp.content)
        except Exception as exc:
            logger.debug("XLS directo fallido (%s): %s", url, exc)
    return None


# ─── Estrategia 2: parsear página y buscar enlace XLS ────────────────────────

def _descargar_xls_desde_pagina(session: requests.Session) -> pd.DataFrame | None:
    """Carga la página principal, busca el enlace de descarga XLS y lo descarga."""
    try:
        resp = session.get(URL_PAGINA, timeout=30, verify=False)
        resp.raise_for_status()
    except Exception as exc:
        logger.warning("No se pudo cargar la página SBS: %s", exc)
        return None

    soup = BeautifulSoup(resp.content, "lxml")

    # Buscar enlace que apunte a .xls o .xlsx
    enlace_xls = None
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if re.search(r"\.xls", href, re.IGNORECASE):
            enlace_xls = urljoin(URL_BASE, href)
            break

    # Buscar también inputs/botones con PostBack que mencionen XLS
    if enlace_xls is None:
        for inp in soup.find_all(["input", "button"]):
            onclick = inp.get("onclick", "") or ""
            if "xls" in onclick.lower() or "excel" in onclick.lower():
                match = re.search(r"'([^']+\.xls[^']*)'", onclick, re.IGNORECASE)
                if match:
                    enlace_xls = urljoin(URL_BASE, match.group(1))
                    break

    if enlace_xls:
        try:
            logger.info("Descargando XLS desde: %s", enlace_xls)
            r2 = session.get(enlace_xls, timeout=30, verify=False)
            r2.raise_for_status()
            return _leer_xls_bytes(r2.content)
        except Exception as exc:
            logger.warning("Descarga XLS desde enlace falló: %s", exc)

    # Fallback: parsear la tabla HTML directamente
    return _scrape_tabla_html(soup)


def _leer_xls_bytes(contenido: bytes) -> pd.DataFrame | None:
    """Lee un XLS/XLSX desde bytes con pandas."""
    for engine in ("openpyxl", "xlrd"):
        try:
            xls = pd.ExcelFile(io.BytesIO(contenido), engine=engine)
            # Leer primera hoja con datos
            for hoja in xls.sheet_names:
                df = xls.parse(hoja)
                if len(df) >= 3:
                    logger.info("XLS leído con %s — hoja '%s': %d filas.", engine, hoja, len(df))
                    return df
        except Exception as exc:
            logger.debug("Engine '%s' falló: %s", engine, exc)
    return None


# ─── Estrategia 3: scraping HTML ─────────────────────────────────────────────

def _scrape_tabla_html(soup: BeautifulSoup) -> pd.DataFrame | None:
    """Extrae la tabla más grande de la página HTML como fallback."""
    tablas = soup.find_all("table")
    if not tablas:
        return None
    tabla = max(tablas, key=lambda t: len(t.find_all("tr")))
    try:
        df = pd.read_html(str(tabla))[0]
        logger.info("Tabla HTML scrapeada: %d filas.", len(df))
        return df
    except Exception as exc:
        logger.warning("Parsing tabla HTML falló: %s", exc)
        return None


# ─── Normalización de la tabla ────────────────────────────────────────────────

def _normalizar(df: pd.DataFrame) -> pd.DataFrame:
    """Extrae empresa y clasificación_raw del DataFrame crudo."""
    # Aplanar MultiIndex si existe
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["_".join(str(c) for c in col).strip("_") for col in df.columns]

    df.columns = [str(c).strip().upper().replace(" ", "_") for c in df.columns]

    # Columna empresa
    for cand in ["EMPRESA", "ENTIDAD", "INSTITUCION", "RAZON_SOCIAL"]:
        if cand in df.columns:
            df = df.rename(columns={cand: "empresa"})
            break
    if "empresa" not in df.columns:
        df = df.rename(columns={df.columns[0]: "empresa"})

    df["empresa"] = df["empresa"].astype(str).str.strip().str.upper()
    df = df[df["empresa"].str.len() > 2]  # Eliminar filas de encabezado repetido

    # Columna clasificación raw
    agencias = ["APOYO", "EQUILIBRIUM", "FITCH", "PACIFIC_CREDIT", "CLASS"]
    col_clase = None
    for ag in agencias:
        cols = [c for c in df.columns if ag in c]
        if cols:
            col_clase = cols[0]
            break
    if col_clase is None:
        # Tomar segunda columna
        non_empresa = [c for c in df.columns if c != "empresa"]
        col_clase = non_empresa[0] if non_empresa else None

    if col_clase:
        df["clasificacion_raw"] = (
            df[col_clase].astype(str).str.strip().str.upper()
            .str.replace(r"\s+", "", regex=True)
            .str.replace(r"[^A-C\+\-]", "", regex=True)
        )
    else:
        df["clasificacion_raw"] = "B"

    df["tipo_entidad"] = df["empresa"].apply(_inferir_tipo)
    return df[["empresa", "tipo_entidad", "clasificacion_raw"]].copy()


def _mapear_ordinal(df: pd.DataFrame) -> pd.DataFrame:
    """Añade clasificacion_ordinal (1-9) al DataFrame."""
    df["clasificacion_ordinal"] = df["clasificacion_raw"].map(MAPEO_ORDINAL)
    no_map = df["clasificacion_ordinal"].isna()
    if no_map.any():
        logger.warning(
            "Clasificaciones no mapeadas → asignando 5 (B): %s",
            df.loc[no_map, "clasificacion_raw"].unique().tolist(),
        )
        df.loc[no_map, "clasificacion_raw"] = "B"
        df.loc[no_map, "clasificacion_ordinal"] = 5
    df["clasificacion_ordinal"] = df["clasificacion_ordinal"].astype(int)
    return df


# ─── Sintéticos ───────────────────────────────────────────────────────────────

def _sintetico() -> pd.DataFrame:
    """Genera clasificaciones sintéticas representativas para todas las entidades."""
    logger.warning("Generando clasificaciones sintéticas (triple fallback).")
    from src.data_sbs_ratios import _ENTIDADES_SINTETICAS  # noqa: PLC0415
    rng = np.random.default_rng(42)
    clasificaciones = list(MAPEO_ORDINAL.keys())
    # Pesos: entidades más grandes tienden a A+/A
    registros = []
    for tipo, entidades in _ENTIDADES_SINTETICAS.items():
        if tipo in ("Banco",):
            pesos = [0.30, 0.25, 0.20, 0.12, 0.08, 0.03, 0.01, 0.01, 0.00]
        elif tipo in ("Caja Municipal",):
            pesos = [0.15, 0.20, 0.20, 0.20, 0.15, 0.07, 0.02, 0.01, 0.00]
        else:
            pesos = [0.05, 0.10, 0.15, 0.20, 0.20, 0.15, 0.10, 0.04, 0.01]
        # Normalizar
        pesos_arr = np.array(pesos, dtype=float)
        pesos_arr /= pesos_arr.sum()
        for empresa in entidades:
            registros.append({
                "empresa": empresa,
                "tipo_entidad": tipo,
                "clasificacion_raw": rng.choice(clasificaciones, p=pesos_arr),
            })
    return pd.DataFrame(registros)


# ─── API pública ──────────────────────────────────────────────────────────────

def obtener_clasificaciones_sbs(forzar: bool = False) -> pd.DataFrame:
    """
    Retorna las clasificaciones de riesgo actuales (mes de referencia = septiembre).

    Flujo:
        1. XLS directo desde URLs conocidas
        2. Parseo de la página MostrarResumenClasificaciones.aspx (enlace XLS o tabla HTML)
        3. Datos sintéticos representativos

    Retorna
    -------
    pd.DataFrame
        Columnas: empresa, tipo_entidad, clasificacion_raw, clasificacion_ordinal.
    """
    if PROCESSED_PATH.exists() and not forzar:
        logger.info("Cargando clasificaciones desde caché.")
        return pd.read_parquet(PROCESSED_PATH)

    session = requests.Session()
    session.headers.update(HEADERS)

    df = None

    # Estrategia 1: XLS directo
    df_raw = _descargar_xls_directo(session)
    if df_raw is not None and not df_raw.empty:
        df = _normalizar(df_raw)

    # Estrategia 2: Página + enlace/tabla
    if df is None or df.empty:
        df_raw = _descargar_xls_desde_pagina(session)
        if df_raw is not None and not df_raw.empty:
            df = _normalizar(df_raw)

    # Estrategia 3: Sintéticos
    if df is None or df.empty:
        df = _sintetico()

    df = _mapear_ordinal(df)
    df.drop_duplicates(subset=["empresa"], keep="last", inplace=True)
    df = df[df["empresa"].str.len() > 2].reset_index(drop=True)

    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROCESSED_PATH, index=False)

    logger.info(
        "Clasificaciones listas: %d entidades (%s).",
        len(df),
        df.groupby("tipo_entidad").size().to_dict(),
    )
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    clases = obtener_clasificaciones_sbs(forzar=True)
    print(clases.groupby("tipo_entidad")["empresa"].count())
    print(clases.head(15))
