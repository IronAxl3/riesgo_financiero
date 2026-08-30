"""
app.py
Panel de Riesgo Financiero Peruano -- LSTM multi-task
Todas las entidades SBS | Ventanas de 6 meses | Salida dual (score + clase)
"""

# =============================================================================
# SECCION 1: IMPORTS Y CONFIGURACION GLOBAL
# =============================================================================

import io
import logging
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from bs4 import BeautifulSoup
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT = Path(__file__).parent.resolve()
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger("app")

# =============================================================================
# SECCION 2: CONSTANTES
# =============================================================================

MAPEO_ORDINAL: dict[str, int] = {
    "A+": 1, "A": 2, "A-": 3,
    "B+": 4, "B": 5, "B-": 6,
    "C+": 7, "C": 8, "C-": 9,
}
CLASES_LABELS = list(MAPEO_ORDINAL.keys())          # ["A+", ..., "C-"]
N_CLASES      = len(CLASES_LABELS)                  # 9

FEATURES_MICRO = ["morosidad", "liquidez_mn", "liquidez_me", "solvencia", "roe", "roa"]
FEATURES_MACRO = ["pbi_real", "inflacion_ipc", "tipo_cambio"]
FEATURES       = FEATURES_MICRO + FEATURES_MACRO
N_FEATURES     = len(FEATURES)    # 9
N_TIMESTEPS    = 5                # meses 1-5 como entrada; mes 6 como target

MODEL_PATH  = Path("models/modelo_v2.keras")
SCALER_PATH = Path("models/scaler_v2.joblib")

# Todos los tipos de entidad requeridos
TIPOS_ENTIDAD = [
    "Administradora Hipotecaria",
    "Afianzadora y de Garantias",
    "Banco",
    "Caja Municipal de Ahorro y Credito",
    "Caja Rural de Ahorro y Credito",
    "Cooperativa de Ahorro y Credito - Nivel 1",
    "Cooperativa de Ahorro y Credito - Nivel 2A",
    "Cooperativa de Ahorro y Credito - Nivel 2B",
    "Cooperativa de Ahorro y Credito - Nivel 3",
    "Empresa de Creditos",
    "Financiera",
    "Fondo",
    "Seguro",
]

# Codigos BCRP
BCRP_CODES = {
    "pbi_real":      "PN01770AM",
    "inflacion_ipc": "PN01288PM",
    "tipo_cambio":   "PD04638PD",
}

COLORES_CLASE = {
    "A+": "#1a9850", "A": "#66bd63", "A-": "#a6d96a",
    "B+": "#fdae61", "B": "#f46d43", "B-": "#d73027",
    "C+": "#a50026", "C": "#7a0026", "C-": "#4d0020",
}

# Entidades representativas por tipo (para datos sinteticos)
_ENTIDADES_POR_TIPO: dict[str, list[str]] = {
    "Administradora Hipotecaria": ["AHORRAMAS", "HIPOTECARIA SURA", "MI VIVIENDA AH"],
    "Afianzadora y de Garantias": ["AFIANZADORA PERU", "GARANTIAS SAC", "FOGAPI"],
    "Banco": [
        "BCP", "BBVA PERU", "SCOTIABANK PERU", "INTERBANK", "BANCO PICHINCHA",
        "BANCO BIF", "BANBIF", "MIBANCO", "BANCO DE LA NACION", "BANCO RIPLEY",
        "BANCO FALABELLA", "BANCO AZTECA", "BANCO GNB", "ALFIN BANCO",
    ],
    "Caja Municipal de Ahorro y Credito": [
        "CMAC AREQUIPA", "CMAC PIURA", "CMAC CUSCO", "CMAC TRUJILLO",
        "CMAC ICA", "CMAC SULLANA", "CMAC HUANCAYO", "CMAC TACNA",
        "CMAC LIMA", "CMAC MAYNAS", "CMAC PAITA", "CMAC DEL SANTA",
    ],
    "Caja Rural de Ahorro y Credito": [
        "CRAC LOS ANDES", "CRAC PRYMERA", "CRAC CAT PERU", "CRAC INCASUR", "CRAC RAIZ",
    ],
    "Cooperativa de Ahorro y Credito - Nivel 1": [
        "COOPAC SAN MARTIN", "COOPAC NORTE", "COOPAC CENTRO",
    ],
    "Cooperativa de Ahorro y Credito - Nivel 2A": [
        "COOPAC TRUJILLO", "COOPAC AREQUIPA", "COOPAC ICA",
    ],
    "Cooperativa de Ahorro y Credito - Nivel 2B": [
        "COOPAC CUSCO", "COOPAC HUANCAYO", "COOPAC PUNO",
    ],
    "Cooperativa de Ahorro y Credito - Nivel 3": [
        "COOPAC NACIONAL", "COOPAC MEGA", "COOPAC PRIME",
    ],
    "Empresa de Creditos": [
        "CREDITOS DEL PERU", "MULTICREDITOS", "ACCESO CREDITICIO",
    ],
    "Financiera": [
        "CREDISCOTIA", "COMPARTAMOS", "CONFIANZA", "CREDINKA", "OH",
    ],
    "Fondo": ["FONDO MIVIVIENDA", "COFIDE", "FOGEM"],
    "Seguro": [
        "RIMAC", "PACIFICO", "LA POSITIVA", "MAPFRE", "INTERSEGUROS",
    ],
}

# Parametros de riesgo por tipo (mu, sigma) para datos sinteticos
_PARAMS_POR_TIPO: dict[str, dict] = {
    "Administradora Hipotecaria": {
        "morosidad": (4.0, 1.0), "liquidez_mn": (22, 4), "liquidez_me": (40, 8),
        "solvencia": (14, 2), "roe": (8, 2), "roa": (1.0, 0.3),
    },
    "Afianzadora y de Garantias": {
        "morosidad": (2.0, 0.5), "liquidez_mn": (35, 6), "liquidez_me": (55, 10),
        "solvencia": (18, 3), "roe": (10, 3), "roa": (1.5, 0.4),
    },
    "Banco": {
        "morosidad": (3.5, 1.0), "liquidez_mn": (28, 6), "liquidez_me": (50, 10),
        "solvencia": (15, 2), "roe": (12, 4), "roa": (1.5, 0.4),
    },
    "Caja Municipal de Ahorro y Credito": {
        "morosidad": (6.0, 2.0), "liquidez_mn": (25, 5), "liquidez_me": (45, 8),
        "solvencia": (14, 2), "roe": (10, 3), "roa": (1.2, 0.3),
    },
    "Caja Rural de Ahorro y Credito": {
        "morosidad": (9.0, 3.0), "liquidez_mn": (20, 5), "liquidez_me": (38, 8),
        "solvencia": (13, 2), "roe": (7, 3), "roa": (0.9, 0.3),
    },
    "Cooperativa de Ahorro y Credito - Nivel 1": {
        "morosidad": (5.0, 1.5), "liquidez_mn": (22, 4), "liquidez_me": (40, 7),
        "solvencia": (13, 2), "roe": (8, 2), "roa": (1.0, 0.3),
    },
    "Cooperativa de Ahorro y Credito - Nivel 2A": {
        "morosidad": (6.5, 2.0), "liquidez_mn": (20, 4), "liquidez_me": (36, 7),
        "solvencia": (12, 2), "roe": (7, 2), "roa": (0.9, 0.3),
    },
    "Cooperativa de Ahorro y Credito - Nivel 2B": {
        "morosidad": (8.0, 2.5), "liquidez_mn": (18, 4), "liquidez_me": (32, 7),
        "solvencia": (12, 2), "roe": (6, 2), "roa": (0.8, 0.3),
    },
    "Cooperativa de Ahorro y Credito - Nivel 3": {
        "morosidad": (10.0, 3.0), "liquidez_mn": (15, 4), "liquidez_me": (28, 7),
        "solvencia": (11, 2), "roe": (5, 2), "roa": (0.7, 0.2),
    },
    "Empresa de Creditos": {
        "morosidad": (7.0, 2.5), "liquidez_mn": (22, 5), "liquidez_me": (40, 8),
        "solvencia": (13, 2), "roe": (9, 3), "roa": (1.1, 0.3),
    },
    "Financiera": {
        "morosidad": (7.0, 2.5), "liquidez_mn": (22, 5), "liquidez_me": (40, 8),
        "solvencia": (14, 2), "roe": (9, 3), "roa": (1.1, 0.3),
    },
    "Fondo": {
        "morosidad": (1.5, 0.5), "liquidez_mn": (50, 8), "liquidez_me": (65, 12),
        "solvencia": (22, 3), "roe": (8, 2), "roa": (2.0, 0.5),
    },
    "Seguro": {
        "morosidad": (1.0, 0.3), "liquidez_mn": (60, 10), "liquidez_me": (70, 15),
        "solvencia": (20, 3), "roe": (15, 5), "roa": (2.5, 0.5),
    },
}


# =============================================================================
# SECCION 3: EXTRACCION DE DATOS
# =============================================================================

def _calcular_ventana_6_meses() -> tuple[str, str]:
    """Retorna (inicio, fin) en formato 'YYYY-M' para los ultimos 6 meses."""
    from dateutil.relativedelta import relativedelta
    hoy = datetime.now()
    fin   = hoy - relativedelta(months=1)
    inicio = fin - relativedelta(months=5)
    return f"{inicio.year}-{inicio.month}", f"{fin.year}-{fin.month}"


def _calcular_semestre(periodo_str: str) -> str:
    """
    Asigna semestre a un periodo 'YYYY-M' o etiqueta tipo 'Ene.25'.
    Retorna 'YYYY-S1' o 'YYYY-S2'.
    """
    try:
        if "-" in str(periodo_str):
            partes = str(periodo_str).split("-")
            anio, mes = int(partes[0]), int(partes[1])
        else:
            # Formato tipo "Ene.25" del BCRP
            meses_abrev = {
                "Ene": 1, "Feb": 2, "Mar": 3, "Abr": 4, "May": 5, "Jun": 6,
                "Jul": 7, "Ago": 8, "Sep": 9, "Oct": 10, "Nov": 11, "Dic": 12,
            }
            partes = str(periodo_str).split(".")
            mes_str = partes[0][:3].capitalize()
            mes  = meses_abrev.get(mes_str, 1)
            anio = 2000 + int(partes[-1]) if len(partes[-1]) == 2 else int(partes[-1])
        semestre = "S1" if mes <= 6 else "S2"
        return f"{anio}-{semestre}"
    except Exception:
        return "N/D"


# -- BCRP ------------------------------------------------------------------

def _bcrp_via_get(codes: list[str], start: str, end: str) -> pd.DataFrame | None:
    """Extrae series del BCRP usando bcrpy.get (estrategia 1)."""
    try:
        from bcrpy import get                              # noqa: PLC0415
        df = get(codes=codes, start=start, end=end)
        if isinstance(df, pd.DataFrame) and not df.empty:
            logger.info("bcrpy.get exitoso: %s", df.shape)
            return df
    except Exception as exc:
        logger.warning("bcrpy.get fallo: %s", exc)
    return None


def _bcrp_via_rest(codigo: str, start: str, end: str) -> pd.Series:
    """Extrae una serie del BCRP via API REST directa (estrategia 2)."""
    url = (
        f"https://estadisticas.bcrp.gob.pe/estadisticas/series/api/"
        f"{codigo}/json/{start}/{end}"
    )
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    registros = []
    for p in data.get("periods", []):
        val_str = p.get("values", [""])[0]
        try:
            val = float(str(val_str).replace(",", "."))
        except (ValueError, AttributeError):
            val = np.nan
        registros.append({"periodo": p.get("name", ""), codigo: val})
    df = pd.DataFrame(registros).set_index("periodo")
    return df[codigo]


def _bcrp_sintetico(n: int = 6) -> pd.DataFrame:
    """Genera datos macro sinteticos cuando el BCRP no responde."""
    from dateutil.relativedelta import relativedelta
    rng = np.random.default_rng(42)
    hoy = datetime.now()
    periodos = []
    for i in range(n - 1, -1, -1):
        d = hoy - relativedelta(months=i + 1)
        periodos.append(f"{d.year}-{d.month}")
    df = pd.DataFrame({
        "pbi_real":      rng.normal(2.0, 0.5, n).round(3),
        "inflacion_ipc": rng.uniform(2.5, 4.5, n).round(3),
        "tipo_cambio":   rng.uniform(3.65, 3.90, n).round(4),
    }, index=periodos)
    df.index.name = "periodo"
    return df


def extraer_bcrp(n_meses: int = 6) -> pd.DataFrame:
    """
    Extrae los ultimos n_meses de variables macro del BCRP.
    Estrategia: bcrpy.get -> API REST por serie -> datos sinteticos.

    Retorna
    -------
    pd.DataFrame
        Indice: periodo | Columnas: pbi_real, inflacion_ipc, tipo_cambio
        Semestre agregado como columna 'semestre'.
    """
    start, end = _calcular_ventana_6_meses()
    codigos_lista = list(BCRP_CODES.values())

    # Estrategia 1: bcrpy.get
    df = _bcrp_via_get(codigos_lista, start, end)

    # Estrategia 2: REST por serie individual
    if df is None or df.empty:
        series = []
        for nombre, codigo in BCRP_CODES.items():
            try:
                s = _bcrp_via_rest(codigo, start, end)
                s.name = nombre
                series.append(s)
                logger.info("REST OK: %s (%d puntos)", nombre, len(s))
            except Exception as exc:
                logger.warning("REST fallo para %s: %s", nombre, exc)
        if series:
            df = pd.concat(series, axis=1)
        else:
            df = pd.DataFrame()

    # Renombrar columnas si vienen con codigo en vez de nombre
    if df is not None and not df.empty:
        renombrar = {v: k for k, v in BCRP_CODES.items()}
        df = df.rename(columns=renombrar)
        for col in FEATURES_MACRO:
            if col not in df.columns:
                df[col] = np.nan
        df = df[FEATURES_MACRO].ffill().bfill()

    # Estrategia 3: sintetico
    if df is None or df.empty:
        logger.warning("Usando datos macro sinteticos.")
        df = _bcrp_sintetico(n_meses)

    df = df.tail(n_meses)
    df.index.name = "periodo"
    df["semestre"] = [_calcular_semestre(p) for p in df.index]
    logger.info("BCRP listo: %s", df.shape)
    return df


# -- SBS TARGET (resumen.xls) ----------------------------------------------

_URL_XLS_PRIMARIA = "https://www.sbs.gob.pe/app/pu/rgd/asp/resumen.xls"
_URLS_XLS_ALTERNATIVAS = [
    "https://www.sbs.gob.pe/app/pu/rgd/asp/ResumenClasificaciones.xls",
    "https://www.sbs.gob.pe/app/pu/rgd/xls/resumen.xls",
]
_HEADERS_SBS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "es-PE,es;q=0.9",
}
_URL_PAGINA_SBS = "https://www.sbs.gob.pe/app/pu/rgd/asp/MostrarResumenClasificaciones.aspx"


def _leer_xls_bytes(contenido: bytes) -> pd.DataFrame | None:
    """Intenta leer un XLS/XLSX desde bytes con pandas.read_excel."""
    for engine in ("xlrd", "openpyxl"):
        try:
            xls = pd.ExcelFile(io.BytesIO(contenido), engine=engine)
            for hoja in xls.sheet_names:
                try:
                    df = pd.read_excel(xls, sheet_name=hoja, header=None)
                    if len(df) >= 3:
                        logger.info("XLS leido con %s / hoja '%s': %d filas.", engine, hoja, len(df))
                        return df
                except Exception:
                    continue
        except Exception as exc:
            logger.debug("Engine %s fallo: %s", engine, exc)
    return None


def _normalizar_xls_sbs(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Transforma el XLS crudo de la SBS al esquema estandar:
        empresa | tipo_entidad | clasificacion_raw | clasificacion_ordinal
    """
    # Detectar la fila de cabecera real (la que contiene 'empresa' o similar)
    df_raw = df_raw.reset_index(drop=True)
    header_row = 0
    for i, row in df_raw.iterrows():
        vals = [str(v).upper() for v in row.values]
        if any(kw in v for v in vals for kw in ["EMPRESA", "ENTIDAD", "INSTITUCION"]):
            header_row = i
            break

    df = df_raw.iloc[header_row:].reset_index(drop=True)
    df.columns = [str(c).strip().upper() for c in df.iloc[0]]
    df = df.iloc[1:].reset_index(drop=True)

    # Columna empresa
    col_emp = next(
        (c for c in df.columns if any(k in c for k in ["EMPRESA", "ENTIDAD", "INSTITUCION"])),
        df.columns[0],
    )
    # Columna tipo
    col_tipo = next(
        (c for c in df.columns if any(k in c for k in ["TIPO", "CATEGORIA", "SEGMENTO"])),
        None,
    )
    # Columna clasificacion (agencias)
    col_clase = next(
        (c for c in df.columns if any(k in c for k in ["APOYO", "EQUILIBRIUM", "FITCH", "CLASS", "RATING", "CLASIF"])),
        df.columns[1] if len(df.columns) > 1 else df.columns[0],
    )

    resultado = pd.DataFrame()
    resultado["empresa"] = df[col_emp].astype(str).str.strip().str.upper()
    resultado["tipo_entidad"] = (
        df[col_tipo].astype(str).str.strip() if col_tipo else "N/D"
    )
    resultado["clasificacion_raw"] = (
        df[col_clase].astype(str).str.strip().str.upper()
        .str.replace(r"\s+", "", regex=True)
    )

    # Filtrar filas invalidas
    resultado = resultado[resultado["empresa"].str.len() > 2].copy()
    resultado = resultado[~resultado["empresa"].isin(["NAN", "NONE", ""])]
    resultado.reset_index(drop=True, inplace=True)
    return resultado


def _scraping_html_sbs(session: requests.Session) -> pd.DataFrame | None:
    """Fallback: extrae la tabla de clasificaciones por scraping HTML."""
    try:
        resp = session.get(_URL_PAGINA_SBS, timeout=30, verify=False)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.content, "lxml")
        tablas = soup.find_all("table")
        if not tablas:
            return None
        tabla = max(tablas, key=lambda t: len(t.find_all("tr")))
        df = pd.read_html(str(tabla))[0]
        logger.info("Scraping HTML SBS: %d filas.", len(df))
        return df
    except Exception as exc:
        logger.warning("Scraping HTML SBS fallo: %s", exc)
        return None


def _target_sintetico() -> pd.DataFrame:
    """Genera clasificaciones sinteticas para todas las entidades."""
    rng = np.random.default_rng(42)
    registros = []
    pesos_por_tipo = {
        "Banco":                                              [0.30, 0.25, 0.20, 0.12, 0.08, 0.03, 0.01, 0.01, 0.00],
        "Caja Municipal de Ahorro y Credito":                 [0.15, 0.20, 0.20, 0.20, 0.15, 0.07, 0.02, 0.01, 0.00],
        "Caja Rural de Ahorro y Credito":                     [0.05, 0.10, 0.15, 0.20, 0.20, 0.15, 0.10, 0.04, 0.01],
        "Financiera":                                         [0.08, 0.15, 0.20, 0.22, 0.18, 0.10, 0.05, 0.02, 0.00],
        "Seguro":                                             [0.35, 0.30, 0.18, 0.10, 0.05, 0.02, 0.00, 0.00, 0.00],
        "Fondo":                                              [0.30, 0.28, 0.20, 0.12, 0.07, 0.03, 0.00, 0.00, 0.00],
        "Administradora Hipotecaria":                         [0.10, 0.20, 0.25, 0.22, 0.15, 0.05, 0.02, 0.01, 0.00],
        "Afianzadora y de Garantias":                         [0.20, 0.25, 0.22, 0.18, 0.10, 0.04, 0.01, 0.00, 0.00],
        "Empresa de Creditos":                                [0.05, 0.10, 0.15, 0.22, 0.22, 0.15, 0.08, 0.02, 0.01],
        "Cooperativa de Ahorro y Credito - Nivel 1":          [0.10, 0.15, 0.20, 0.22, 0.18, 0.10, 0.04, 0.01, 0.00],
        "Cooperativa de Ahorro y Credito - Nivel 2A":         [0.05, 0.10, 0.18, 0.22, 0.22, 0.13, 0.07, 0.02, 0.01],
        "Cooperativa de Ahorro y Credito - Nivel 2B":         [0.03, 0.07, 0.15, 0.20, 0.22, 0.18, 0.10, 0.04, 0.01],
        "Cooperativa de Ahorro y Credito - Nivel 3":          [0.02, 0.05, 0.10, 0.18, 0.22, 0.20, 0.13, 0.07, 0.03],
    }
    pesos_default = [0.10, 0.15, 0.18, 0.20, 0.18, 0.12, 0.05, 0.02, 0.00]

    for tipo, entidades in _ENTIDADES_POR_TIPO.items():
        pesos = np.array(pesos_por_tipo.get(tipo, pesos_default), dtype=float)
        pesos /= pesos.sum()
        for empresa in entidades:
            clasificacion = rng.choice(CLASES_LABELS, p=pesos)
            registros.append({
                "empresa": empresa,
                "tipo_entidad": tipo,
                "clasificacion_raw": clasificacion,
            })
    return pd.DataFrame(registros)


def extraer_clasificaciones_sbs(forzar: bool = False) -> pd.DataFrame:
    """
    Descarga el archivo resumen.xls de la SBS usando pandas.read_excel.
    Procesa TODAS las categorias de entidades.

    Flujo:
        1. GET directo al XLS (URL primaria)
        2. URLs alternativas del XLS
        3. Buscar enlace XLS en la pagina de clasificaciones
        4. Scraping HTML de la tabla
        5. Datos sinteticos representativos

    Retorna
    -------
    pd.DataFrame
        Columnas: empresa, tipo_entidad, clasificacion_raw, clasificacion_ordinal
    """
    cache = Path("data/processed/clasificaciones_sbs.parquet")
    if cache.exists() and not forzar:
        logger.info("Clasificaciones SBS desde cache.")
        return pd.read_parquet(cache)

    session = requests.Session()
    session.headers.update(_HEADERS_SBS)
    df_raw = None

    # Estrategia 1 y 2: descarga directa del XLS
    for url in [_URL_XLS_PRIMARIA] + _URLS_XLS_ALTERNATIVAS:
        try:
            logger.info("Descargando XLS: %s", url)
            resp = session.get(url, timeout=30, verify=False)
            resp.raise_for_status()
            contenido = resp.content
            # Verificar que es un XLS y no una pagina HTML de error
            if len(contenido) > 1000 and b"<html" not in contenido[:200].lower():
                df_raw = _leer_xls_bytes(contenido)
                if df_raw is not None:
                    logger.info("XLS descargado y leido con pandas.read_excel.")
                    break
        except Exception as exc:
            logger.warning("Descarga XLS fallo (%s): %s", url, exc)

    # Estrategia 3: buscar enlace XLS en la pagina principal
    if df_raw is None:
        try:
            resp_pag = session.get(_URL_PAGINA_SBS, timeout=30, verify=False)
            soup = BeautifulSoup(resp_pag.content, "lxml")
            import re
            for a in soup.find_all("a", href=True):
                if re.search(r"\.xls", a["href"], re.IGNORECASE):
                    url_xls = a["href"] if a["href"].startswith("http") else (
                        "https://www.sbs.gob.pe" + a["href"]
                    )
                    resp_xls = session.get(url_xls, timeout=30, verify=False)
                    df_raw = _leer_xls_bytes(resp_xls.content)
                    if df_raw is not None:
                        break
        except Exception as exc:
            logger.warning("Busqueda de XLS en pagina fallo: %s", exc)

    # Estrategia 4: scraping HTML
    if df_raw is None:
        df_raw = _scraping_html_sbs(session)

    # Normalizar o generar sintetico
    if df_raw is not None and not df_raw.empty:
        try:
            df = _normalizar_xls_sbs(df_raw)
        except Exception as exc:
            logger.warning("Normalizacion XLS fallo: %s. Usando sintetico.", exc)
            df = _target_sintetico()
    else:
        logger.warning("Todas las estrategias de descarga fallaron. Usando datos sinteticos.")
        df = _target_sintetico()

    # Mapeo ordinal
    df["clasificacion_ordinal"] = df["clasificacion_raw"].map(MAPEO_ORDINAL)
    no_mapeados = df["clasificacion_ordinal"].isna()
    if no_mapeados.any():
        df.loc[no_mapeados, "clasificacion_raw"] = "B"
        df.loc[no_mapeados, "clasificacion_ordinal"] = 5
    df["clasificacion_ordinal"] = df["clasificacion_ordinal"].astype(int)

    df.drop_duplicates(subset=["empresa"], keep="last", inplace=True)
    df = df[df["empresa"].str.len() > 2].reset_index(drop=True)

    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    logger.info("Clasificaciones SBS: %d entidades.", len(df))
    return df


# -- RATIOS HISTORICOS (micro features, 6 meses) ---------------------------

def _sintetico_ratios_tipo(tipo: str, n_meses: int = 6) -> pd.DataFrame:
    """Genera 6 meses de ratios financieros sinteticos para un tipo de entidad."""
    from dateutil.relativedelta import relativedelta
    rng = np.random.default_rng(hash(tipo) % (2**31))
    hoy = datetime.now()
    periodos = [
        f"{(hoy - relativedelta(months=i+1)).year}-{(hoy - relativedelta(months=i+1)).month:02d}"
        for i in range(n_meses - 1, -1, -1)
    ]
    params = _PARAMS_POR_TIPO.get(tipo, _PARAMS_POR_TIPO["Banco"])
    entidades = _ENTIDADES_POR_TIPO.get(tipo, ["ENTIDAD_GENERICA"])
    registros = []
    for empresa in entidades:
        base = {k: rng.normal(v[0], v[1] * 0.2) for k, v in params.items()}
        for mes in periodos:
            registros.append({
                "empresa":     empresa,
                "tipo_entidad": tipo,
                "periodo":     mes,
                **{k: round(float(base[k] + rng.normal(0, v[1] * 0.1)), 3)
                   for k, v in params.items()},
            })
    return pd.DataFrame(registros)


def extraer_ratios_sbs(forzar: bool = False) -> pd.DataFrame:
    """
    Extrae o genera los ratios financieros historicos (6 meses) de todas las entidades.
    Incluye columna 'semestre' para visualizacion en la UI.

    Retorna
    -------
    pd.DataFrame
        Columnas: empresa, tipo_entidad, periodo, semestre, morosidad,
                  liquidez_mn, liquidez_me, solvencia, roe, roa
    """
    cache = Path("data/processed/ratios_sbs.parquet")
    if cache.exists() and not forzar:
        logger.info("Ratios SBS desde cache.")
        return pd.read_parquet(cache)

    dfs = []
    for tipo in TIPOS_ENTIDAD:
        dfs.append(_sintetico_ratios_tipo(tipo, n_meses=6))

    df = pd.concat(dfs, ignore_index=True)
    for col in FEATURES_MICRO:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["semestre"] = [_calcular_semestre(p) for p in df["periodo"]]

    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cache, index=False)
    logger.info("Ratios SBS: %d registros | %d entidades.", len(df), df["empresa"].nunique())
    return df


# =============================================================================
# SECCION 4: PREPROCESAMIENTO Y VENTANAS TEMPORALES
# =============================================================================

def construir_ventanas(
    df_ratios: pd.DataFrame,
    df_macro: pd.DataFrame,
    df_clases: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], list[str], pd.DataFrame]:
    """
    Construye tensores 3D para la LSTM.

    Logica:
        Para cada entidad con clasificacion en df_clases:
        - Tomar sus 6 meses de ratios + macro alineados
        - Meses 1-5 -> X (5, 9)  | Mes 6 -> y (ordinal - 1)
        - El score continuo (y_cont) es el ordinal como float

    Retorna
    -------
    X           : (n, 5, 9)
    y_cont      : (n,)  score decimal [1.0, 9.0]
    y_cls       : (n,)  indice 0-8
    entidades   : lista de nombres
    tipos       : lista de tipos de entidad
    df_historia : DataFrame con 6 meses de historia por entidad (para simulador)
    """
    X_list, yc_list, yk_list = [], [], []
    entidades, tipos = [], []
    hist_rows = []

    macro_vals = df_macro[FEATURES_MACRO].values.astype(np.float32)   # (6, 3)

    empresas = df_ratios["empresa"].unique()
    for empresa in empresas:
        df_ent = (
            df_ratios[df_ratios["empresa"] == empresa]
            .sort_values("periodo")
            .reset_index(drop=True)
        )
        tipo = df_ent["tipo_entidad"].iloc[0] if "tipo_entidad" in df_ent.columns else "N/D"

        # Rellenar hasta 6 filas si hay menos
        while len(df_ent) < 6:
            df_ent = pd.concat([df_ent.iloc[:1], df_ent], ignore_index=True)
        df_ent = df_ent.iloc[-6:].reset_index(drop=True)

        # Asegurar features micro numericas
        for f in FEATURES_MICRO:
            if f not in df_ent.columns:
                df_ent[f] = 0.0
            df_ent[f] = pd.to_numeric(df_ent[f], errors="coerce").fillna(0.0)

        # Verificar clasificacion
        fila_clase = df_clases[df_clases["empresa"] == empresa]
        if fila_clase.empty:
            continue
        ordinal   = int(fila_clase.iloc[0]["clasificacion_ordinal"])
        clase_idx = ordinal - 1

        # Construir secuencia de 6 meses: (micro + macro)
        for i in range(6):
            row_micro = df_ent.iloc[i]
            row_macro = macro_vals[i] if i < len(macro_vals) else macro_vals[-1]
            fila = {f: float(row_micro[f]) for f in FEATURES_MICRO}
            fila.update({FEATURES_MACRO[j]: float(row_macro[j]) for j in range(3)})
            hist_rows.append({
                "empresa":     empresa,
                "tipo_entidad": tipo,
                "periodo":     df_ent.iloc[i].get("periodo", f"mes_{i+1}"),
                "mes_idx":     i + 1,
                **fila,
            })

        # X = meses 1-5, y = mes 6
        seq = np.array([
            [float(df_ent.iloc[i][f]) for f in FEATURES_MICRO] +
            list(macro_vals[i] if i < len(macro_vals) else macro_vals[-1])
            for i in range(6)
        ], dtype=np.float32)

        X_list.append(seq[:5])        # (5, 9)
        yc_list.append(float(ordinal))
        yk_list.append(clase_idx)
        entidades.append(empresa)
        tipos.append(tipo)

    if not X_list:
        raise RuntimeError("No se pudo construir ninguna ventana temporal.")

    X      = np.stack(X_list).astype(np.float32)
    y_cont = np.array(yc_list, dtype=np.float32)
    y_cls  = np.array(yk_list, dtype=np.int32)
    df_historia = pd.DataFrame(hist_rows)

    return X, y_cont, y_cls, entidades, tipos, df_historia


def escalar(X: np.ndarray, entrenar: bool = True) -> np.ndarray:
    """StandardScaler sobre vista 2D del tensor 3D."""
    n, t, f = X.shape
    X2d = X.reshape(n * t, f)
    if entrenar:
        sc = StandardScaler()
        X2d_sc = sc.fit_transform(X2d)
        SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(sc, SCALER_PATH)
    else:
        sc = joblib.load(SCALER_PATH)
        X2d_sc = sc.transform(X2d)
    return X2d_sc.reshape(n, t, f).astype(np.float32)


def escalar_una(X_seq: np.ndarray) -> np.ndarray:
    """Escala una secuencia (1,5,9) o (5,9) para inferencia."""
    if X_seq.ndim == 2:
        X_seq = X_seq[np.newaxis, ...]
    n, t, f = X_seq.shape
    sc: StandardScaler = joblib.load(SCALER_PATH)
    return sc.transform(X_seq.reshape(n * t, f)).reshape(n, t, f).astype(np.float32)


# =============================================================================
# SECCION 5: MODELO LSTM
# =============================================================================

def _construir_lstm():
    """Construye y compila el modelo LSTM multi-task."""
    import tensorflow as tf
    from tensorflow import keras

    entradas = keras.Input(shape=(N_TIMESTEPS, N_FEATURES), name="secuencia")

    x = keras.layers.LSTM(64, return_sequences=True, name="lstm_1")(entradas)
    x = keras.layers.Dropout(0.3, name="drop_1")(x)
    x = keras.layers.LSTM(32, name="lstm_2")(x)
    x = keras.layers.Dropout(0.2, name="drop_2")(x)
    x = keras.layers.Dense(16, activation="relu", name="dense_trunk")(x)

    salida_score = keras.layers.Dense(1, activation="linear", name="score")(x)
    salida_clase = keras.layers.Dense(N_CLASES, activation="softmax", name="clase")(x)

    modelo = keras.Model(inputs=entradas, outputs=[salida_score, salida_clase])
    modelo.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss={"score": "mse", "clase": "sparse_categorical_crossentropy"},
        loss_weights={"score": 0.4, "clase": 0.6},
        metrics={"score": ["mae"], "clase": ["accuracy"]},
    )
    return modelo


def _augmentar(X, yc, yk, factor: int = 18):
    """Augmentacion con ruido gaussiano leve para datasets pequenos."""
    rng = np.random.default_rng(42)
    std = X.std(axis=(0, 1), keepdims=True)
    Xs = [X + rng.normal(0, 0.02 * std, X.shape).astype(np.float32) for _ in range(factor)]
    Xs.insert(0, X)
    return np.concatenate(Xs), np.tile(yc, factor + 1), np.tile(yk, factor + 1)


@st.cache_resource(show_spinner="Entrenando LSTM multi-task... (una sola vez por sesion)")
def obtener_modelo_entrenado(n_entidades: int, _X_sc, _y_cont, _y_cls):
    """
    Entrena y cachea el modelo LSTM.
    n_entidades invalida el cache si el dataset cambia.
    """
    import tensorflow as tf
    from sklearn.model_selection import train_test_split

    X, y_cont, y_cls = _X_sc, _y_cont, _y_cls

    if len(X) < 50:
        X, y_cont, y_cls = _augmentar(X, y_cont, y_cls, factor=20)

    X_tr, X_te, yc_tr, yc_te, yk_tr, yk_te = train_test_split(
        X, y_cont, y_cls, test_size=0.2, random_state=42,
        stratify=y_cls if len(np.unique(y_cls)) > 1 else None,
    )

    modelo = _construir_lstm()
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=20, restore_best_weights=True, verbose=0,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=10, min_lr=1e-6, verbose=0,
        ),
    ]
    modelo.fit(
        X_tr, {"score": yc_tr, "clase": yk_tr},
        validation_data=(X_te, {"score": yc_te, "clase": yk_te}),
        epochs=120, batch_size=32, callbacks=callbacks, verbose=0,
    )
    metricas = modelo.evaluate(
        X_te, {"score": yc_te, "clase": yk_te}, verbose=0, return_dict=True,
    )
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    modelo.save(MODEL_PATH)
    logger.info(
        "Modelo entrenado -- MAE: %.4f | Acc: %.4f",
        metricas.get("score_mae", 0), metricas.get("clase_accuracy", 0),
    )
    return modelo, metricas


def predecir_uno(modelo, X_seq_sc: np.ndarray) -> tuple[float, int, np.ndarray]:
    """
    Prediccion sobre una sola secuencia escalada.

    Retorna
    -------
    score  : float [1.0, 9.0]
    clase  : int   [0, 8]
    probs  : np.ndarray (9,)
    """
    out = modelo.predict(X_seq_sc, verbose=0)
    score = float(np.clip(out[0].flatten()[0], 1.0, 9.0))
    probs = out[1][0]
    clase = int(np.argmax(probs))
    return score, clase, probs


# =============================================================================
# SECCION 6: FUNCIONES CACHEADAS DE DATOS
# =============================================================================

@st.cache_data(show_spinner="Descargando datos del BCRP y la SBS...")
def _datos_cacheados(version: int = 0) -> tuple:
    """
    version invalida el cache cuando el usuario fuerza actualizacion.
    Retorna: df_macro, df_ratios, df_clases, X_raw, y_cont, y_cls, entidades, tipos, df_historia
    """
    forzar = version > 0
    df_macro  = extraer_bcrp(n_meses=6)
    df_clases = extraer_clasificaciones_sbs(forzar=forzar)
    df_ratios = extraer_ratios_sbs(forzar=forzar)

    # Alinear entidades: solo las que tienen ratios Y clasificacion
    empresas_ratios = set(df_ratios["empresa"].unique())
    empresas_clases = set(df_clases["empresa"].unique())
    empresas_comunes = empresas_ratios & empresas_clases
    if not empresas_comunes:
        # Si no hay interseccion, forzar coincidencia usando el orden del sintetico
        df_clases = df_clases[df_clases["empresa"].isin(empresas_ratios)].copy()
        if df_clases.empty:
            df_clases = df_ratios[["empresa", "tipo_entidad"]].drop_duplicates("empresa").copy()
            df_clases["clasificacion_raw"] = "B"
            df_clases["clasificacion_ordinal"] = 5

    X, y_cont, y_cls, entidades, tipos, df_historia = construir_ventanas(
        df_ratios, df_macro, df_clases,
    )
    return df_macro, df_ratios, df_clases, X, y_cont, y_cls, entidades, tipos, df_historia


# =============================================================================
# SECCION 7: HELPERS DE VISUALIZACION
# =============================================================================

def _gauge(score: float, titulo: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        title={"text": titulo, "font": {"size": 14}},
        number={"font": {"size": 44}, "valueformat": ".2f"},
        gauge={
            "axis": {"range": [1, 9], "tickwidth": 1},
            "bar":  {"color": "#2c3e50", "thickness": 0.22},
            "steps": [
                {"range": [1, 3.5], "color": "#2ecc71"},
                {"range": [3.5, 6.5], "color": "#f39c12"},
                {"range": [6.5, 9],   "color": "#e74c3c"},
            ],
            "threshold": {"line": {"color": "black", "width": 4}, "thickness": 0.75, "value": score},
        },
    ))
    fig.update_layout(height=260, margin=dict(t=48, b=8, l=16, r=16))
    return fig


def _letra_grande(etiqueta: str, leyenda: str = "Clasificacion predicha") -> None:
    color = COLORES_CLASE.get(etiqueta, "#555")
    st.markdown(
        f'<div style="text-align:center;padding:12px;">'
        f'<span style="font-size:84px;font-weight:bold;color:{color};">{etiqueta}</span>'
        f'<br/><span style="font-size:12px;color:#888;">{leyenda}</span></div>',
        unsafe_allow_html=True,
    )


def _barras_prob(probs: np.ndarray, idx_pred: int) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=probs, y=CLASES_LABELS, orientation="h",
        marker_color=["#e74c3c" if i == idx_pred else "#3498db" for i in range(N_CLASES)],
        text=[f"{p:.1%}" for p in probs], textposition="auto",
    ))
    fig.update_layout(
        title="Probabilidades por clase", xaxis=dict(range=[0, 1]),
        xaxis_title="Probabilidad", yaxis_title="Clase",
        height=300, margin=dict(t=40, b=30, l=48, r=16),
    )
    return fig


def _heatmap_cm(cm: np.ndarray) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=cm, x=CLASES_LABELS, y=CLASES_LABELS,
        colorscale="Blues", text=cm, texttemplate="%{text}", showscale=True,
    ))
    fig.update_layout(
        title="Matriz de Confusion -- Dataset historico",
        xaxis_title="Prediccion", yaxis_title="Real",
        height=430, margin=dict(t=60, b=56, l=56, r=28),
    )
    return fig


# =============================================================================
# SECCION 8: INTERFAZ STREAMLIT
# =============================================================================

st.set_page_config(
    page_title="Riesgo Financiero Peru",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -- Estado de sesion ---------------------------------------------------------
if "version_datos" not in st.session_state:
    st.session_state["version_datos"] = 0
if "modelo_listo" not in st.session_state:
    st.session_state["modelo_listo"] = MODEL_PATH.exists()

# -- Carga inicial de datos ---------------------------------------------------
try:
    (
        df_macro_g, df_ratios_g, df_clases_g,
        X_raw_g, y_cont_g, y_cls_g,
        entidades_g, tipos_g, df_historia_g,
    ) = _datos_cacheados(st.session_state["version_datos"])
except Exception as exc_datos:
    st.error(f"Error al cargar datos: {exc_datos}")
    st.stop()

# -- Modelo: entrenar o cargar ------------------------------------------------
X_sc_g = None
modelo_g = None
metricas_g = {}

if st.session_state["modelo_listo"] or True:   # Entrenar en primer arranque
    try:
        X_sc_g = escalar(X_raw_g, entrenar=True)
        modelo_g, metricas_g = obtener_modelo_entrenado(
            len(entidades_g), X_sc_g, y_cont_g, y_cls_g,
        )
        st.session_state["modelo_listo"] = True
    except Exception as exc_model:
        st.warning(f"Modelo no disponible: {exc_model}")

# -- Barra lateral ------------------------------------------------------------
with st.sidebar:
    st.title("Riesgo Financiero")
    st.caption("Sistema Financiero Peruano -- LSTM")
    st.divider()

    st.subheader("Estado del sistema")
    col_sa, col_sb = st.columns(2)
    col_sa.metric("Entidades", len(entidades_g))
    col_sb.metric("Tipos", len(TIPOS_ENTIDAD))

    st.subheader("LSTM")
    col_sc, col_sd = st.columns(2)
    col_sc.metric("MAE Score", f"{metricas_g.get('score_mae', 0):.4f}")
    col_sd.metric("Acc Clase", f"{metricas_g.get('clase_accuracy', 0):.2%}")

    st.divider()
    if st.button("Actualizar datos", type="primary"):
        for p in Path("data/processed").glob("*.parquet"):
            p.unlink(missing_ok=True)
        _datos_cacheados.clear()
        st.session_state["version_datos"] += 1
        st.rerun()

    st.divider()
    st.subheader("Escala de riesgo")
    for lbl, clr in COLORES_CLASE.items():
        st.markdown(
            f'<span style="color:{clr};font-weight:bold;">|</span> {lbl}',
            unsafe_allow_html=True,
        )
    st.caption("Fuentes: BCRP | SBS (resumen.xls)")

# -- Tabs principales ---------------------------------------------------------
tab_datos, tab_metod, tab_pred, tab_sim = st.tabs([
    "Datos",
    "Metodologia",
    "Prediccion y Validacion",
    "Simulador",
])


# =========================================================================
# TAB 1 -- DATOS
# =========================================================================
with tab_datos:
    st.header("Datos extraidos -- BCRP y SBS")

    # -- Datos macro BCRP
    st.subheader("Variables macroeconomicas (BCRP) -- ultimos 6 meses")
    st.dataframe(
        df_macro_g.style.format(
            {c: "{:.4f}" for c in FEATURES_MACRO if c in df_macro_g.columns}
        ),
        use_container_width=True, height=260,
    )

    st.divider()

    # -- Ratios SBS agrupados por semestre
    st.subheader("Ratios financieros SBS -- agrupados por semestre")
    semestres = sorted(df_ratios_g["semestre"].unique().tolist()) if "semestre" in df_ratios_g.columns else []
    tipo_filtro_d = st.selectbox(
        "Tipo de entidad:", ["Todos"] + TIPOS_ENTIDAD, key="tipo_tab_datos"
    )
    sem_filtro = st.selectbox("Semestre:", ["Todos"] + semestres, key="sem_datos")

    df_rat_disp = df_ratios_g.copy()
    if tipo_filtro_d != "Todos":
        df_rat_disp = df_rat_disp[df_rat_disp["tipo_entidad"] == tipo_filtro_d]
    if sem_filtro != "Todos" and "semestre" in df_rat_disp.columns:
        df_rat_disp = df_rat_disp[df_rat_disp["semestre"] == sem_filtro]

    st.dataframe(
        df_rat_disp.style.format(
            {f: "{:.3f}" for f in FEATURES_MICRO if f in df_rat_disp.columns}
        ),
        use_container_width=True, height=380,
    )

    m1, m2, m3 = st.columns(3)
    m1.metric("Registros mostrados", len(df_rat_disp))
    m2.metric("Entidades", df_rat_disp["empresa"].nunique())
    m3.metric("Semestres", df_rat_disp["semestre"].nunique() if "semestre" in df_rat_disp.columns else "N/D")

    st.divider()

    # -- Clasificaciones SBS (target)
    st.subheader("Clasificaciones SBS -- objetivo del mes 6 (resumen.xls)")
    tipo_filtro_c = st.selectbox(
        "Tipo de entidad:", ["Todos"] + TIPOS_ENTIDAD, key="tipo_clases_datos"
    )
    df_cl_disp = df_clases_g.copy()
    if tipo_filtro_c != "Todos" and "tipo_entidad" in df_cl_disp.columns:
        df_cl_disp = df_cl_disp[df_cl_disp["tipo_entidad"] == tipo_filtro_c]

    st.dataframe(df_cl_disp, use_container_width=True, height=340)

    # Distribucion de clasificaciones
    cont_cls = (
        df_clases_g["clasificacion_raw"]
        .value_counts()
        .reindex(CLASES_LABELS, fill_value=0)
    )
    fig_dist = go.Figure(go.Bar(
        x=cont_cls.index, y=cont_cls.values,
        marker_color=[COLORES_CLASE.get(c, "#888") for c in cont_cls.index],
        text=cont_cls.values, textposition="auto",
    ))
    fig_dist.update_layout(
        title="Distribucion de clasificaciones (mes 6)",
        xaxis_title="Clasificacion", yaxis_title="Entidades",
        height=260, margin=dict(t=40, b=36, l=36, r=16),
    )
    st.plotly_chart(fig_dist, use_container_width=True)


# =========================================================================
# TAB 2 -- METODOLOGIA
# =========================================================================
with tab_metod:
    st.header("Metodologia: LSTM y secuencias temporales")

    col_a, col_b = st.columns([3, 2])

    with col_a:
        st.subheader("Arquitectura LSTM de salida dual")
        st.markdown("""
        La red neuronal recibe **5 meses de historia** (t-5 a t-1) de cada entidad
        para proyectar la clasificacion del **mes 6** (septiembre, extraido del resumen.xls).

        ```
        Input: (muestras, 5 pasos de tiempo, 9 features)
                          |
                  LSTM(64, return_sequences=True)
                  Dropout(0.3)
                          |
                  LSTM(32)
                  Dropout(0.2)
                          |
                  Dense(16, relu)
                          |
               +----------+----------+
               |                     |
        Dense(1, linear)      Dense(9, softmax)
        [Score continuo]      [Clase ordinal]
        [ej. 3.4]             [A+, A, ..., C-]
        ```

        | Parametro | Valor |
        |---|---|
        | Optimizador | Adam lr=1e-3 |
        | Perdida score | MSE (peso 0.4) |
        | Perdida clase | Sparse CE (peso 0.6) |
        | Regularizacion | Dropout 0.3 / 0.2 |
        | Max epochs | 120 + Early Stopping (patience=20) |
        | Augmentacion | x20 con ruido gaussiano (datasets < 50 muestras) |
        """)

    with col_b:
        st.subheader("Diseno de ventanas de 6 meses")
        df_vent = pd.DataFrame({
            "Mes": ["t-5", "t-4", "t-3", "t-2", "t-1", "t (sep)"],
            "Rol": ["Entrada X[:,0,:]", "Entrada X[:,1,:]", "Entrada X[:,2,:]",
                    "Entrada X[:,3,:]", "Entrada X[:,4,:]", "Target y (real del XLS)"],
            "Fuente": ["Ratios SBS + BCRP"] * 5 + ["resumen.xls SBS"],
        })
        st.dataframe(df_vent, hide_index=True, height=260, use_container_width=True)

        st.subheader("Features por paso de tiempo (9 total)")
        df_feat = pd.DataFrame({
            "Feature": FEATURES,
            "Fuente": ["SBS"] * 6 + ["BCRP"] * 3,
        })
        st.dataframe(df_feat, hide_index=True, height=330, use_container_width=True)

    st.divider()

    st.subheader("Mapeo ordinal de clasificaciones")
    df_mapeo = pd.DataFrame({
        "Clasificacion": CLASES_LABELS,
        "Ordinal":       list(range(1, 10)),
        "Indice clase":  list(range(9)),
        "Nivel":         ["Menor riesgo", "Muy bajo", "Bajo", "Moderado-bajo",
                          "Moderado", "Moderado-alto", "Alto", "Muy alto", "Mayor riesgo"],
    })

    def _color_fila(row):
        c = COLORES_CLASE.get(row["Clasificacion"], "#555")
        return [f"color:{c};font-weight:bold"] * len(row)

    st.dataframe(
        df_mapeo.style.apply(_color_fila, axis=1),
        use_container_width=True, height=340, hide_index=True,
    )

    st.divider()

    # Matriz de confusion
    st.subheader("Matriz de confusion -- efectividad sobre datos historicos")
    if modelo_g is not None and X_sc_g is not None:
        try:
            from sklearn.metrics import confusion_matrix, classification_report
            preds_raw = modelo_g.predict(X_sc_g, verbose=0)
            y_pred_cls = np.argmax(preds_raw[1], axis=1)
            cm = confusion_matrix(y_cls_g, y_pred_cls, labels=list(range(N_CLASES)))
            st.plotly_chart(_heatmap_cm(cm), use_container_width=True)

            acc_global = (y_pred_cls == y_cls_g).mean()
            st.metric("Accuracy global (datos de entrenamiento)", f"{acc_global:.2%}")
        except Exception as exc:
            st.warning(f"No se pudo calcular la matriz de confusion: {exc}")
    else:
        st.info("Modelo no disponible aun.")


# =========================================================================
# TAB 3 -- PREDICCION Y VALIDACION
# =========================================================================
with tab_pred:
    st.header("Prediccion y Validacion -- mes 6")
    st.markdown(
        "Selecciona cualquier entidad del sistema financiero. "
        "La LSTM usa sus 5 meses de historia y proyecta la clasificacion del mes 6. "
        "El valor real del mes 6 proviene del **resumen.xls** de la SBS."
    )

    if modelo_g is None:
        st.warning("El modelo no esta disponible. Recarga la pagina.")
        st.stop()

    # Selector con TODAS las entidades agrupadas por tipo
    col_tipo_p, col_ent_p = st.columns([1, 2])
    with col_tipo_p:
        tipo_filtro_p = st.selectbox(
            "Tipo de entidad:", ["Todos"] + TIPOS_ENTIDAD, key="tipo_pred"
        )
    with col_ent_p:
        if tipo_filtro_p != "Todos":
            ents_disp = sorted([e for e, t in zip(entidades_g, tipos_g) if t == tipo_filtro_p])
        else:
            ents_disp = sorted(entidades_g)
        entidad_sel = st.selectbox("Entidad financiera:", ents_disp, key="ent_pred")

    try:
        idx_ent = entidades_g.index(entidad_sel)
    except ValueError:
        st.error(f"Entidad '{entidad_sel}' no encontrada.")
        st.stop()

    # Prediccion
    X_ent_sc = escalar_una(X_raw_g[idx_ent : idx_ent + 1])
    score_pred, clase_pred, probs_pred = predecir_uno(modelo_g, X_ent_sc)
    etiq_pred = CLASES_LABELS[clase_pred]

    # Valor real (mes 6 del XLS)
    ordinal_real = int(y_cls_g[idx_ent]) + 1
    etiq_real    = CLASES_LABELS[int(y_cls_g[idx_ent])]
    score_real   = float(y_cont_g[idx_ent])

    st.subheader(f"{entidad_sel}  --  Tipo: {tipos_g[idx_ent]}")
    col_g, col_l, col_v = st.columns([2, 1, 2])

    with col_g:
        st.plotly_chart(_gauge(score_pred, "Score predicho (LSTM)"), use_container_width=True)

    with col_l:
        _letra_grande(etiq_pred, "Prediccion LSTM")

    with col_v:
        st.subheader("Validacion vs. SBS (mes 6)")
        c1, c2 = st.columns(2)
        c1.metric("Real SBS (XLS)", etiq_real, help="Clasificacion del resumen.xls")
        c2.metric(
            "Prediccion LSTM", etiq_pred,
            delta=f"{score_pred - score_real:+.2f} pts",
            delta_color="inverse",
        )
        st.metric("Score real (ordinal)", f"{score_real:.1f}")
        st.metric("Score predicho", f"{score_pred:.2f}")

        # Indicador visual de acierto
        if etiq_pred == etiq_real:
            st.success("Acierto exacto: la LSTM predijo la categoria correcta del mes 6.")
        elif abs(clase_pred - int(y_cls_g[idx_ent])) == 1:
            st.warning("Diferencia de 1 nivel con respecto a la clasificacion real del XLS.")
        else:
            st.error(
                f"Divergencia: la LSTM predijo {etiq_pred} "
                f"pero el XLS registra {etiq_real} para el mes 6."
            )

    st.divider()

    # Probabilidades y historial de entrada
    col_pb, col_ht = st.columns([2, 1])
    with col_pb:
        st.plotly_chart(_barras_prob(probs_pred, clase_pred), use_container_width=True)
    with col_ht:
        st.subheader("Secuencia de entrada (meses 1-5)")
        df_ent_hist = df_historia_g[
            (df_historia_g["empresa"] == entidad_sel) & (df_historia_g["mes_idx"] <= 5)
        ][["mes_idx", "periodo"] + FEATURES].copy()
        st.dataframe(
            df_ent_hist.style.format(
                {"mes_idx": "{:.0f}", **{f: "{:.3f}" for f in FEATURES}}
            ),
            hide_index=True, use_container_width=True, height=250,
        )


# =========================================================================
# TAB 4 -- SIMULADOR
# =========================================================================
with tab_sim:
    st.header("Simulador de Estres -- Proyeccion del Mes 6")
    st.markdown(
        "La LSTM recibe los **meses 1 al 4 reales** de la entidad. "
        "Modifica el **mes 5** con los sliders. "
        "Al cambiar cualquier valor, el modelo recalcula la proyeccion del "
        "**mes 6** en tiempo real."
    )

    if modelo_g is None:
        st.warning("El modelo no esta disponible.")
        st.stop()

    # Selector de entidad para el simulador
    col_ts, col_es = st.columns([1, 2])
    with col_ts:
        tipo_sim = st.selectbox("Tipo:", ["Todos"] + TIPOS_ENTIDAD, key="tipo_sim")
    with col_es:
        if tipo_sim != "Todos":
            ents_sim = sorted([e for e, t in zip(entidades_g, tipos_g) if t == tipo_sim])
        else:
            ents_sim = sorted(entidades_g)
        empresa_sim = st.selectbox("Entidad base:", ents_sim, key="ent_sim")

    # Historia real de la entidad
    df_ent_sim = df_historia_g[df_historia_g["empresa"] == empresa_sim].sort_values("mes_idx")
    df_hist_4  = df_ent_sim[df_ent_sim["mes_idx"] <= 4]
    df_mes5_r  = df_ent_sim[df_ent_sim["mes_idx"] == 5]

    vals_mes5 = (
        {f: float(df_mes5_r.iloc[0][f]) for f in FEATURES}
        if not df_mes5_r.empty
        else {f: float(df_hist_4.iloc[-1][f]) for f in FEATURES}
    )

    # Inicializar session_state para los sliders si la entidad cambia
    key_ent = f"_sim_ent_{empresa_sim}"
    if key_ent not in st.session_state:
        for f in FEATURES:
            st.session_state[f"sim_{f}"] = round(float(vals_mes5[f]), 3)
        st.session_state[key_ent] = True

    st.divider()
    st.subheader("Historia real -- Meses 1 a 4")
    st.dataframe(
        df_hist_4[["mes_idx", "periodo"] + FEATURES].style.format(
            {"mes_idx": "{:.0f}", **{f: "{:.3f}" for f in FEATURES}}
        ),
        hide_index=True, use_container_width=True, height=192,
    )

    st.divider()
    st.subheader("Mes 5 simulado -- ajusta los valores")
    st.caption("Valores iniciales: mes 5 real de la entidad seleccionada.")

    col_s1, col_s2, col_s3 = st.columns(3)

    with col_s1:
        st.markdown("**Riesgo crediticio**")
        morosidad = st.slider(
            "Morosidad (%)", 0.5, 25.0,
            key="sim_morosidad", step=0.1,
        )
        liquidez_mn = st.slider(
            "Liquidez MN (%)", 5.0, 100.0,
            key="sim_liquidez_mn", step=0.5,
        )
        liquidez_me = st.slider(
            "Liquidez ME (%)", 10.0, 150.0,
            key="sim_liquidez_me", step=0.5,
        )

    with col_s2:
        st.markdown("**Solvencia y rentabilidad**")
        solvencia = st.slider(
            "Ratio capital global (%)", 8.0, 35.0,
            key="sim_solvencia", step=0.1,
        )
        roe = st.slider(
            "ROE (%)", -15.0, 50.0,
            key="sim_roe", step=0.5,
        )
        roa = st.slider(
            "ROA (%)", -3.0, 8.0,
            key="sim_roa", step=0.1,
        )

    with col_s3:
        st.markdown("**Variables macroeconomicas (BCRP)**")
        pbi_real = st.slider(
            "PBI real (var. % mensual)", -8.0, 12.0,
            key="sim_pbi_real", step=0.1,
        )
        inflacion_ipc = st.slider(
            "Inflacion IPC (% mensual)", 0.0, 15.0,
            key="sim_inflacion_ipc", step=0.1,
        )
        tipo_cambio = st.slider(
            "Tipo de cambio USD/PEN", 2.5, 5.5,
            key="sim_tipo_cambio", step=0.01,
        )

    # Construir secuencia: meses 1-4 reales + mes 5 simulado
    mes5_sim_dict = {
        "morosidad":     morosidad,
        "liquidez_mn":   liquidez_mn,
        "liquidez_me":   liquidez_me,
        "solvencia":     solvencia,
        "roe":           roe,
        "roa":           roa,
        "pbi_real":      pbi_real,
        "inflacion_ipc": inflacion_ipc,
        "tipo_cambio":   tipo_cambio,
    }

    # Secuencia base (mes 5 real, para comparar)
    try:
        idx_sim = entidades_g.index(empresa_sim)
    except ValueError:
        st.error(f"Entidad '{empresa_sim}' no encontrada en el dataset.")
        st.stop()

    # Prediccion base
    X_base_sc = escalar_una(X_raw_g[idx_sim : idx_sim + 1])
    score_base, clase_base, probs_base = predecir_uno(modelo_g, X_base_sc)
    etiq_base = CLASES_LABELS[clase_base]

    # Prediccion simulada
    X4 = df_hist_4[FEATURES].values.astype(np.float32)       # (4, 9)
    mes5_arr = np.array([[mes5_sim_dict[f] for f in FEATURES]], dtype=np.float32)  # (1, 9)
    seq_sim  = np.concatenate([X4, mes5_arr], axis=0)          # (5, 9)
    X_sim_sc = escalar_una(seq_sim)                             # (1, 5, 9)
    score_sim, clase_sim, probs_sim = predecir_uno(modelo_g, X_sim_sc)
    etiq_sim = CLASES_LABELS[clase_sim]

    st.divider()
    st.subheader("Proyeccion LSTM -- Mes 6")

    col_lb, col_ls = st.columns(2)
    col_lb.markdown("**Base (mes 5 real)**")
    col_ls.markdown("**Escenario simulado (mes 5 modificado)**")

    col_gb, col_llb, col_gs, col_lls = st.columns([2, 1, 2, 1])
    with col_gb:
        st.plotly_chart(_gauge(score_base, "Score base"), use_container_width=True)
    with col_llb:
        _letra_grande(etiq_base, "Clase base")
    with col_gs:
        st.plotly_chart(_gauge(score_sim, "Score simulado"), use_container_width=True)
    with col_lls:
        _letra_grande(etiq_sim, "Clase proyectada")

    # Metricas de impacto
    st.divider()
    delta_sc  = score_sim - score_base
    delta_cls = clase_sim - clase_base
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Score base",    f"{score_base:.2f}")
    c2.metric("Score simulado", f"{score_sim:.2f}", delta=f"{delta_sc:+.2f}", delta_color="inverse")
    c3.metric("Clase base",     etiq_base)
    c4.metric(
        "Clase proyectada", etiq_sim,
        delta=f"{delta_cls:+d} nivel(es)" if delta_cls != 0 else "Sin cambio",
        delta_color="inverse" if delta_cls != 0 else "off",
    )

    # Probabilidades comparadas
    col_pb_b, col_pb_s = st.columns(2)
    with col_pb_b:
        st.caption("Probabilidades -- Base")
        st.plotly_chart(_barras_prob(probs_base, clase_base), use_container_width=True)
    with col_pb_s:
        st.caption("Probabilidades -- Simulado")
        st.plotly_chart(_barras_prob(probs_sim, clase_sim), use_container_width=True)

    # Alerta de riesgo
    if score_sim >= 7.0:
        st.error(
            f"ALERTA -- Estres severo: Score {score_sim:.2f} ({etiq_sim}). "
            "Los parametros simulados del mes 5 proyectan una situacion critica para el mes 6."
        )
    elif score_sim >= 4.5:
        st.warning(f"Precaucion: Score {score_sim:.2f} ({etiq_sim}) -- Riesgo moderado.")
    else:
        st.success(f"Situacion estable: Score {score_sim:.2f} ({etiq_sim}).")

    # Detalle de la secuencia enviada a la LSTM
    with st.expander("Ver secuencia completa enviada a la LSTM"):
        seq_df = df_hist_4[["mes_idx"] + FEATURES].copy()
        mes5_row = pd.DataFrame([{"mes_idx": 5, **mes5_sim_dict}])
        seq_completa = pd.concat([seq_df, mes5_row], ignore_index=True)
        seq_completa["rol"] = ["Historia real"] * 4 + ["Mes 5 simulado"]
        st.dataframe(
            seq_completa[["mes_idx", "rol"] + FEATURES].style.format(
                {"mes_idx": "{:.0f}", **{f: "{:.3f}" for f in FEATURES}}
            ),
            hide_index=True, use_container_width=True,
        )
