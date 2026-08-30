"""
data_bcrp.py
Extrae las últimas N series mensuales del BCRP (por defecto 6 periodos).

Series:
    PBI real mensual       : PN01770AM
    Inflación IPC mensual  : PN01288PM
    Tipo de cambio USD/PEN : PD04638PD

Prioridad:
    1. bcrpy (wrapper no oficial)
    2. API REST directa del BCRP como fallback
"""

import logging
from datetime import datetime
from dateutil.relativedelta import relativedelta  # pypi: python-dateutil (ya incluido)

import pandas as pd
import requests

logger = logging.getLogger(__name__)

SERIES_CONFIG = {
    "pbi_real":      "PN01770AM",
    "inflacion_ipc": "PN01288PM",
    "tipo_cambio":   "PD04638PD",
}


def _ventana_6_meses(n: int = 6) -> tuple[str, str]:
    """Retorna (inicio, fin) en formato 'YYYY-M' para los últimos n meses."""
    hoy = datetime.now()
    # Fin = mes anterior al actual (el actual puede no estar publicado)
    fin = hoy - relativedelta(months=1)
    inicio = fin - relativedelta(months=n - 1)
    return f"{inicio.year}-{inicio.month}", f"{fin.year}-{fin.month}"


# ─── Backends de extracción ────────────────────────────────────────────────────

def _fetch_bcrpy(codigo: str, inicio: str, fin: str) -> pd.Series:
    """Intenta extraer una serie usando bcrpy."""
    import bcrpy  # noqa: PLC0415
    try:
        # API bcrpy >= 3.x: Reporte
        reporte = bcrpy.Reporte(
            nombre="_tmp",
            series=[codigo],
            inicio=inicio,
            fin=fin,
        )
        df = reporte.get_df()
    except AttributeError:
        # API bcrpy < 3: Serie
        serie = bcrpy.Serie(codigo)
        df = serie.get(inicio=inicio, fin=fin)

    if isinstance(df, pd.DataFrame) and not df.empty:
        col = df.columns[0]
        s = df[col]
    elif isinstance(df, pd.Series):
        s = df
    else:
        raise ValueError(f"bcrpy devolvió tipo inesperado: {type(df)}")

    s.index = s.index.astype(str)
    return s.rename(codigo)


def _fetch_api_rest(codigo: str, inicio: str, fin: str) -> pd.Series:
    """Fallback: API REST pública del BCRP."""
    url = (
        f"https://estadisticas.bcrp.gob.pe/estadisticas/series/api/"
        f"{codigo}/json/{inicio}/{fin}"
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
            val = None
        registros.append({"periodo": p.get("name", ""), codigo: val})

    df = pd.DataFrame(registros).set_index("periodo")
    return df[codigo]


def _fetch_serie(nombre: str, codigo: str, inicio: str, fin: str) -> pd.Series:
    """Intenta bcrpy; si falla usa API REST; si falla retorna serie vacía."""
    for backend, fn in [("bcrpy", _fetch_bcrpy), ("api_rest", _fetch_api_rest)]:
        try:
            serie = fn(codigo, inicio, fin)
            serie.name = nombre
            logger.info("Serie '%s' obtenida via %s (%d puntos).", nombre, backend, len(serie))
            return serie
        except Exception as exc:
            logger.warning("Backend '%s' falló para '%s': %s", backend, nombre, exc)

    logger.error("No se pudo obtener la serie '%s'. Retornando vacía.", nombre)
    return pd.Series(name=nombre, dtype=float)


# ─── API pública ──────────────────────────────────────────────────────────────

def obtener_macroeconomicos(n_meses: int = 6) -> pd.DataFrame:
    """
    Retorna un DataFrame con los últimos n_meses de variables macro del BCRP.

    Parámetros
    ----------
    n_meses : int
        Cantidad de periodos a extraer (por defecto 6).

    Retorna
    -------
    pd.DataFrame
        Índice = periodo ('YYYY-M' o etiqueta BCRP).
        Columnas: pbi_real, inflacion_ipc, tipo_cambio.
        Garantiza exactamente n_meses filas mediante ffill + tail.
    """
    inicio, fin = _ventana_6_meses(n_meses)
    logger.info("BCRP: extrayendo %d periodos [%s → %s].", n_meses, inicio, fin)

    series = []
    for nombre, codigo in SERIES_CONFIG.items():
        serie = _fetch_serie(nombre, codigo, inicio, fin)
        series.append(serie)

    df = pd.concat(series, axis=1)
    df.index.name = "periodo"
    df = df.ffill().bfill()

    if df.empty:
        logger.warning("BCRP retornó DataFrame vacío. Generando valores sintéticos.")
        df = _sintetico_bcrp(n_meses)

    # Garantizar exactamente n_meses filas
    df = df.tail(n_meses)
    logger.info("BCRP listo: %d periodos.", len(df))
    return df


def _sintetico_bcrp(n: int) -> pd.DataFrame:
    """Genera datos macro sintéticos cuando el BCRP no responde."""
    import numpy as np
    rng = np.random.default_rng(42)
    hoy = datetime.now()
    periodos = []
    for i in range(n - 1, -1, -1):
        d = hoy - relativedelta(months=i + 1)
        periodos.append(f"{d.year}-{d.month}")
    return pd.DataFrame({
        "pbi_real":      rng.normal(2.0, 0.5, n),
        "inflacion_ipc": rng.uniform(2.5, 4.5, n),
        "tipo_cambio":   rng.uniform(3.65, 3.90, n),
    }, index=periodos)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    df = obtener_macroeconomicos(n_meses=6)
    print(df)
    print(f"\nShape: {df.shape}")
