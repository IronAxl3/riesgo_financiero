"""
data_bcrp.py
Extrae variables macroeconómicas históricas desde la API del BCRP.

Series utilizadas:
    PBI real mensual          : PN01770AM
    Inflación IPC mensual     : PN01288PM
    Tipo de cambio USD/PEN    : PD04638PD

Prioridad:
    1. bcrpy (wrapper oficial no-oficial del BCRP)
    2. API REST directa del BCRP como fallback
"""

import io
import logging
from datetime import datetime

import pandas as pd
import requests

logger = logging.getLogger(__name__)

# Configuración de series
SERIES_CONFIG = {
    "pbi_real": "PN01770AM",
    "inflacion_ipc": "PN01288PM",
    "tipo_cambio": "PD04638PD",
}

# Parámetros temporales por defecto
FECHA_INICIO = "2015-1"
FECHA_FIN_DEFAULT = datetime.now().strftime("%Y-%-m") if hasattr(datetime, "strptime") else "2025-1"


def _fetch_bcrpy(series_id: str, fecha_inicio: str, fecha_fin: str) -> pd.Series:
    """Intenta obtener una serie usando la librería bcrpy."""
    try:
        import bcrpy  # noqa: PLC0415
        serie = bcrpy.Serie(series_id)
        df = serie.get(inicio=fecha_inicio, fin=fecha_fin)
        if isinstance(df, pd.DataFrame):
            col = df.columns[0]
            return df[col].rename(series_id)
        if isinstance(df, pd.Series):
            return df.rename(series_id)
        raise ValueError("bcrpy devolvió un tipo inesperado.")
    except Exception as exc:
        logger.warning("bcrpy falló para %s: %s. Usando API REST.", series_id, exc)
        raise


def _fetch_api_rest(series_id: str, fecha_inicio: str, fecha_fin: str) -> pd.Series:
    """
    Fallback: consulta directa a la API REST del BCRP.
    Endpoint: https://estadisticas.bcrp.gob.pe/estadisticas/series/api/<codigo>/json/<inicio>/<fin>
    """
    url = (
        f"https://estadisticas.bcrp.gob.pe/estadisticas/series/api/"
        f"{series_id}/json/{fecha_inicio}/{fecha_fin}"
    )
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    periodos = data.get("periods", [])
    registros = []
    for p in periodos:
        nombre_periodo = p.get("name", "")
        valor_str = p.get("values", [""])[0]
        try:
            valor = float(valor_str.replace(",", "."))
        except (ValueError, AttributeError):
            valor = None
        registros.append({"periodo": nombre_periodo, series_id: valor})

    df = pd.DataFrame(registros).set_index("periodo")
    return df[series_id].rename(series_id)


def obtener_macroeconomicos(
    fecha_inicio: str = FECHA_INICIO,
    fecha_fin: str | None = None,
) -> pd.DataFrame:
    """
    Retorna un DataFrame con PBI, inflación y tipo de cambio del BCRP.

    Parámetros
    ----------
    fecha_inicio : str
        Formato 'YYYY-M' (ej. '2015-1')
    fecha_fin : str, opcional
        Formato 'YYYY-M'. Por defecto: mes actual.

    Retorna
    -------
    pd.DataFrame
        Columnas: pbi_real, inflacion_ipc, tipo_cambio. Índice: periodo.
    """
    if fecha_fin is None:
        now = datetime.now()
        fecha_fin = f"{now.year}-{now.month}"

    series_list = []

    for nombre, codigo in SERIES_CONFIG.items():
        try:
            serie = _fetch_bcrpy(codigo, fecha_inicio, fecha_fin)
        except Exception:
            try:
                serie = _fetch_api_rest(codigo, fecha_inicio, fecha_fin)
            except Exception as exc2:
                logger.error("No se pudo obtener la serie %s: %s", nombre, exc2)
                serie = pd.Series(name=codigo, dtype=float)

        serie.name = nombre
        series_list.append(serie)

    df = pd.concat(series_list, axis=1)
    df.index.name = "periodo"
    df.dropna(how="all", inplace=True)

    logger.info("BCRP: %d periodos x %d columnas obtenidos.", *df.shape)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    resultado = obtener_macroeconomicos()
    print(resultado.tail(10))
    print(f"\nTotal de registros: {len(resultado)}")
