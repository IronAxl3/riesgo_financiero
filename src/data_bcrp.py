"""
data_bcrp.py
Extrae las series macroeconómicas mensuales reales del BCRP (2010-2025+)
y las normaliza al formato cronológico 'YYYY-MM' para su cruce exacto con la SBS.

Series oficiales activas del BCRP:
    PBI real (% var. interanual)       : PN01728AM
    Inflación IPC Lima (% var. 12m)    : PN01273PM
    Tipo de cambio interbancario (S/$) : PN01207PM
"""

import logging
from datetime import datetime
from dateutil.relativedelta import relativedelta

import pandas as pd
import requests

from src.config import BCRP_MACRO_PATH, FEATURES_MACRO
from src.data_sbs_ratios import formatear_periodo

logger = logging.getLogger(__name__)

SERIES_CONFIG = {
    "pbi_real":      "PN01728AM",
    "inflacion_ipc": "PN01273PM",
    "tipo_cambio":   "PN01207PM",
}


def _fetch_api_rest_lote(inicio: str = "2010-1", fin: str = "2026-12") -> pd.DataFrame:
    """Extrae las 3 series mensuales desde la API REST pública del BCRP."""
    series_list = []
    for nombre, codigo in SERIES_CONFIG.items():
        s = _fetch_serie_individual(nombre, codigo, inicio, fin)
        if s.empty:
            raise ValueError(f"La serie {nombre} ({codigo}) retornó vacía.")
        series_list.append(s)

    df = pd.concat(series_list, axis=1).sort_index()
    df.index.name = "periodo"
    # Acotar el pico de efecto base del confinamiento 2020/2021 a [-15%, +15%]
    if "pbi_real" in df.columns:
        df["pbi_real"] = df["pbi_real"].clip(lower=-15.0, upper=15.0)
    return df[FEATURES_MACRO]


def _fetch_serie_individual(nombre: str, codigo: str, inicio: str, fin: str) -> pd.Series:
    """Extrae una serie individual via API REST o bcrpy como respaldo."""
    url = (
        f"https://estadisticas.bcrp.gob.pe/estadisticas/series/api/"
        f"{codigo}/json/{inicio}/{fin}"
    )
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        registros = []
        for p in data.get("periods", []):
            periodo_iso = formatear_periodo(p.get("name", ""))
            if not isinstance(periodo_iso, str):
                continue
            val_str = (p.get("values") or [""])[0]
            try:
                val = (
                    None
                    if str(val_str).strip().lower() in ("", "n.d.", "nan")
                    else float(str(val_str).replace(",", "."))
                )
            except (ValueError, TypeError):
                val = None
            registros.append({"periodo": periodo_iso, nombre: val})
        if registros:
            s = pd.DataFrame(registros).drop_duplicates("periodo").set_index("periodo")[nombre]
            return s
    except Exception as exc:
        logger.warning("Fallo API REST individual para '%s' (%s): %s", nombre, codigo, exc)

    return pd.Series(name=nombre, dtype=float)


def obtener_macroeconomicos(
    n_meses: int | None = None,
    inicio: str = "2010-1",
    fin: str | None = None,
    forzar: bool = False,
) -> pd.DataFrame:
    """
    Retorna un DataFrame con las series macroeconómicas reales del BCRP indexadas por 'periodo' (YYYY-MM).
    Si existe caché en disco y `forzar=False`, carga desde `data/processed/bcrp_macro.parquet`.
    """
    if BCRP_MACRO_PATH.exists() and not forzar:
        df_cache = pd.read_parquet(BCRP_MACRO_PATH)
        if "periodo" in df_cache.columns:
            df_cache = df_cache.set_index("periodo")
        df_cache = df_cache.sort_index()
        if n_meses is not None:
            return df_cache.tail(n_meses)
        return df_cache

    if fin is None:
        hoy = datetime.now()
        fin = f"{hoy.year}-{hoy.month}"

    logger.info("BCRP: descargando series macroeconómicas reales [%s → %s]...", inicio, fin)

    try:
        df = _fetch_api_rest_lote(inicio=inicio, fin=fin)
    except Exception as exc:
        logger.warning("Extracción por lote BCRP falló (%s). Intentando serie por serie...", exc)
        series = [
            _fetch_serie_individual(nombre, codigo, inicio, fin)
            for nombre, codigo in SERIES_CONFIG.items()
        ]
        df = pd.concat(series, axis=1)
        df.index.name = "periodo"

    df = df.sort_index().ffill().bfill()

    if df.empty or df[FEATURES_MACRO].isna().all().all():
        raise RuntimeError("No se pudieron obtener datos reales del BCRP y no existe caché local.")

    BCRP_MACRO_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.reset_index().to_parquet(BCRP_MACRO_PATH, index=False)
    logger.info(
        "BCRP real guardado en caché (%d meses: %s → %s).",
        len(df),
        df.index.min(),
        df.index.max(),
    )

    if n_meses is not None:
        return df.tail(n_meses)
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    df_bcrp = obtener_macroeconomicos(forzar=True)
    print(df_bcrp.head())
    print(df_bcrp.tail())
    print(df_bcrp.describe().T[["min", "mean", "std", "50%", "max"]])
