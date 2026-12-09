"""
bcrp_macro.py
Extrae series macroeconómicas mensuales oficiales desde la API REST pública del BCRP
(2010-actualidad) sin clipping arbitrario ni backfill temporal (cero fuga de futuro).

Series oficiales del BCRP utilizadas:
    pbi_real        : PN01728AM — PBI real (% var. interanual 12m)
    inflacion_ipc   : PN01273PM — Inflación IPC Lima Metropolitana (% var. 12m)
    tipo_cambio     : PN01207PM — Tipo de cambio interbancario promedio mensual (S/ por US$)
    tasa_referencia : PD04722MM — Tasa de Referencia de la Política Monetaria (%)
    embig_peru      : PN01129XM — Riesgo País EMBIG Perú (pbs, desde ene-2010),
                      complementado en el tramo final si PN01129XM presenta 'n.d.' con la
                      serie mensual vigente PN43672XM (idéntica en el tramo de solapamiento).
"""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

from src.config import BCRP_MACRO_PATH
from src.data_sbs_ratios import formatear_periodo

logger = logging.getLogger(__name__)

URL_API_BCRP = "https://estadisticas.bcrp.gob.pe/estadisticas/series/api/{codigo}/json/{inicio}/{fin}"

SERIES_CONFIG: dict[str, str] = {
    "pbi_real": "PN01728AM",
    "inflacion_ipc": "PN01273PM",
    "tipo_cambio": "PN01207PM",
    "tasa_referencia": "PD04722MM",
    "embig_peru": "PN01129XM",
}

SERIES_RESPALDO_OFICIAL: dict[str, str] = {
    # Serie mensual moderna de EMBIG Perú (desde ene-2016) para cubrir rezago reciente de PN01129XM
    "embig_peru": "PN43672XM",
}

COLUMNAS_MACRO: list[str] = list(SERIES_CONFIG.keys())


def _fetch_serie_bcrp(
    nombre: str,
    codigo: str,
    inicio: str,
    fin: str,
    session: requests.Session | None = None,
) -> pd.Series:
    """Consulta una serie mensual en la API REST JSON oficial del BCRP conservando NaN reales."""
    url = URL_API_BCRP.format(codigo=codigo, inicio=inicio, fin=fin)
    cliente = session or requests
    resp = cliente.get(url, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    registros: list[dict[str, object]] = []
    for p in data.get("periods", []):
        periodo_iso = formatear_periodo(p.get("name", ""))
        if not isinstance(periodo_iso, str):
            continue
        val_str = (p.get("values") or [""])[0]
        val_clean = str(val_str).strip()
        if val_clean.lower() in ("", "n.d.", "nan", "none"):
            val = float("nan")
        else:
            try:
                val = float(val_clean.replace(",", "."))
            except ValueError:
                val = float("nan")
        registros.append({"periodo": periodo_iso, nombre: val})

    if not registros:
        raise ValueError(f"La API del BCRP devolvió 0 periodos para '{nombre}' ({codigo}) en [{inicio}, {fin}].")

    s = (
        pd.DataFrame(registros)
        .drop_duplicates("periodo")
        .set_index("periodo")[nombre]
        .astype(float)
        .sort_index()
    )
    return s


def descargar_series_bcrp(inicio: str = "2010-1", fin: str = "2026-12") -> pd.DataFrame:
    """Descarga las 5 series macroeconómicas oficiales desde la API REST del BCRP."""
    series_dict: dict[str, pd.Series] = {}
    with requests.Session() as session:
        for nombre, codigo in SERIES_CONFIG.items():
            s = _fetch_serie_bcrp(nombre, codigo, inicio, fin, session=session)
            if nombre in SERIES_RESPALDO_OFICIAL:
                codigo_alt = SERIES_RESPALDO_OFICIAL[nombre]
                try:
                    s_alt = _fetch_serie_bcrp(nombre, codigo_alt, inicio, fin, session=session)
                    s = s.combine_first(s_alt)
                    logger.info(
                        "BCRP '%s': combinado con serie oficial %s.",
                        nombre,
                        codigo_alt,
                    )
                except Exception as exc:
                    logger.warning(
                        "No se pudo consultar serie complementaria %s para '%s': %s",
                        codigo_alt,
                        nombre,
                        exc,
                    )
            series_dict[nombre] = s

    df = pd.DataFrame(series_dict).sort_index()
    df.index.name = "periodo"
    return df[COLUMNAS_MACRO]


def obtener_macroeconomicos(
    n_meses: int | None = None,
    inicio: str = "2010-1",
    fin: str | None = None,
    forzar: bool = False,
    output_path: Path = BCRP_MACRO_PATH,
) -> pd.DataFrame:
    """
    Retorna un DataFrame indexado por 'periodo' (YYYY-MM) con las series macroeconómicas
    reales del BCRP sin clipping arbitrario ni `.bfill()` (cero fuga temporal).
    """
    if output_path.exists() and not forzar:
        df_cache = pd.read_parquet(output_path)
        if set(COLUMNAS_MACRO).issubset(df_cache.columns):
            if "periodo" in df_cache.columns:
                df_cache = df_cache.set_index("periodo")
            df_cache = df_cache.sort_index()
            return df_cache.tail(n_meses) if n_meses is not None else df_cache
        logger.info("Caché BCRP sin las columnas nuevas %s; actualizando desde API...", COLUMNAS_MACRO)

    if fin is None:
        hoy = datetime.now()
        fin = f"{hoy.year}-{hoy.month}"

    logger.info("BCRP: descargando 5 series macroeconómicas reales [%s -> %s]...", inicio, fin)
    df = descargar_series_bcrp(inicio=inicio, fin=fin)

    if df.empty or df[COLUMNAS_MACRO].isna().all().all():
        raise RuntimeError("La API del BCRP no devolvió datos válidos para las series configuradas.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.reset_index().to_parquet(output_path, index=False)
    logger.info(
        "BCRP real guardado en %s (%d meses: %s -> %s).",
        output_path,
        len(df),
        df.index.min(),
        df.index.max(),
    )
    return df.tail(n_meses) if n_meses is not None else df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extrae series macroeconómicas reales desde la API REST del BCRP."
    )
    parser.add_argument("--inicio", default="2010-1", help="Periodo inicial YYYY-M (por defecto: 2010-1).")
    parser.add_argument("--fin", default=None, help="Periodo final YYYY-M (por defecto: mes actual).")
    parser.add_argument("--force", action="store_true", help="Fuerza descarga desde API ignorando caché.")
    parser.add_argument("--output", type=Path, default=BCRP_MACRO_PATH, help="Ruta parquet de salida.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    df = obtener_macroeconomicos(
        inicio=args.inicio,
        fin=args.fin,
        forzar=args.force,
        output_path=args.output,
    )
    print(
        f"OK | Filas={len(df)} | Rango=[{df.index.min()} -> {df.index.max()}] | "
        f"Columnas={list(df.columns)} | pbi_min={df['pbi_real'].min():.2f} | pbi_max={df['pbi_real'].max():.2f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
