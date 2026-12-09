"""
sbs_anual_parser.py
Parser oficial de los reportes anuales de indicadores financieros publicados por la SBS
al cierre de diciembre (`data/raw/sbs_anual/{Tipo}_{Codigo}_di{Anio}.xls`, 2012-2025)
para Bancos (B-2401), Financieras (B-3301), CMAC (C-1301) y CRAC (C-2301).

Lee prioritariamente con `engine="calamine"` (soportando XLSX y XLS binario sin warnings
de deprecación) y conserva `NaN` reales cuando un indicador no aplica a una tipología.
"""

from __future__ import annotations

import argparse
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR

logger = logging.getLogger(__name__)

RAW_SBS_ANUAL_DIR = DATA_RAW_DIR / "sbs_anual"
OUTPUT_SBS_ANUAL_PATH = DATA_PROCESSED_DIR / "sbs_anual_indicadores.parquet"

_PATRON_ARCHIVO = re.compile(
    r"^(Banco|Financiera|Caja_Municipal|Caja_Rural)_([A-Z]-\d{4})_di(\d{4})\.xls$",
    re.IGNORECASE,
)

_PATRON_AGREGADO = re.compile(r"^(TOTAL|PROMEDIO)\b", re.IGNORECASE)

_NULOS_TEXTO = {"", "-", "--", "n.a.", "n.d.", "s.i.", "na", "nd", "nan", "none", "*"}

COLUMNAS_INDICADORES = [
    "rcg_pct",
    "apalancamiento_veces",
    "morosidad_sbs_pct",
    "morosidad_90d_pct",
    "refinanciados_pct",
    "provisiones_atrasados_pct",
    "cartera_alto_riesgo_pct",
    "eficiencia_operativa_pct",
    "gastos_admin_pct",
    "roe_anualizado_pct",
    "roa_anualizado_pct",
    "liquidez_mn_pct",
    "liquidez_me_pct",
]


def _normalizar_clave(texto: object) -> str:
    s = unicodedata.normalize("NFKD", str(texto or ""))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", s).strip().lower()


def _mapear_indicador(etiqueta_raw: object) -> str | None:
    """Mapea la etiqueta oficial de la fila SBS al nombre normalizado de columna."""
    if pd.isna(etiqueta_raw):
        return None
    s = _normalizar_clave(etiqueta_raw)
    if not s:
        return None

    if s.startswith("ratio de capital global"):
        return "rcg_pct"
    if s.startswith("pasivo total / capital social y reservas"):
        return "apalancamiento_veces"

    if "90 dias de atraso / creditos directos" in s:
        return "morosidad_90d_pct"

    if (
        s.startswith("cartera atrasada / creditos directos")
        or (s.startswith("creditos atrasados") and "/ creditos directos" in s)
    ) and not any(tok in s for tok in ("90 dias", "m.n.", " mn", "m.e.", " me")):
        return "morosidad_sbs_pct"

    if s.startswith("creditos refinanciados y reestructurados / creditos directos"):
        return "refinanciados_pct"

    if s.startswith("provisiones / cartera atrasada") or s.startswith("provisiones / creditos atrasados"):
        return "provisiones_atrasados_pct"

    if s.startswith("cartera de alto riesgo / creditos directos"):
        return "cartera_alto_riesgo_pct"

    if s.startswith("gastos de operacion") and "margen financiero total" in s:
        return "eficiencia_operativa_pct"

    if s.startswith("gastos de administracion anualizado"):
        return "gastos_admin_pct"

    if (
        s.startswith("utilidad neta anualizada / patrimonio promedio")
        or s.startswith("utilidad anualizada / patrimonio promedio")
        or s.startswith("utilidad neta anualizada sobre patrimonio promedio")
    ):
        return "roe_anualizado_pct"

    if (
        s.startswith("utilidad neta anualizada / activo promedio")
        or s.startswith("utilidad anualizada / activo promedio")
        or s.startswith("utilidad neta anualizada sobre activo promedio")
    ):
        return "roa_anualizado_pct"

    if s.startswith("ratio de liquidez") and ("m.n." in s or " mn" in s):
        return "liquidez_mn_pct"

    if s.startswith("ratio de liquidez") and ("m.e." in s or " me" in s):
        return "liquidez_me_pct"

    return None


def _leer_excel_sbs_sin_warnings(ruta: Path) -> pd.DataFrame:
    """Lee la primera hoja del Excel SBS priorizando `engine='calamine'`."""
    try:
        return pd.read_excel(ruta, sheet_name=0, engine="calamine", header=None)
    except Exception as exc_calamine:
        cabecera = ruta.read_bytes()[:8]
        engine_respaldo = "openpyxl" if cabecera.startswith(b"PK\x03\x04") else "xlrd"
        logger.warning(
            "Fallo lectura con calamine en %s (%s); usando respaldo %s.",
            ruta.name,
            exc_calamine,
            engine_respaldo,
        )
        return pd.read_excel(ruta, sheet_name=0, engine=engine_respaldo, header=None)


def _a_float(valor: object) -> float:
    if pd.isna(valor):
        return np.nan
    if isinstance(valor, (int, float, np.number)):
        return float(valor)
    s = re.sub(r"\s+", "", str(valor)).replace(",", "")
    if s.lower() in _NULOS_TEXTO:
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def _detectar_fila_entidades(df: pd.DataFrame) -> int:
    """Localiza la fila cabecera donde aparecen los nombres de las entidades en columnas 1..N."""
    limite = min(15, len(df))
    for r_idx in range(limite):
        celdas = [
            re.sub(r"\s+", " ", str(v)).strip()
            for v in df.iloc[r_idx, 1:].tolist()
            if pd.notna(v) and str(v).strip()
        ]
        if len(celdas) >= 3 and not all(re.fullmatch(r"[\d.,\-/+]+", c) for c in celdas):
            return r_idx
    raise ValueError("No se encontró fila de cabecera de entidades en las primeras 15 filas.")


def parsear_archivo_sbs_anual(ruta: Path) -> pd.DataFrame:
    """Parsea un archivo `{Tipo}_{Codigo}_di{Anio}.xls` y retorna filas por entidad."""
    match = _PATRON_ARCHIVO.match(ruta.name)
    if not match:
        raise ValueError(f"Nombre de archivo no sigue convención SBS anual: {ruta.name}")

    tipo_sbs, codigo_reporte, anio_str = match.groups()
    anio = int(anio_str)
    periodo = f"{anio:04d}-12"

    df = _leer_excel_sbs_sin_warnings(ruta)
    hdr_idx = _detectar_fila_entidades(df)

    # Extraer columnas de entidades reales saltando separadores NaN y columnas TOTAL/PROMEDIO
    columnas_entidades: list[tuple[int, str]] = []
    for col_idx in range(1, df.shape[1]):
        val = df.iloc[hdr_idx, col_idx]
        if pd.isna(val):
            continue
        nombre = re.sub(r"\s+", " ", str(val)).strip()
        if not nombre or _PATRON_AGREGADO.match(nombre):
            continue
        columnas_entidades.append((col_idx, nombre))

    if not columnas_entidades:
        raise ValueError(f"Sin columnas de entidades válidas en {ruta.name} (hdr_idx={hdr_idx}).")

    # Mapear filas de indicadores disponibles en el archivo
    filas_indicador: dict[str, int] = {}
    for r_idx in range(hdr_idx + 1, len(df)):
        col_ind = _mapear_indicador(df.iloc[r_idx, 0])
        if col_ind and col_ind not in filas_indicador:
            filas_indicador[col_ind] = r_idx

    registros: list[dict[str, Any]] = []
    for col_idx, entidad_raw in columnas_entidades:
        fila_out: dict[str, Any] = {
            "anio": anio,
            "periodo": periodo,
            "tipo_sbs": tipo_sbs,
            "codigo_reporte": codigo_reporte,
            "entidad_raw": entidad_raw,
        }
        todos_nan = True
        for col_ind in COLUMNAS_INDICADORES:
            if col_ind in filas_indicador:
                val_num = _a_float(df.iloc[filas_indicador[col_ind], col_idx])
                if not np.isnan(val_num):
                    todos_nan = False
                fila_out[col_ind] = val_num
            else:
                fila_out[col_ind] = np.nan

        if todos_nan:
            logger.debug("Columna sin datos numéricos descartada en %s: %s", ruta.name, entidad_raw)
            continue
        registros.append(fila_out)

    return pd.DataFrame(registros)


def consolidar_indicadores_anuales(
    raw_dir: Path = RAW_SBS_ANUAL_DIR,
    output_path: Path = OUTPUT_SBS_ANUAL_PATH,
) -> pd.DataFrame:
    """Parsea todos los Excel anuales SBS de `raw_dir` y guarda el parquet consolidado."""
    archivos = sorted(raw_dir.glob("*.xls"))
    if not archivos:
        raise FileNotFoundError(f"No se encontraron archivos .xls en {raw_dir}")

    partes: list[pd.DataFrame] = []
    for ruta in archivos:
        df_arch = parsear_archivo_sbs_anual(ruta)
        partes.append(df_arch)

    df_total = (
        pd.concat(partes, ignore_index=True)
        .sort_values(["anio", "tipo_sbs", "entidad_raw"])
        .reset_index(drop=True)
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_total.to_parquet(output_path, index=False)
    logger.info(
        "Indicadores anuales SBS consolidados: %d archivos -> %d filas (%d-%d) en %s.",
        len(archivos),
        len(df_total),
        int(df_total["anio"].min()),
        int(df_total["anio"].max()),
        output_path,
    )
    return df_total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Parsea los reportes anuales oficiales SBS (data/raw/sbs_anual/*.xls) a parquet."
    )
    parser.add_argument("--raw-dir", type=Path, default=RAW_SBS_ANUAL_DIR, help="Carpeta con archivos .xls anuales.")
    parser.add_argument("--output", type=Path, default=OUTPUT_SBS_ANUAL_PATH, help="Ruta parquet de salida.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    df = consolidar_indicadores_anuales(raw_dir=args.raw_dir, output_path=args.output)
    pct_nan_rcg = df["rcg_pct"].isna().mean() * 100.0
    print(
        f"OK | Filas={len(df)} | Años={int(df['anio'].min())}-{int(df['anio'].max())} "
        f"({df['anio'].nunique()} años) | Tipologías={sorted(df['tipo_sbs'].unique().tolist())} | "
        f"NaN RCG={pct_nan_rcg:.2f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
