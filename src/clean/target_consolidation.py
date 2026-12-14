"""
target_consolidation.py
Consolidación auditable del target oficial SBS ("Resumen de Clasificaciones").

Responsabilidades:
1. Leer `data/processed/sbs_clasificaciones_raw.parquet` (o consolidar desde
   `data/raw/sbs_clasificaciones/` si existen cortes locales descargados).
2. Filtrar exclusivamente las 4 tipologías objetivo (`Banco`, `Financiera`,
   `Caja Municipal`, `Caja Rural`) y homologar mediante `entity_catalog.py`.
3. Estandarizar calificaciones de fortaleza financiera institucional (`A+..E`)
   descartando filas vacías, guiones, "En proceso" o "Sin clasificación".
4. Resolver múltiples clasificadoras por `(entity_id, periodo)` mediante:
   - `rating_conservador`: peor nota (mayor riesgo ordinal) entre clasificadoras vigentes.
   - `rating_mediana`: mediana ordinal (con desempate conservador hacia mayor riesgo).
   - `n_clasificadoras` y `dispersion_clasificadoras`.
5. Auditar el match `(entity_id, periodo)` contra `sbs_financials_clean.parquet`
   y generar el reporte de distribución de clases para la Fase 3.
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

from src.clean.entity_catalog import TIPOLOGIAS_VALIDAS, generar_auditoria_homologacion, resolver_entidad
from src.config import (
    CLASIF_RAW_PATH,
    DATA_RAW_DIR,
    FINANCIALS_CLEAN_PATH,
    MAPEO_ORDINAL_COMPLETO,
    REPORTS_DIR,
    TARGET_CLEAN_PATH,
)

logger = logging.getLogger(__name__)

ESCALA_SBS_COMPLETA: dict[str, int] = dict(MAPEO_ORDINAL_COMPLETO)
ORDINAL_A_RATING: dict[int, str] = {v: k for k, v in ESCALA_SBS_COMPLETA.items()}

RAW_CLASIF_DIR = DATA_RAW_DIR / "sbs_clasificaciones"

_VALORES_INVALIDOS = {
    "",
    "-",
    "--",
    "N.D.",
    "ND",
    "S.I.",
    "SI",
    "S.C.",
    "S/C",
    "SC",
    "NAN",
    "NONE",
    "EN PROCESO",
    "SIN CLASIFICACION",
    "NO DISPONIBLE",
    "RETIRADA",
    "RET",
    "SUSPENDIDA",
    "NO APLICA",
    "N.A.",
    "NA",
}

_PATRON_RATING_INSTITUCIONAL = re.compile(r"^([A-E])([+-])?(?:\s|\(|$|\*)")


def estandarizar_calificacion_sbs(valor: object) -> str | None:
    """
    Estandariza una calificación oficial de fortaleza financiera SBS en `A+..E`.
    Normaliza modificadores `D+`/`D-` a `D` (escala de 11 niveles `A+..D, E`) y
    retorna `None` para vacíos, guiones, 'RET', 'En proceso', 'Sin clasificación'
    o escalas de deuda de corto plazo (ej. 'CP-1', 'CLA-1', 'EQL-1').
    """
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return None
    s = unicodedata.normalize("NFKD", str(valor))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"\s+", " ", s).strip().upper()

    if not s or s in _VALORES_INVALIDOS:
        return None
    if any(tok in s for tok in ("EN PROCESO", "SIN CLASIFIC", "NO DISPONIBLE", "RETIRAD", "SUSPENDID")):
        return None

    # Evitar confundir clasificaciones de instrumentos de corto plazo (CLA-1, CP-1, EQL-1, PE-1)
    if re.match(r"^(?:CP|CLA|EQL|PE|ML)\s*[-]?\s*\d", s):
        return None

    s_compacto = re.sub(r"\s*\([^)]*\)\s*", "", s).replace("*", "").strip()
    s_compacto = re.sub(r"\s+", "", s_compacto)
    if s_compacto in ("D+", "D-"):
        return "D"
    if s_compacto in ESCALA_SBS_COMPLETA:
        return s_compacto

    m = _PATRON_RATING_INSTITUCIONAL.match(s)
    if m:
        etiqueta = f"{m.group(1)}{m.group(2) or ''}"
        if etiqueta in ("D+", "D-"):
            return "D"
        if etiqueta in ESCALA_SBS_COMPLETA:
            return etiqueta
    return None


def consolidar_target_desde_df(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Filtra las 4 tipologías oficiales sobre el dataframe crudo de clasificaciones,
    estandariza notas `A+..E` y consolida múltiples clasificadoras por `(entity_id, periodo)`.
    """
    if df_raw.empty:
        raise ValueError("El DataFrame crudo de clasificaciones SBS está vacío.")

    cols_req = {"periodo", "entidad_raw", "clasificadora", "clasificacion_raw"}
    faltantes = cols_req - set(df_raw.columns)
    if faltantes:
        raise ValueError(f"Faltan columnas obligatorias en sbs_clasificaciones_raw: {sorted(faltantes)}")

    df = df_raw.copy()
    df["rating_std"] = df["clasificacion_raw"].apply(estandarizar_calificacion_sbs)
    df = df[df["rating_std"].notna()].copy()
    if df.empty:
        raise ValueError("No quedaron calificaciones válidas en escala A+..E tras estandarizar.")

    # Resolver entidades mediante catálogo maestro
    pares = df[["entidad_raw", "tipo_entidad_raw"]].drop_duplicates() if "tipo_entidad_raw" in df.columns else df[["entidad_raw"]].drop_duplicates().assign(tipo_entidad_raw=None)
    mapeo = pd.DataFrame([
        resolver_entidad(row.entidad_raw, row.tipo_entidad_raw)
        for row in pares.itertuples(index=False)
    ])
    if "tipo_entidad_raw" in df.columns:
        df = df.merge(
            pares.assign(
                incluida=mapeo["incluida"].values,
                entity_id=mapeo["entity_id"].values,
                nombre_canonico=mapeo["nombre_canonico"].values,
                tipo_entidad=mapeo["tipo_entidad"].values,
                tipo_entidad_vigente=mapeo["tipo_entidad_vigente"].values,
            ),
            on=["entidad_raw", "tipo_entidad_raw"],
            how="left",
        )
    else:
        df = df.merge(
            mapeo[["entidad_raw", "incluida", "entity_id", "nombre_canonico", "tipo_entidad", "tipo_entidad_vigente"]],
            on="entidad_raw",
            how="left",
        )

    df = df[df["incluida"] & df["tipo_entidad"].isin(TIPOLOGIAS_VALIDAS)].copy()
    if df.empty:
        raise ValueError("Ninguna fila válida perteneció a las 4 tipologías objetivo.")

    df["ordinal"] = df["rating_std"].map(ESCALA_SBS_COMPLETA).astype(int)
    df["clasificadora"] = df["clasificadora"].astype(str).str.strip()
    df["periodo"] = df["periodo"].astype(str).str.strip()

    # Deduplicar clasificadora repetida en un mismo (entity_id, periodo) quedándonos con la más conservadora
    df = (
        df.sort_values(["entity_id", "periodo", "clasificadora", "ordinal"], ascending=[True, True, True, False])
        .drop_duplicates(subset=["entity_id", "periodo", "clasificadora"], keep="first")
        .reset_index(drop=True)
    )

    registros: list[dict[str, Any]] = []
    for (entity_id, periodo), grp in df.groupby(["entity_id", "periodo"], sort=True):
        ord_max = int(grp["ordinal"].max())
        ord_min = int(grp["ordinal"].min())
        ord_mediana = int(np.ceil(float(grp["ordinal"].median())))
        detalle = "|".join(
            f"{c}:{r}" for c, r in sorted(zip(grp["clasificadora"], grp["rating_std"]))
        )
        fila_meta = grp.iloc[0]
        registros.append({
            "entity_id": str(entity_id),
            "nombre_canonico": str(fila_meta["nombre_canonico"]),
            "tipo_entidad": str(fila_meta["tipo_entidad"]),
            "tipo_entidad_vigente": str(fila_meta["tipo_entidad_vigente"]),
            "periodo": str(periodo),
            "rating_conservador": ORDINAL_A_RATING[ord_max],
            "rating_conservador_ord": ord_max,
            "rating_mediana": ORDINAL_A_RATING[ord_mediana],
            "rating_mediana_ord": ord_mediana,
            "n_clasificadoras": int(grp["clasificadora"].nunique()),
            "dispersion_clasificadoras": int(ord_max - ord_min),
            "clasificadoras_detalle": detalle,
        })

    return pd.DataFrame(registros).sort_values(["entity_id", "periodo"]).reset_index(drop=True)


def generar_reporte_target_y_match(
    df_target: pd.DataFrame,
    df_fin: pd.DataFrame,
) -> dict[str, Any]:
    """Calcula distribución real de clases A+..E (global y por tipología) y tasa de match con ESF/ER."""
    clases_presentes = [c for c in ESCALA_SBS_COMPLETA if c in set(df_target["rating_conservador"])]
    dist_global = (
        df_target["rating_conservador"]
        .value_counts()
        .reindex(clases_presentes, fill_value=0)
        .to_dict()
    )
    dist_por_tipo = pd.crosstab(df_target["tipo_entidad"], df_target["rating_conservador"]).reindex(
        columns=clases_presentes, fill_value=0
    )

    pares_fin = set(zip(df_fin["entity_id"], df_fin["periodo"]))
    en_fin = [
        (eid, per) in pares_fin
        for eid, per in zip(df_target["entity_id"], df_target["periodo"])
    ]
    tasa_match_pct = round(float(np.mean(en_fin)) * 100.0, 2) if len(en_fin) else 0.0

    ents_target = set(df_target["entity_id"])
    ents_fin = set(df_fin["entity_id"])
    no_matcheadas = sorted(ents_target - ents_fin)

    clases_minoritarias = {k: int(v) for k, v in dist_global.items() if int(v) < 30}
    return {
        "total_observaciones": int(len(df_target)),
        "entidades_unicas": int(df_target["entity_id"].nunique()),
        "periodos_unicos": int(df_target["periodo"].nunique()),
        "periodo_min": str(df_target["periodo"].min()),
        "periodo_max": str(df_target["periodo"].max()),
        "distribucion_global": dist_global,
        "distribucion_por_tipo": dist_por_tipo.to_dict(orient="index"),
        "tasa_match_pct": tasa_match_pct,
        "entidades_no_matcheadas": no_matcheadas,
        "clases_bajo_soporte_lt30": clases_minoritarias,
    }


def ejecutar_consolidacion_target(
    clasif_raw_path: Path = CLASIF_RAW_PATH,
    raw_clasif_dir: Path = RAW_CLASIF_DIR,
    financials_path: Path = FINANCIALS_CLEAN_PATH,
    output_path: Path = TARGET_CLEAN_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Orquesta la consolidación del target oficial SBS desde `sbs_clasificaciones_raw.parquet`
    (o archivos locales en `data/raw/sbs_clasificaciones/`), guardando `sbs_target_clean.parquet`.
    """
    if not clasif_raw_path.exists():
        locales = (
            [p for p in sorted(raw_clasif_dir.iterdir()) if p.is_file() and p.suffix.lower() in {".xls", ".xlsx", ".html", ".htm", ".csv"}]
            if raw_clasif_dir.exists()
            else []
        )
        if locales:
            from src.extract.sbs_clasificaciones import consolidar_clasificaciones_sbs

            logger.info("Consolidando %d archivos locales de %s...", len(locales), raw_clasif_dir)
            df_raw = consolidar_clasificaciones_sbs(
                raw_dir=raw_clasif_dir,
                output_path=clasif_raw_path,
                solo_locales=True,
            )
        else:
            raise FileNotFoundError(
                f"No existe {clasif_raw_path} ni archivos descargados en {raw_clasif_dir}. "
                "El portal SBS presenta bloqueo WAF Imperva Incapsula (ver diagnóstico Fase 1); "
                "no se generará target sintético. Descargue los cortes semestrales en "
                f"{raw_clasif_dir} y vuelva a ejecutar `python -m src.clean.target_consolidation`."
            )
    else:
        df_raw = pd.read_parquet(clasif_raw_path)

    df_target = consolidar_target_desde_df(df_raw)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_target.to_parquet(output_path, index=False)

    if not financials_path.exists():
        raise FileNotFoundError(
            f"Falta {financials_path}. Ejecute primero `python -m src.clean.sbs_financials`."
        )
    df_fin = pd.read_parquet(financials_path, columns=["entity_id", "periodo"])
    reporte = generar_reporte_target_y_match(df_target, df_fin)

    # Actualizar auditoría maestra con el % de match real
    generar_auditoria_homologacion(clasif_raw_path=clasif_raw_path, output_path=REPORTS_DIR / "auditoria_homologacion.csv")
    return df_target, reporte


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    try:
        df_target, reporte = ejecutar_consolidacion_target()
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    print(
        f"OK | Filas={reporte['total_observaciones']} | Entidades={reporte['entidades_unicas']} | "
        f"Periodos={reporte['periodos_unicos']} [{reporte['periodo_min']} -> {reporte['periodo_max']}] | "
        f"Match con sbs_financials_clean={reporte['tasa_match_pct']:.2f}%"
    )
    print("Entidades no matcheadas:", reporte["entidades_no_matcheadas"])
    print("Distribución global:", reporte["distribucion_global"])
    print("Distribución por tipología:")
    print(pd.DataFrame.from_dict(reporte["distribucion_por_tipo"], orient="index"))
    if reporte["clases_bajo_soporte_lt30"]:
        print("Clases con < 30 observaciones (evaluar agrupación en Fase 3):", reporte["clases_bajo_soporte_lt30"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
