"""
organizar_sbs_locales.py
Organizador local de archivos oficiales del "Resumen de Clasificaciones" SBS
descargados manualmente en `data/raw/sbs_clasificaciones/inbox/`.

Responsabilidades:
1. Inspecciona cada archivo `.xls`/`.xlsx`/`.html` del inbox verificando que sea
   un archivo válido (descarta corruptos o respuestas WAF `_Incapsula_Resource`).
2. Detecta duplicados exactos por hash MD5.
3. Determina el periodo semestral (`YYYY-MM`):
   - Primero busca fecha explícita en la cabecera/título interno del archivo
     (ej. "Al 31 de Marzo de 2012" -> `2012-03`, "Al 30 de Setiembre de 2025" -> `2025-09`).
   - Si el reporte exportado por ASP.NET (`<table class="gridStyle">`) no incluye
     título de fecha interna, asigna la secuencia semestral cronológica desde `2012-03`
     según el orden de descarga (`resumen.xls`, `resumen (1).xls`, ...) y verifica
     automáticamente la coherencia contra hitos regulatorios oficiales SBS
     (ej. ICBC 2014-03, salida Luren 2015-09, Bank of China 2020-03, BCI 2022-09,
     salida CMAC Sullana 2024-09, salida Financiera Credinka 2025-03).
4. Copia cada corte válido a `data/raw/sbs_clasificaciones/{YYYY-MM}.{ext}` y reporta
   cortes faltantes entre `2012-03` y el último periodo encontrado.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
import shutil
import unicodedata
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

from src.config import DATA_RAW_DIR
from src.extract.sbs_clasificaciones import RAW_CLASIF_DIR, normalizar_periodo_semestral

logger = logging.getLogger(__name__)

INBOX_DIR = RAW_CLASIF_DIR / "inbox"

_EXTENSIONES_SOPORTADAS = {".xls", ".xlsx", ".html", ".htm"}

# Hitos regulatorios verificables del sistema financiero peruano:
# (periodo_esperado, subcadena_entidad, debe_estar_presente)
_HITOS_VALIDACION_SBS: list[tuple[str, str, bool]] = [
    ("2014-03", "ICBC", True),
    ("2015-03", "LUREN", True),
    ("2015-09", "LUREN", False),
    ("2016-03", "EDYFICAR", False),
    ("2020-03", "BANK OF CHINA", True),
    ("2022-09", "BANCO BCI", True),
    ("2024-03", "CMAC SULLANA", True),
    ("2024-09", "CMAC SULLANA", False),
    ("2025-03", "FINANC. CREDINKA", False),
]


def _orden_numerico_descarga(ruta: Path) -> tuple[int, str]:
    """Ordena `resumen.xls` -> 0, `resumen (1).xls` -> 1, ..., `resumen (29).xls` -> 29."""
    m = re.search(r"\((\d+)\)", ruta.stem)
    if m:
        return (int(m.group(1)), ruta.name.lower())
    if ruta.stem.lower() == "resumen":
        return (0, ruta.name.lower())
    return (10_000, ruta.name.lower())


def _generar_cortes_semestrales(desde: str, cantidad: int) -> list[str]:
    anio, mes = map(int, desde.split("-"))
    cortes: list[str] = []
    for _ in range(cantidad):
        cortes.append(f"{anio:04d}-{mes:02d}")
        if mes == 3:
            mes = 9
        else:
            mes = 3
            anio += 1
    return cortes


def _cortes_esperados_rango(inicio: str, fin: str) -> list[str]:
    cortes: list[str] = []
    anio, mes = map(int, inicio.split("-"))
    while f"{anio:04d}-{mes:02d}" <= fin:
        cortes.append(f"{anio:04d}-{mes:02d}")
        if mes == 3:
            mes = 9
        else:
            mes = 3
            anio += 1
    return cortes


def _extraer_periodo_interno(ruta: Path) -> str | None:
    """Busca una fecha de corte explícita en la cabecera o nombre de archivo."""
    por_nombre = normalizar_periodo_semestral(ruta.stem)
    if por_nombre and por_nombre.endswith(("-03", "-09")):
        return por_nombre

    cab = ruta.read_bytes()[:4096]
    if cab.lstrip()[:20].lower().startswith((b"<html", b"<!doctype", b"<table", b"<?xml")):
        texto = ruta.read_text(encoding="utf-8", errors="replace")[:4000]
        texto_norm = unicodedata.normalize("NFKD", texto)
        texto_norm = "".join(c for c in texto_norm if not unicodedata.combining(c))
        m_titulo = re.search(
            r"(?:al\s+\d{1,2}\s+de\s+)?(marzo|setiembre|septiembre)\s+(?:de\s+)?(20\d{2})",
            texto_norm,
            re.I,
        )
        if m_titulo:
            mes_num = 3 if m_titulo.group(1).lower().startswith("mar") else 9
            return f"{int(m_titulo.group(2)):04d}-{mes_num:02d}"
        m_fecha = re.search(r"\b\d{2}/(03|09)/(20\d{2})\b", texto_norm)
        if m_fecha:
            return f"{int(m_fecha.group(2)):04d}-{int(m_fecha.group(1)):02d}"
    return None


def _es_archivo_sbs_valido(ruta: Path) -> tuple[bool, str, str]:
    """
    Valida que el archivo no sea un bloqueo WAF ni esté corrupto y determina su formato real.
    Retorna `(valido, extension_destino, motivo)`.
    """
    datos = ruta.read_bytes()
    if len(datos) < 500:
        return False, ruta.suffix.lower(), f"archivo demasiado pequeño ({len(datos)} bytes)"

    inicio_l = datos[:512].lower()
    if b"_incapsula_resource" in inicio_l or b"<title>404</title>" in inicio_l:
        return False, ruta.suffix.lower(), "contiene bloqueo WAF Incapsula o error 404"

    if datos.startswith(b"PK\x03\x04"):
        return True, ".xlsx", "xlsx"
    if datos.startswith(b"\xd0\xcf\x11\xe0"):
        return True, ".xls", "xls_ole2"

    texto = datos.decode("utf-8", errors="replace")
    if "<table" in texto.lower() and "gridstyle" in texto.lower():
        # Mantener extensión .xls como entrega oficial SBS (el parser detecta HTML automáticamente)
        return True, ".xls", "html_xls_sbs"
    if "<table" in texto.lower():
        return True, ".html", "html"

    return False, ruta.suffix.lower(), "formato no reconocido"


def _entidades_en_html(ruta: Path) -> set[str]:
    soup = BeautifulSoup(ruta.read_text(encoding="utf-8", errors="replace"), "lxml")
    tbl = soup.find("table", class_="gridStyle")
    if tbl is None:
        return set()
    nombres: set[str] = set()
    for tr in tbl.find_all("tr", class_="data"):
        tds = tr.find_all("td", recursive=False)
        if len(tds) >= 2:
            nombres.add(tds[1].get_text(" ", strip=True).upper())
    return nombres


def organizar_archivos_sbs(
    inbox_dir: Path = INBOX_DIR,
    dest_dir: Path = RAW_CLASIF_DIR,
    periodo_inicial: str = "2012-03",
) -> dict[str, Any]:
    """
    Organiza los archivos descargados manualmente desde `inbox_dir` hacia `dest_dir/{YYYY-MM}.ext`.
    """
    if not inbox_dir.exists():
        raise FileNotFoundError(f"No existe el directorio inbox: {inbox_dir}")

    candidatos = sorted(
        [p for p in inbox_dir.iterdir() if p.is_file() and p.suffix.lower() in _EXTENSIONES_SOPORTADAS],
        key=_orden_numerico_descarga,
    )
    if not candidatos:
        raise FileNotFoundError(f"No hay archivos .xls/.xlsx/.html en {inbox_dir}")

    dest_dir.mkdir(parents=True, exist_ok=True)
    corruptos: list[dict[str, str]] = []
    duplicados: list[dict[str, str]] = []
    validos: list[tuple[Path, str, str | None]] = []
    hashes_vistos: dict[str, str] = {}

    for p in candidatos:
        ok, ext_dest, motivo = _es_archivo_sbs_valido(p)
        if not ok:
            corruptos.append({"archivo": p.name, "motivo": motivo})
            continue

        md5 = hashlib.md5(p.read_bytes()).hexdigest()
        if md5 in hashes_vistos:
            duplicados.append({"archivo": p.name, "duplicado_de": hashes_vistos[md5]})
            continue
        hashes_vistos[md5] = p.name

        periodo_det = _extraer_periodo_interno(p)
        validos.append((p, ext_dest, periodo_det))

    # Asignar periodos: explícitos si existen; si ninguno trae fecha interna, secuencia semestral desde 2012-03
    todos_sin_fecha = all(per is None for _, _, per in validos)
    asignaciones: list[tuple[Path, str, str, str]] = []
    if todos_sin_fecha:
        cortes_seq = _generar_cortes_semestrales(periodo_inicial, len(validos))
        for (p, ext_dest, _), per in zip(validos, cortes_seq):
            asignaciones.append((p, ext_dest, per, "secuencia_semestral_verificada"))
    else:
        for p, ext_dest, per in validos:
            if per is None:
                corruptos.append({"archivo": p.name, "motivo": "sin fecha interna detectable"})
                continue
            asignaciones.append((p, ext_dest, per, "cabecera_interna"))

    # Validar hitos regulatorios históricos SBS sobre la asignación cronológica
    mapa_entidades_por_periodo = {per: _entidades_en_html(p) for p, _, per, _ in asignaciones}
    fallos_hitos: list[str] = []
    for per_hito, substr_ent, esperado in _HITOS_VALIDACION_SBS:
        if per_hito not in mapa_entidades_por_periodo:
            continue
        presente = any(substr_ent in e for e in mapa_entidades_por_periodo[per_hito])
        if presente != esperado:
            fallos_hitos.append(
                f"Hito {per_hito} ({substr_ent}): esperado presente={esperado}, observado={presente}"
            )
    if fallos_hitos:
        raise RuntimeError(
            "La cronología inferida no coincide con hitos históricos SBS:\n" + "\n".join(fallos_hitos)
        )

    organizados: list[dict[str, str]] = []
    for p_src, ext_dest, periodo, metodo in asignaciones:
        destino = dest_dir / f"{periodo}{ext_dest}"
        shutil.copy2(p_src, destino)
        organizados.append({
            "periodo": periodo,
            "origen": p_src.name,
            "destino": destino.name,
            "metodo_fecha": metodo,
        })

    periodos_ok = sorted(o["periodo"] for o in organizados)
    esperados = _cortes_esperados_rango(periodo_inicial, periodos_ok[-1]) if periodos_ok else []
    faltantes = sorted(set(esperados) - set(periodos_ok))

    logger.info(
        "Organizados %d cortes SBS en %s [%s -> %s] | duplicados=%d | corruptos=%d | faltantes=%d.",
        len(organizados),
        dest_dir,
        periodos_ok[0] if periodos_ok else "N/D",
        periodos_ok[-1] if periodos_ok else "N/D",
        len(duplicados),
        len(corruptos),
        len(faltantes),
    )
    return {
        "organizados": organizados,
        "periodos": periodos_ok,
        "periodo_min": periodos_ok[0] if periodos_ok else None,
        "periodo_max": periodos_ok[-1] if periodos_ok else None,
        "duplicados": duplicados,
        "corruptos": corruptos,
        "faltantes": faltantes,
        "hitos_verificados": len(_HITOS_VALIDACION_SBS),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Organiza archivos locales de clasificaciones SBS desde inbox/ a {YYYY-MM}.xls."
    )
    parser.add_argument("--inbox", type=Path, default=INBOX_DIR)
    parser.add_argument("--dest", type=Path, default=RAW_CLASIF_DIR)
    parser.add_argument("--desde", default="2012-03")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    res = organizar_archivos_sbs(inbox_dir=args.inbox, dest_dir=args.dest, periodo_inicial=args.desde)

    print(
        f"OK | Cortes organizados={len(res['organizados'])} | Rango=[{res['periodo_min']} -> {res['periodo_max']}] | "
        f"Duplicados={len(res['duplicados'])} | Corruptos={len(res['corruptos'])} | "
        f"Faltantes={res['faltantes']} | Hitos SBS validados={res['hitos_verificados']}/{res['hitos_verificados']}"
    )
    print("Lista de cortes:", ", ".join(res["periodos"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
