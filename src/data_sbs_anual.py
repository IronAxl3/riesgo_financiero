"""
data_sbs_anual.py
Descarga los reportes anuales de indicadores financieros que publica la SBS
al cierre de diciembre para bancos, financieras, cajas municipales y cajas
rurales.

Este módulo es OPCIONAL y no forma parte del pipeline de entrenamiento:
sirve para conservar y verificar los indicadores oficiales de cierre de año
(morosidad, solvencia, ROE, ROA, liquidez, etc.) frente a los ratios
calculados por `src.data_sbs_ratios`.

Los archivos se guardan por defecto en `data/raw/sbs_anual/` con el nombre
`{Tipo}_{Codigo}_di{Anio}.xls`, replicando la nomenclatura oficial de la SBS.

Adaptado del script original de descarga anual de la SBS del equipo, con
validación de archivos, reintentos y caché para evitar descargas repetidas.

Nota: la SBS publica algunos años como XLSX aunque la URL y la extensión sean
`.xls`; la validación acepta tanto la firma XLSX (ZIP) como la XLS antigua (OLE2).

Uso:
    python -m src.data_sbs_anual
    python -m src.data_sbs_anual --desde 2012 --hasta 2025
    python -m src.data_sbs_anual --tipos Banco Caja_Rural
    python -m src.data_sbs_anual --salida /ruta/alternativa --forzar
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime
from pathlib import Path

import requests

from src.config import DATA_RAW_DIR

logger = logging.getLogger(__name__)

SALIDA_POR_DEFECTO = DATA_RAW_DIR / "sbs_anual"

URL_TEMPLATE = (
    "https://intranet2.sbs.gob.pe/estadistica/financiera/"
    "{anio}/Diciembre/{codigo}-di{anio}.{ext}"
)

# Códigos oficiales de los reportes anuales de indicadores financieros SBS.
TIPOS_SBS: dict[str, str] = {
    "Banco": "B-2401",
    "Financiera": "B-3301",
    "Caja_Municipal": "C-1301",
    "Caja_Rural": "C-2301",
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/125.0 Safari/537.36"
    ),
    "Accept": "application/vnd.ms-excel,application/octet-stream,*/*",
}

# Firmas de archivos Excel válidos: XLSX (ZIP) y XLS antiguo (OLE2).
_FIRMAS_EXCEL = (b"PK\x03\x04", b"\xd0\xcf\x11\xe0")


def _firma_excel_valida(ruta: Path) -> bool:
    """Comprueba que el archivo exista y tenga una firma de Excel reconocible."""
    try:
        if ruta.stat().st_size < 1000:
            return False
        with ruta.open("rb") as fh:
            cabecera = fh.read(8)
        return any(cabecera.startswith(firma) for firma in _FIRMAS_EXCEL)
    except OSError:
        return False


def _descargar_archivo(
    session: requests.Session,
    url: str,
    destino: Path,
    reintentos: int = 2,
) -> bool:
    """Descarga un archivo de la SBS y lo guarda de forma atómica si es válido."""
    for intento in range(1, reintentos + 2):
        try:
            respuesta = session.get(url, timeout=30)
            if respuesta.status_code == 404:
                logger.debug("No publicado todavía: %s", url)
                return False
            respuesta.raise_for_status()

            contenido = respuesta.content
            if len(contenido) < 1000 or not any(
                contenido.startswith(firma) for firma in _FIRMAS_EXCEL
            ):
                logger.warning("Respuesta no válida como Excel: %s", url)
                return False

            destino.parent.mkdir(parents=True, exist_ok=True)
            temporal = destino.with_suffix(destino.suffix + ".part")
            temporal.write_bytes(contenido)
            temporal.replace(destino)
            return True
        except requests.RequestException as exc:
            if intento <= reintentos:
                logger.debug(
                    "Reintento %d/%d para %s (%s)",
                    intento,
                    reintentos,
                    url,
                    exc,
                )
                time.sleep(0.5 * intento)
            else:
                logger.warning("Fallo al descargar %s: %s", url, exc)
    return False


def descargar_indicadores_anuales(
    desde: int = 2012,
    hasta: int | None = None,
    tipos: list[str] | None = None,
    salida: Path | None = None,
    forzar: bool = False,
    pausa: float = 0.3,
) -> dict[str, int]:
    """
    Descarga los indicadores anuales SBS del rango de años solicitado.

    Parámetros
    ----------
    desde, hasta : año inicial y final (inclusive).
    tipos : subconjunto de claves de TIPOS_SBS. Por defecto, todos.
    salida : carpeta destino. Por defecto, data/raw/sbs_anual/.
    forzar : vuelve a descargar aunque el archivo ya exista.
    pausa : segundos de espera entre peticiones para no saturar la SBS.

    Retorna
    -------
    dict con los contadores: descargados, omitidos, fallos.
    """
    if hasta is None:
        hasta = datetime.now().year - 1
    if desde > hasta:
        raise ValueError(f"Rango de años inválido: {desde} > {hasta}")

    tipos_sel = list(TIPOS_SBS) if tipos is None else list(dict.fromkeys(tipos))
    desconocidos = [t for t in tipos_sel if t not in TIPOS_SBS]
    if desconocidos:
        raise ValueError(
            f"Tipos no reconocidos: {desconocidos}. Opciones: {list(TIPOS_SBS)}"
        )

    carpeta = Path(salida) if salida is not None else SALIDA_POR_DEFECTO
    carpeta.mkdir(parents=True, exist_ok=True)

    contadores = {"descargados": 0, "omitidos": 0, "fallos": 0}
    fallos: list[tuple[str, int]] = []

    with requests.Session() as session:
        session.headers.update(HEADERS)
        for tipo in tipos_sel:
            codigo = TIPOS_SBS[tipo]
            for anio in range(desde, hasta + 1):
                destino = carpeta / f"{tipo}_{codigo}_di{anio}.xls"
                if not forzar and _firma_excel_valida(destino):
                    logger.info("[%s %d] Ya existe, se omite.", tipo, anio)
                    contadores["omitidos"] += 1
                    continue

                logger.info("[%s %d] Descargando %s...", tipo, anio, destino.name)
                urls = [
                    URL_TEMPLATE.format(anio=anio, codigo=codigo, ext=ext)
                    for ext in ("XLS", "xls")
                ]
                if any(_descargar_archivo(session, url, destino) for url in urls):
                    contadores["descargados"] += 1
                else:
                    logger.warning("[%s %d] No disponible o descarga fallida.", tipo, anio)
                    contadores["fallos"] += 1
                    fallos.append((tipo, anio))

                time.sleep(pausa)

    logger.info(
        "Resumen SBS anual: %d descargados | %d omitidos | %d fallos.",
        contadores["descargados"],
        contadores["omitidos"],
        contadores["fallos"],
    )
    if fallos:
        logger.info("Años sin archivo: %s", fallos)
    return contadores


def _parsear_tipos(valor: str) -> list[str]:
    """Convierte 'Banco,Caja_Rural' en una lista de tipos válidos."""
    return [parte.strip() for parte in valor.split(",") if parte.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Descarga los indicadores financieros anuales (cierre de diciembre) "
            "publicados por la SBS."
        )
    )
    parser.add_argument(
        "--desde",
        type=int,
        default=2012,
        help="Año inicial inclusive (por defecto: 2012).",
    )
    parser.add_argument(
        "--hasta",
        type=int,
        default=None,
        help="Año final inclusive (por defecto: el año anterior al actual).",
    )
    parser.add_argument(
        "--tipos",
        type=_parsear_tipos,
        default=None,
        help=(
            "Tipos separados por coma: "
            + ", ".join(TIPOS_SBS)
            + " (por defecto: todos)."
        ),
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=None,
        help=f"Carpeta destino (por defecto: {SALIDA_POR_DEFECTO}).",
    )
    parser.add_argument(
        "--forzar",
        action="store_true",
        help="Vuelve a descargar los archivos aunque ya existan.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    try:
        contadores = descargar_indicadores_anuales(
            desde=args.desde,
            hasta=args.hasta,
            tipos=args.tipos,
            salida=args.salida,
            forzar=args.forzar,
        )
    except ValueError as exc:
        logger.error("%s", exc)
        return 2

    return 0 if contadores["fallos"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
