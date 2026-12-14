"""
sbs_clasificaciones.py
Extractor real de la serie histórica oficial del "Resumen de Clasificaciones"
publicado por la SBS (cortes semestrales de marzo y septiembre desde 2012-03).

Cumple estrictamente la prohibición de datos sintéticos: si el portal SBS bloquea
las peticiones automatizadas mediante WAF/anti-bot o devuelve error HTTP, diagnostica
el código y payload exactos sin intentar evadir el control y permite consolidar
archivos descargados legítimamente en `data/raw/sbs_clasificaciones/`.
"""

from __future__ import annotations

import argparse
import io
import logging
import re
import time
import unicodedata
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import pandas as pd
import requests
from bs4 import BeautifulSoup

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR

logger = logging.getLogger(__name__)

URL_CLASIFICACIONES_PRINCIPAL = (
    "https://www.sbs.gob.pe/app/iece/paginas/MostrarResumenClasificaciones.aspx"
)
URLS_ALTERNATIVAS_PORTAL_SBS: list[str] = [
    "https://www.sbs.gob.pe/app/pu/rgd/asp/MostrarResumenClasificaciones.aspx",
    "https://intranet2.sbs.gob.pe/app/iece/paginas/MostrarResumenClasificaciones.aspx",
    "https://www.sbs.gob.pe/app/pu/rgd/asp/resumen.xls",
]

RAW_CLASIF_DIR = DATA_RAW_DIR / "sbs_clasificaciones"
OUTPUT_CLASIF_RAW_PATH = DATA_PROCESSED_DIR / "sbs_clasificaciones_raw.parquet"

COLUMNAS_SALIDA = [
    "periodo",
    "tipo_entidad_raw",
    "entidad_raw",
    "clasificadora",
    "clasificacion_raw",
    "fecha_informacion",
]

HEADERS_NAVEGADOR = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "es-PE,es;q=0.9,en;q=0.8",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

_MESES_ES = {
    "ene": 1, "enero": 1,
    "feb": 2, "febrero": 2,
    "mar": 3, "marzo": 3,
    "abr": 4, "abril": 4,
    "may": 5, "mayo": 5,
    "jun": 6, "junio": 6,
    "jul": 7, "julio": 7,
    "ago": 8, "agosto": 8,
    "set": 9, "sep": 9, "setiembre": 9, "septiembre": 9,
    "oct": 10, "octubre": 10,
    "nov": 11, "noviembre": 11,
    "dic": 12, "diciembre": 12,
}

_CLASIFICADORAS_CONOCIDAS = (
    "APOYO",
    "CLASS",
    "EQUILIBRIUM",
    "MOODY",
    "PCR",
    "PACIFIC",
    "JCR",
    "MICRORATE",
    "FITCH",
)

_SECCIONES_TIPO = (
    "EMPRESAS BANCARIAS",
    "BANCOS",
    "EMPRESAS FINANCIERAS",
    "FINANCIERAS",
    "CAJAS MUNICIPALES",
    "CMAC",
    "CAJAS RURALES",
    "CRAC",
    "EDPYME",
    "EMPRESAS DE CREDITO",
    "EMPRESAS DE SEGUROS",
)


class SBSExtractionBlockedError(RuntimeError):
    """Error lanzado cuando el portal oficial SBS bloquea o no entrega los datos requeridos."""

    def __init__(self, mensaje: str, diagnosticos: list[dict[str, Any]] | None = None) -> None:
        super().__init__(mensaje)
        self.diagnosticos = diagnosticos or []


def _normalizar_texto(texto: object) -> str:
    s = unicodedata.normalize("NFKD", str(texto or ""))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", s).strip()


def normalizar_periodo_semestral(valor: object) -> str | None:
    """Convierte cadenas como '2012-03', '03/2012', 'Marzo 2012' o '201203' a 'YYYY-MM'."""
    if valor is None:
        return None
    s = _normalizar_texto(valor).lower()
    if not s or s in ("nan", "none"):
        return None

    m_iso = re.search(r"\b(20\d{2})[-/_](\d{1,2})\b", s)
    if m_iso:
        anio, mes = int(m_iso.group(1)), int(m_iso.group(2))
        if 1 <= mes <= 12:
            return f"{anio:04d}-{mes:02d}"

    m_dmy = re.search(r"\b(?:\d{1,2}[-/])?(\d{1,2})[-/](20\d{2})\b", s)
    if m_dmy:
        mes, anio = int(m_dmy.group(1)), int(m_dmy.group(2))
        if 1 <= mes <= 12:
            return f"{anio:04d}-{mes:02d}"

    m_compact = re.fullmatch(r"(20\d{2})(\d{2})", s)
    if m_compact:
        anio, mes = int(m_compact.group(1)), int(m_compact.group(2))
        if 1 <= mes <= 12:
            return f"{anio:04d}-{mes:02d}"

    m_anio = re.search(r"\b(20\d{2})\b", s)
    if m_anio:
        anio = int(m_anio.group(1))
        for clave, mes in _MESES_ES.items():
            if re.search(rf"\b{clave}\b", s):
                return f"{anio:04d}-{mes:02d}"
    return None


def diagnosticar_respuesta_sbs(resp: requests.Response) -> dict[str, Any]:
    """
    Inspecciona una respuesta HTTP del portal SBS e identifica bloqueos WAF/CAPTCHA
    o errores HTTP sin intentar evadir controles de seguridad.
    """
    texto = resp.text or ""
    texto_lower = texto.lower()
    headers_lower = {k.lower(): v for k, v in resp.headers.items()}
    cookies_str = "; ".join(f"{c.name}" for c in resp.cookies)

    bloqueo_waf = False
    motivo = "OK"

    if resp.status_code == 404 or "<title>404</title>" in texto_lower:
        motivo = "HTTP 404 / Recurso no encontrado en portal"
    elif "_incapsula_resource" in texto_lower or (
        len(resp.content) < 2000 and ("incap_ses" in cookies_str.lower() or "visid_incap" in cookies_str.lower())
    ):
        bloqueo_waf = True
        motivo = "WAF Imperva Incapsula (challenge /_Incapsula_Resource)"
    elif any(tok in texto_lower for tok in ("cf-turnstile", "g-recaptcha", "hcaptcha", "verify you are human")):
        bloqueo_waf = True
        motivo = "Challenge anti-bot / CAPTCHA detectado"
    elif resp.status_code == 403:
        bloqueo_waf = True
        motivo = "HTTP 403 Forbidden (acceso bloqueado)"
    elif resp.status_code >= 400:
        motivo = f"Error HTTP {resp.status_code}"

    return {
        "url_solicitada": getattr(resp.request, "url", resp.url),
        "url_final": resp.url,
        "status_code": int(resp.status_code),
        "content_type": headers_lower.get("content-type", ""),
        "bytes": len(resp.content),
        "cookies": cookies_str,
        "bloqueo_waf": bloqueo_waf,
        "motivo": motivo,
        "payload_snippet": texto[:400].strip(),
    }


def inspeccionar_formulario_aspnet(html: str) -> dict[str, Any]:
    """
    Inspecciona el HTML de un WebForm ASP.NET de la SBS para extraer campos ocultos,
    el selector de periodos semestrales (>= 2012-03) y controles de consulta/exportación.
    """
    soup = BeautifulSoup(html, "lxml")

    campos_ocultos: dict[str, str] = {}
    for inp in soup.find_all("input", attrs={"type": re.compile(r"hidden", re.I)}):
        nombre = inp.get("name") or inp.get("id")
        if nombre:
            campos_ocultos[str(nombre)] = str(inp.get("value", ""))

    # Asegurar llaves estándar WebForms en el diccionario si existen en el DOM
    for clave_std in ("__VIEWSTATE", "__VIEWSTATEGENERATOR", "__EVENTVALIDATION", "__EVENTTARGET", "__EVENTARGUMENT"):
        if clave_std not in campos_ocultos:
            tag = soup.find("input", attrs={"name": clave_std}) or soup.find("input", attrs={"id": clave_std})
            if tag is not None:
                campos_ocultos[clave_std] = str(tag.get("value", ""))

    selector_periodos: dict[str, Any] | None = None
    for sel in soup.find_all("select"):
        nombre_sel = str(sel.get("name") or sel.get("id") or "")
        opciones_validas: list[dict[str, str]] = []
        for opt in sel.find_all("option"):
            val = str(opt.get("value", "")).strip()
            txt = _normalizar_texto(opt.get_text(" ", strip=True))
            periodo_iso = normalizar_periodo_semestral(val) or normalizar_periodo_semestral(txt)
            if periodo_iso and periodo_iso >= "2012-03" and periodo_iso.endswith(("-03", "-09")):
                opciones_validas.append({
                    "value": val or txt,
                    "texto": txt,
                    "periodo": periodo_iso,
                })
        if opciones_validas or re.search(r"periodo|fecha|corte|semestre", nombre_sel, re.I):
            selector_periodos = {
                "name": nombre_sel,
                "id": str(sel.get("id") or ""),
                "opciones_semestrales": sorted(opciones_validas, key=lambda d: d["periodo"]),
            }
            if opciones_validas:
                break

    controles_accion: list[dict[str, str]] = []
    for ctrl in soup.find_all(["input", "button", "a"]):
        if ctrl.name == "input" and str(ctrl.get("type", "")).lower() not in ("submit", "button", "image"):
            continue
        texto = _normalizar_texto(ctrl.get("value") or ctrl.get_text(" ", strip=True) or ctrl.get("title") or "")
        href = str(ctrl.get("href") or "")
        ident = str(ctrl.get("name") or ctrl.get("id") or "")
        if any(k in (texto + " " + href + " " + ident).lower() for k in ("consultar", "buscar", "ver", "export", "excel", "xls", "resumen", "__dopostback")):
            controles_accion.append({
                "tag": ctrl.name,
                "name": ident,
                "texto": texto,
                "href": href,
            })

    enlaces_xls = [
        str(a.get("href"))
        for a in soup.find_all("a", href=True)
        if re.search(r"\.xlsx?\b", str(a.get("href")), re.I)
    ]

    return {
        "campos_ocultos": campos_ocultos,
        "selector_periodos": selector_periodos,
        "controles_accion": controles_accion,
        "enlaces_xls": enlaces_xls,
    }


def _archivo_cache_valido(ruta: Path) -> bool:
    if not ruta.exists() or ruta.stat().st_size < 256:
        return False
    inicio = ruta.read_bytes()[:400].lower()
    if b"_incapsula_resource" in inicio or b"<title>404</title>" in inicio:
        return False
    return True


def _buscar_archivos_locales(raw_dir: Path) -> list[Path]:
    if not raw_dir.exists():
        return []
    extensiones = {".xls", ".xlsx", ".html", ".htm", ".csv"}
    archivos = [
        p for p in sorted(raw_dir.iterdir())
        if p.is_file() and p.suffix.lower() in extensiones and _archivo_cache_valido(p)
    ]
    return archivos


def _solicitar_con_reintentos(
    session: requests.Session,
    metodo: str,
    url: str,
    reintentos: int = 2,
    **kwargs: Any,
) -> requests.Response:
    """Ejecuta peticiones HTTP con reintentos solo para fallos de red o 5xx (nunca sobre WAF)."""
    ultimo_error: Exception | None = None
    for intento in range(1, reintentos + 2):
        try:
            resp = session.request(metodo, url, timeout=20, allow_redirects=True, **kwargs)
            if resp.status_code >= 500 and intento <= reintentos:
                time.sleep(0.5 * intento)
                continue
            return resp
        except requests.RequestException as exc:
            ultimo_error = exc
            if intento <= reintentos:
                time.sleep(0.5 * intento)
            else:
                raise
    assert ultimo_error is not None
    raise ultimo_error


def _es_respuesta_descargable_valida(resp: requests.Response) -> bool:
    diag = diagnosticar_respuesta_sbs(resp)
    if diag["bloqueo_waf"] or resp.status_code >= 400 or len(resp.content) < 500:
        return False
    cab = resp.content[:8]
    if cab.startswith((b"PK\x03\x04", b"\xd0\xcf\x11\xe0")):
        return True
    texto_l = (resp.text or "").lower()
    return "<table" in texto_l and any(k in texto_l for k in ("clasific", "entidad", "empresa", "apoyo", "class", "moody", "pcr"))


def descargar_cortes_sbs(
    desde: str = "2012-03",
    hasta: str | None = None,
    raw_dir: Path = RAW_CLASIF_DIR,
    force: bool = False,
    pausa: float = 0.5,
) -> list[Path]:
    """
    Inspecciona el portal oficial de la SBS y descarga los cortes semestrales disponibles
    desde `desde` (YYYY-MM) en `raw_dir`. Si detecta bloqueo WAF/anti-bot, diagnostica
    el bloqueo exacto y lanza `SBSExtractionBlockedError` sin evadir controles ni fabricar datos.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    locales_existentes = _buscar_archivos_locales(raw_dir)
    if locales_existentes and not force:
        logger.info("Usando %d archivo(s) locales válidos en %s.", len(locales_existentes), raw_dir)
        return locales_existentes

    diagnosticos: list[dict[str, Any]] = []
    with requests.Session() as session:
        session.headers.update(HEADERS_NAVEGADOR)

        resp_inicial = _solicitar_con_reintentos(session, "GET", URL_CLASIFICACIONES_PRINCIPAL)
        diag_principal = diagnosticar_respuesta_sbs(resp_inicial)
        diagnosticos.append(diag_principal)

        if diag_principal["bloqueo_waf"] or resp_inicial.status_code >= 400:
            logger.warning(
                "Portal principal SBS bloqueado/no disponible (%s | HTTP %s | %d bytes).",
                diag_principal["motivo"],
                diag_principal["status_code"],
                diag_principal["bytes"],
            )
            # Diagnóstico único de alternativas oficiales dentro del mismo portal SBS
            for url_alt in URLS_ALTERNATIVAS_PORTAL_SBS:
                time.sleep(pausa)
                try:
                    resp_alt = _solicitar_con_reintentos(session, "GET", url_alt, reintentos=0)
                    diag_alt = diagnosticar_respuesta_sbs(resp_alt)
                    diagnosticos.append(diag_alt)
                    if _es_respuesta_descargable_valida(resp_alt):
                        destino = raw_dir / "resumen_sbs.xls"
                        destino.write_bytes(resp_alt.content)
                        logger.info("Descargado recurso alternativo oficial SBS: %s", destino)
                        return [destino]
                except requests.RequestException as exc:
                    diagnosticos.append({
                        "url_solicitada": url_alt,
                        "status_code": None,
                        "motivo": f"Error de conexión: {exc}",
                        "bloqueo_waf": False,
                        "bytes": 0,
                        "payload_snippet": "",
                    })

            if locales_existentes:
                logger.warning("Retornando %d archivos en caché local tras bloqueo de red.", len(locales_existentes))
                return locales_existentes

            resumen_diag = "\n".join(
                f"  - {d.get('url_solicitada')}: HTTP={d.get('status_code')}, "
                f"bytes={d.get('bytes')}, motivo={d.get('motivo')}, snippet={d.get('payload_snippet')!r}"
                for d in diagnosticos
            )
            raise SBSExtractionBlockedError(
                "No fue posible descargar el Resumen de Clasificaciones desde el portal SBS "
                "debido a bloqueo WAF/anti-bot o indisponibilidad del endpoint.\n"
                f"Diagnóstico exacto:\n{resumen_diag}\n"
                f"Acción recomendada: descargue los cortes semestrales desde un navegador oficial en "
                f"{raw_dir} y ejecute con `--solo-locales`.",
                diagnosticos=diagnosticos,
            )

        # Si el GET devolvió el WebForm ASP.NET real, inspeccionar campos e iterar periodos
        info_form = inspeccionar_formulario_aspnet(resp_inicial.text)
        selector = info_form.get("selector_periodos")
        if not selector or not selector.get("opciones_semestrales"):
            # Verificar si la propia página inicial ya contiene la tabla o enlace directo XLS
            for enlace in info_form.get("enlaces_xls", []):
                time.sleep(pausa)
                url_xls = urljoin(resp_inicial.url, enlace)
                r_xls = _solicitar_con_reintentos(session, "GET", url_xls)
                if _es_respuesta_descargable_valida(r_xls):
                    destino = raw_dir / "resumen_actual.xls"
                    destino.write_bytes(r_xls.content)
                    return [destino]
            raise SBSExtractionBlockedError(
                "El HTML de SBS respondió HTTP 200 pero no expuso selector de periodos ni tabla descargable.",
                diagnosticos=diagnosticos,
            )

        opciones = [
            op for op in selector["opciones_semestrales"]
            if op["periodo"] >= desde and (hasta is None or op["periodo"] <= hasta)
        ]
        if not opciones:
            raise SBSExtractionBlockedError(
                f"No se encontraron cortes semestrales en el rango [{desde}, {hasta or 'actual'}].",
                diagnosticos=diagnosticos,
            )

        btn_export = next(
            (c for c in info_form["controles_accion"] if any(k in (c["texto"] + c["name"]).lower() for k in ("excel", "xls", "export"))),
            None,
        )
        btn_consulta = next(
            (c for c in info_form["controles_accion"] if any(k in (c["texto"] + c["name"]).lower() for k in ("consultar", "buscar", "ver"))),
            None,
        )

        archivos_descargados: list[Path] = []
        campos_base = dict(info_form["campos_ocultos"])
        for op in opciones:
            periodo = op["periodo"]
            existentes = [p for p in raw_dir.glob(f"{periodo}.*") if _archivo_cache_valido(p)]
            if existentes and not force:
                archivos_descargados.append(existentes[0])
                continue

            time.sleep(pausa)
            payload = dict(campos_base)
            payload[selector["name"]] = op["value"]
            ctrl = btn_export or btn_consulta
            if ctrl and ctrl["name"]:
                if ctrl["tag"] == "a" and "__doPostBack" in ctrl["href"]:
                    m_pb = re.search(r"__doPostBack\('([^']*)','([^']*)'\)", ctrl["href"])
                    if m_pb:
                        payload["__EVENTTARGET"] = m_pb.group(1)
                        payload["__EVENTARGUMENT"] = m_pb.group(2)
                else:
                    payload[ctrl["name"]] = ctrl["texto"] or "Consultar"

            resp_post = _solicitar_con_reintentos(session, "POST", resp_inicial.url, data=payload)
            diag_post = diagnosticar_respuesta_sbs(resp_post)
            if diag_post["bloqueo_waf"]:
                diagnosticos.append(diag_post)
                raise SBSExtractionBlockedError(
                    f"Bloqueo WAF durante consulta POST del periodo {periodo}: {diag_post['motivo']}",
                    diagnosticos=diagnosticos,
                )

            if _es_respuesta_descargable_valida(resp_post):
                cab = resp_post.content[:8]
                ext = ".xlsx" if cab.startswith(b"PK\x03\x04") else (".xls" if cab.startswith(b"\xd0\xcf\x11\xe0") else ".html")
                destino = raw_dir / f"{periodo}{ext}"
                destino.write_bytes(resp_post.content)
                archivos_descargados.append(destino)
                if ext == ".html":
                    # Actualizar ViewState para el siguiente postback
                    nuevo_form = inspeccionar_formulario_aspnet(resp_post.text)
                    if nuevo_form["campos_ocultos"]:
                        campos_base.update(nuevo_form["campos_ocultos"])

        return archivos_descargados


def _leer_tablas_desde_archivo(ruta: Path) -> tuple[list[pd.DataFrame], str | None]:
    """Lee tablas crudas desde .xls, .xlsx, .html o .csv usando calamine cuando aplica."""
    ext = ruta.suffix.lower()
    cab = ruta.read_bytes()[:128].lstrip()

    # Algunos portales ASP.NET guardan HTML con extensión .xls
    if ext in (".html", ".htm") or cab[:15].lower().startswith((b"<html", b"<!doctype", b"<table")):
        html = ruta.read_text(encoding="utf-8", errors="replace")
        m_fecha = re.search(r"(\d{2}/\d{2}/20\d{2}|20\d{2}-\d{2}-\d{2})", html)
        fecha_doc = m_fecha.group(1) if m_fecha else None
        tablas_html = pd.read_html(io.StringIO(html), header=None)
        tablas_norm: list[pd.DataFrame] = []
        for df_t in tablas_html:
            # pd.read_html promueve filas <th> a df.columns aunque header=None
            if not isinstance(df_t.columns, pd.RangeIndex):
                cab_df = pd.DataFrame([list(df_t.columns)], columns=range(df_t.shape[1]))
                cuerpo = df_t.copy()
                cuerpo.columns = range(df_t.shape[1])
                df_t = pd.concat([cab_df, cuerpo], ignore_index=True)
            tablas_norm.append(df_t)
        return tablas_norm, fecha_doc

    if ext == ".csv":
        return [pd.read_csv(ruta, header=None, encoding="utf-8-sig")], None

    tablas: list[pd.DataFrame] = []
    motores = ["calamine", "openpyxl" if cab.startswith(b"PK\x03\x04") else "xlrd"]
    ultimo_err: Exception | None = None
    for motor in motores:
        try:
            xls = pd.ExcelFile(ruta, engine=motor)
            for hoja in xls.sheet_names:
                df_h = pd.read_excel(ruta, sheet_name=hoja, engine=motor, header=None)
                if not df_h.empty:
                    tablas.append(df_h)
            return tablas, None
        except Exception as exc:
            ultimo_err = exc
    raise RuntimeError(f"No se pudo leer {ruta} con motores {motores}: {ultimo_err}")


def _parsear_gridstyle_sbs(html: str, periodo_default: str) -> pd.DataFrame | None:
    """
    Parser específico para la tabla HTML oficial exportada por `MostrarResumenClasificaciones.aspx`
    (`<table class="gridStyle">` con `<tr class="gridHeader">`, `<tr class="data">` y
    celdas anidadas `<table class="tblInnerResumen"><td class="categoria">`).
    """
    soup = BeautifulSoup(html, "lxml")
    tabla = soup.find("table", class_="gridStyle")
    if tabla is None:
        return None

    tr_hdr = tabla.find("tr", class_="gridHeader")
    if tr_hdr is None:
        return None
    headers = [_normalizar_texto(th.get_text(" ", strip=True)) for th in tr_hdr.find_all(["th", "td"], recursive=False)]
    if len(headers) < 3:
        return None

    agencias = headers[2:]
    registros: list[dict[str, Any]] = []
    for tr in tabla.find_all("tr", class_="data"):
        tds = tr.find_all("td", recursive=False)
        if len(tds) < 3:
            continue
        tipo_raw = _normalizar_texto(tds[0].get_text(" ", strip=True))
        ent_raw = _normalizar_texto(tds[1].get_text(" ", strip=True))
        if not ent_raw:
            continue

        for idx_ag, nombre_ag in enumerate(agencias):
            col_pos = 2 + idx_ag
            if col_pos >= len(tds):
                break
            td = tds[col_pos]
            td_cat = td.find("td", class_="categoria")
            calif_txt = td_cat.get_text(" ", strip=True) if td_cat is not None else td.get_text(" ", strip=True)
            calif = _normalizar_texto(calif_txt).upper().replace(" ", "")
            if calif and calif not in ("NAN", "NONE", "-", "N.D.", "S.I."):
                registros.append({
                    "periodo": periodo_default,
                    "tipo_entidad_raw": tipo_raw or "NO_ESPECIFICADO",
                    "entidad_raw": ent_raw,
                    "clasificadora": nombre_ag,
                    "clasificacion_raw": calif,
                    "fecha_informacion": None,
                })

    return pd.DataFrame(registros, columns=COLUMNAS_SALIDA)


def parsear_corte_clasificaciones(
    ruta: Path,
    periodo_hint: str | None = None,
) -> pd.DataFrame:
    """
    Parsea un archivo crudo de clasificaciones SBS al esquema estándar largo:
    periodo | tipo_entidad_raw | entidad_raw | clasificadora | clasificacion_raw | fecha_informacion
    """
    periodo_archivo = periodo_hint or normalizar_periodo_semestral(ruta.stem)

    # Detección directa del formato HTML oficial `gridStyle` de MostrarResumenClasificaciones.aspx
    cab = ruta.read_bytes()[:256].lstrip().lower()
    if cab.startswith((b"<table", b"<html", b"<!doctype")) and b"gridstyle" in cab:
        html_txt = ruta.read_text(encoding="utf-8", errors="replace")
        df_grid = _parsear_gridstyle_sbs(html_txt, periodo_default=periodo_archivo or "DESCONOCIDO")
        if df_grid is not None:
            return df_grid

    tablas, fecha_doc = _leer_tablas_desde_archivo(ruta)
    registros: list[dict[str, Any]] = []

    for df_raw in tablas:
        df_raw = df_raw.dropna(how="all").reset_index(drop=True)
        if len(df_raw) < 2:
            continue

        # Buscar periodo y fecha de información en las primeras líneas del reporte
        fecha_info: str | None = fecha_doc
        periodo_doc = periodo_archivo
        for r_idx in range(min(8, len(df_raw))):
            texto_fila = " ".join(_normalizar_texto(v) for v in df_raw.iloc[r_idx].dropna().tolist())
            if not periodo_doc:
                periodo_doc = normalizar_periodo_semestral(texto_fila)
            m_fecha = re.search(r"(\d{2}/\d{2}/20\d{2}|20\d{2}-\d{2}-\d{2})", texto_fila)
            if m_fecha and fecha_info is None:
                fecha_info = m_fecha.group(1)

        # Ubicar fila de cabecera
        hdr_idx: int | None = None
        for r_idx in range(min(15, len(df_raw))):
            celdas = [_normalizar_texto(v).upper() for v in df_raw.iloc[r_idx].tolist()]
            if any(any(k in c for k in ("EMPRESA", "ENTIDAD", "INSTITUCION")) for c in celdas):
                hdr_idx = r_idx
                break
        if hdr_idx is None:
            continue

        cols = [_normalizar_texto(v) for v in df_raw.iloc[hdr_idx].tolist()]
        cols_up = [c.upper() for c in cols]

        idx_ent = next(i for i, c in enumerate(cols_up) if any(k in c for k in ("EMPRESA", "ENTIDAD", "INSTITUCION")))
        idx_tipo = next((i for i, c in enumerate(cols_up) if any(k in c for k in ("TIPO", "SUBSISTEMA", "SEGMENTO"))), None)
        idx_fecha = next((i for i, c in enumerate(cols_up) if "FECHA" in c), None)
        idx_periodo = next((i for i, c in enumerate(cols_up) if "PERIODO" in c), None)

        # Caso A: Formato largo nativo (columna CLASIFICADORA + columna CLASIFICACION)
        idx_clasificadora = next((i for i, c in enumerate(cols_up) if "CLASIFICADORA" in c), None)
        idx_clasificacion = next((i for i, c in enumerate(cols_up) if "CLASIFICACION" in c or "CALIFICACION" in c or "CATEGORIA" in c), None)

        # Caso B: Formato ancho SBS (1 columna por cada empresa clasificadora)
        cols_agencias: list[tuple[int, str]] = []
        if idx_clasificadora is None:
            for i, col_name in enumerate(cols):
                if i in (idx_ent, idx_tipo, idx_fecha, idx_periodo) or not col_name or col_name.lower() == "nan":
                    continue
                if any(ag in col_name.upper() for ag in _CLASIFICADORAS_CONOCIDAS) or (
                    idx_clasificacion is not None and i == idx_clasificacion
                ):
                    cols_agencias.append((i, col_name))
            # Si ninguna coincide por nombre pero hay columnas restantes de rating
            if not cols_agencias and idx_clasificacion is not None:
                cols_agencias.append((idx_clasificacion, cols[idx_clasificacion]))

        tipo_actual = "NO_ESPECIFICADO"
        for r_idx in range(hdr_idx + 1, len(df_raw)):
            fila = df_raw.iloc[r_idx]
            ent_raw = _normalizar_texto(fila.iloc[idx_ent])
            if not ent_raw or ent_raw.lower() in ("nan", "none"):
                continue
            ent_up = ent_raw.upper()

            # Detectar filas separadoras de sección (sin valores en columnas de rating)
            if any(sec in ent_up for sec in _SECCIONES_TIPO) and len(ent_up) < 45:
                otros = [_normalizar_texto(fila.iloc[i]) for i, _ in cols_agencias]
                if all(o in ("", "nan", "None", "-") for o in otros):
                    tipo_actual = ent_raw
                    continue

            tipo_val = _normalizar_texto(fila.iloc[idx_tipo]) if idx_tipo is not None else tipo_actual
            if not tipo_val or tipo_val.lower() == "nan":
                tipo_val = tipo_actual

            p_fila = normalizar_periodo_semestral(fila.iloc[idx_periodo]) if idx_periodo is not None else periodo_doc
            f_fila = _normalizar_texto(fila.iloc[idx_fecha]) if idx_fecha is not None else (fecha_info or "")
            if f_fila.lower() == "nan":
                f_fila = ""

            if idx_clasificadora is not None and idx_clasificacion is not None:
                ag = _normalizar_texto(fila.iloc[idx_clasificadora])
                calif = _normalizar_texto(fila.iloc[idx_clasificacion]).upper().replace(" ", "")
                if calif and calif not in ("NAN", "NONE", "-", "N.D.", "S.I."):
                    registros.append({
                        "periodo": p_fila or "DESCONOCIDO",
                        "tipo_entidad_raw": tipo_val,
                        "entidad_raw": ent_raw,
                        "clasificadora": ag or "NO_ESPECIFICADA",
                        "clasificacion_raw": calif,
                        "fecha_informacion": f_fila or None,
                    })
            else:
                for i_col, nombre_ag in cols_agencias:
                    calif = _normalizar_texto(fila.iloc[i_col]).upper().replace(" ", "")
                    if calif and calif not in ("NAN", "NONE", "-", "N.D.", "S.I."):
                        registros.append({
                            "periodo": p_fila or "DESCONOCIDO",
                            "tipo_entidad_raw": tipo_val,
                            "entidad_raw": ent_raw,
                            "clasificadora": nombre_ag,
                            "clasificacion_raw": calif,
                            "fecha_informacion": f_fila or None,
                        })

    if not registros:
        return pd.DataFrame(columns=COLUMNAS_SALIDA)
    return pd.DataFrame(registros, columns=COLUMNAS_SALIDA)


def consolidar_clasificaciones_sbs(
    desde: str = "2012-03",
    hasta: str | None = None,
    raw_dir: Path = RAW_CLASIF_DIR,
    output_path: Path = OUTPUT_CLASIF_RAW_PATH,
    force: bool = False,
    solo_locales: bool = False,
) -> pd.DataFrame:
    """
    Orquesta la descarga (si no es `solo_locales`), parseo y consolidación en parquet
    de la serie histórica oficial del Resumen de Clasificaciones SBS.
    """
    if solo_locales:
        archivos = _buscar_archivos_locales(raw_dir)
        if not archivos:
            raise FileNotFoundError(
                f"No hay archivos válidos en {raw_dir}. Descárguelos o ejecute sin `--solo-locales`."
            )
    else:
        archivos = descargar_cortes_sbs(
            desde=desde,
            hasta=hasta,
            raw_dir=raw_dir,
            force=force,
        )

    partes: list[pd.DataFrame] = []
    for ruta in archivos:
        df_corte = parsear_corte_clasificaciones(ruta)
        if not df_corte.empty:
            partes.append(df_corte)

    if not partes:
        raise RuntimeError(
            f"Se inspeccionaron {len(archivos)} archivo(s) en {raw_dir}, pero ninguno contenía registros válidos."
        )

    df_total = (
        pd.concat(partes, ignore_index=True)
        .drop_duplicates(subset=["periodo", "entidad_raw", "clasificadora", "clasificacion_raw"])
        .sort_values(["periodo", "tipo_entidad_raw", "entidad_raw", "clasificadora"])
        .reset_index(drop=True)
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_total.to_parquet(output_path, index=False)
    logger.info(
        "Clasificaciones SBS consolidadas en %s: %d filas, %d periodos (%s -> %s).",
        output_path,
        len(df_total),
        df_total["periodo"].nunique(),
        df_total["periodo"].min(),
        df_total["periodo"].max(),
    )
    return df_total


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Extractor oficial del Resumen de Clasificaciones SBS (2012-03 en adelante)."
    )
    parser.add_argument("--desde", default="2012-03", help="Periodo inicial YYYY-MM (por defecto: 2012-03).")
    parser.add_argument("--hasta", default=None, help="Periodo final YYYY-MM opcional.")
    parser.add_argument("--force", action="store_true", help="Fuerza re-descarga ignorando caché local.")
    parser.add_argument("--solo-locales", action="store_true", help="Procesa únicamente archivos ya guardados en raw.")
    parser.add_argument("--raw-dir", type=Path, default=RAW_CLASIF_DIR, help="Directorio de caché cruda.")
    parser.add_argument("--output", type=Path, default=OUTPUT_CLASIF_RAW_PATH, help="Ruta parquet de salida.")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    try:
        df = consolidar_clasificaciones_sbs(
            desde=args.desde,
            hasta=args.hasta,
            raw_dir=args.raw_dir,
            output_path=args.output,
            force=args.force,
            solo_locales=args.solo_locales,
        )
        print(
            f"OK | Filas={len(df)} | Periodos={df['periodo'].nunique()} "
            f"[{df['periodo'].min()} -> {df['periodo'].max()}] | "
            f"Entidades={df['entidad_raw'].nunique()}"
        )
        return 0
    except (SBSExtractionBlockedError, FileNotFoundError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
