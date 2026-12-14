"""
entity_catalog.py
Catálogo maestro de homologación de entidades financieras del sistema SBS peruano.

Asigna un `entity_id` único y `nombre_canonico` a cada institución de las 4 tipologías
objetivo (`Banco`, `Financiera`, `Caja Municipal`, `Caja Rural`), unificando cambios de
razón social, transformaciones societarias y variantes ortográficas entre `dataset_sf_esf.csv`,
`sbs_anual_indicadores.parquet` y `sbs_clasificaciones_raw.parquet`.

Preserva además `tipo_entidad_vigente` para registrar cambios históricos de tipología
(ej. `CRAC Credinka` -> `Financiera Credinka`, `Compartamos Financiera` -> `Compartamos Banco`)
y excluye de forma auditable entidades fuera de las 4 tipologías o filas duplicadas (`Oficina Perú`).
"""

from __future__ import annotations

import argparse
import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import (
    CLASIF_RAW_PATH,
    RAW_ESF_PATH,
    REPORTS_DIR,
    SBS_ANUAL_INDICADORES_PATH,
)

logger = logging.getLogger(__name__)

TIPOLOGIAS_VALIDAS: tuple[str, ...] = (
    "Banco",
    "Financiera",
    "Caja Municipal",
    "Caja Rural",
)


@dataclass(frozen=True)
class DefinicionEntidad:
    """Entidad financiera canónica perteneciente a las 4 tipologías SBS objetivo."""

    entity_id: str
    nombre_canonico: str
    tipo_entidad: str
    # Mapeo de alias crudo -> tipo_entidad_vigente en ese momento histórico
    alias_vigentes: tuple[tuple[str, str], ...]


# Catálogo maestro exhaustivo (todas las entidades históricas 2010-2025 en las 4 tipologías)
CATALOGO_ENTIDADES: tuple[DefinicionEntidad, ...] = (
    # ─── BANCOS ──────────────────────────────────────────────────────────────
    DefinicionEntidad(
        entity_id="BANCO_CREDITO",
        nombre_canonico="Banco de Crédito del Perú",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("Banco de Crédito", "Banco"),
            ("Banco de Crédito del Perú", "Banco"),
            ("B. De Crédito del Perú (con sucursales en el exterior)", "Banco"),
            ("B. De Crédito del Perú", "Banco"),
            ("BCP", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="BANCO_CONTINENTAL",
        nombre_canonico="Banco BBVA Perú",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("Banco Continental", "Banco"),
            ("B. Continental", "Banco"),
            ("B. BBVA Perú", "Banco"),
            ("Banco BBVA Perú", "Banco"),
            ("BBVA Perú", "Banco"),
            ("BBVA Continental", "Banco"),
            ("BBVA", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="SCOTIABANK",
        nombre_canonico="Scotiabank Perú",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("Scotiabank", "Banco"),
            ("Scotiabank Perú", "Banco"),
            ("Scotiabank Perú (con Sucursales en el Exterior)", "Banco"),
            ("Scotiabank Perú con Sucursales en el Exterior", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="INTERBANK",
        nombre_canonico="Interbank",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("Interbank", "Banco"),
            ("Interbank (con sucursales en el exterior)", "Banco"),
            ("Interbank (con sucursales en el exterior", "Banco"),
            ("Banco Internacional del Perú", "Banco"),
            ("Banco Internacional del Perú - Interbank", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="MIBANCO",
        nombre_canonico="Mibanco",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("Mibanco", "Banco"),
            ("Mibanco Banco de la Microempresa", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="BANBIF",
        nombre_canonico="Banco Interamericano de Finanzas",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("Banco Interamericano de Finanzas", "Banco"),
            ("B. Interamericano de Finanzas", "Banco"),
            ("BanBif", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="BANCO_PICHINCHA",
        nombre_canonico="Banco Pichincha",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("Banco Financiero", "Banco"),
            ("B. Financiero", "Banco"),
            ("Banco Pichincha", "Banco"),
            ("B. Pichincha", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="BANCO_GNB",
        nombre_canonico="Banco GNB",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("Banco HSBC", "Banco"),
            ("HSBC Bank Perú", "Banco"),
            ("Banco GNB", "Banco"),
            ("B. GNB", "Banco"),
            ("B. GNB**", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="BANCO_ALFIN",
        nombre_canonico="Banco Alfin",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("Banco Azteca", "Banco"),
            ("B. Azteca Perú", "Banco"),
            ("Banco Azteca del Perú", "Banco"),
            ("Banco Alfin", "Banco"),
            ("Alfin Banco", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="BANCO_FALABELLA",
        nombre_canonico="Banco Falabella",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("Banco Falabella", "Banco"),
            ("B. Falabella Perú", "Banco"),
            ("Banco Falabella Perú", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="BANCO_RIPLEY",
        nombre_canonico="Banco Ripley",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("Banco Ripley", "Banco"),
            ("B. Ripley", "Banco"),
            ("Banco Ripley Perú", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="BANCOM",
        nombre_canonico="Banco de Comercio",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("Banco de Comercio", "Banco"),
            ("B. De Comercio", "Banco"),
            ("BANCOM", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="BANCO_SANTANDER",
        nombre_canonico="Banco Santander Perú",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("Banco Santander", "Banco"),
            ("B. Santander Perú", "Banco"),
            ("Banco Santander Perú", "Banco"),
            ("Santander Peru", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="SANTANDER_CONSUMER",
        nombre_canonico="Santander Consumer Bank",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("Crediscotia Financiera", "Financiera"),
            ("Financiera Santander Consumer S.A.", "Financiera"),
            ("Financiera Santander Consumer", "Financiera"),
            ("Santander Consumer Bank S.A", "Banco"),
            ("Santander Consumer Bank S.A.", "Banco"),
            ("Santander Consumer Bank", "Banco"),
            ("BN. SANTANDER CONS.", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="COMPARTAMOS",
        nombre_canonico="Compartamos Banco",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("Compartamos Financiera", "Financiera"),
            ("Compartamos Banco", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CITIBANK",
        nombre_canonico="Citibank del Perú",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("Citibank", "Banco"),
            ("Citibank del Perú", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="BANCO_ICBC",
        nombre_canonico="Banco ICBC",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("Banco ICBC", "Banco"),
            ("B. ICBC", "Banco"),
            ("ICBC Peru Bank", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="BANK_OF_CHINA",
        nombre_canonico="Bank of China (Perú)",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("BANK OF CHINA (PERU)", "Banco"),
            ("Bank of China", "Banco"),
            ("Bank of China (Perú)", "Banco"),
            ("B. China Perú", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="BANCO_BCI",
        nombre_canonico="Banco BCI Perú",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("BCI Perú", "Banco"),
            ("B. BCI Perú", "Banco"),
            ("Banco BCI Perú", "Banco"),
            ("Banco BCI", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="DEUTSCHE_BANK",
        nombre_canonico="Deutsche Bank Perú",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("Deutsche Bank", "Banco"),
            ("Deutsche Bank Perú", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="JP_MORGAN",
        nombre_canonico="JP Morgan Banco de Inversión",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("JP Morgan", "Banco"),
            ("J.P. Morgan Banco de Inversión", "Banco"),
            ("JP Morgan Banco de Inversión", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="BANCO_NACION",
        nombre_canonico="Banco de la Nación",
        tipo_entidad="Banco",
        alias_vigentes=(
            ("Nacion", "Banco"),
            ("Banco de la Nación", "Banco"),
        ),
    ),
    # ─── FINANCIERAS ─────────────────────────────────────────────────────────
    DefinicionEntidad(
        entity_id="FINANCIERA_CONFIANZA",
        nombre_canonico="Financiera Confianza",
        tipo_entidad="Financiera",
        alias_vigentes=(("Financiera Confianza", "Financiera"),),
    ),
    DefinicionEntidad(
        entity_id="FINANCIERA_EFECTIVA",
        nombre_canonico="Financiera Efectiva",
        tipo_entidad="Financiera",
        alias_vigentes=(
            ("Financiera Efectiva", "Financiera"),
            ("Banco Efectiva", "Banco"),
        ),
    ),
    DefinicionEntidad(
        entity_id="FINANCIERA_PROEMPRESA",
        nombre_canonico="Financiera Proempresa",
        tipo_entidad="Financiera",
        alias_vigentes=(
            ("Financiera Proempresa", "Financiera"),
            ("FINANC. PROEMPRESA", "Financiera"),
        ),
    ),
    DefinicionEntidad(
        entity_id="FINANCIERA_QAPAQ",
        nombre_canonico="Financiera Qapaq",
        tipo_entidad="Financiera",
        alias_vigentes=(
            ("Financiera Qapaq", "Financiera"),
            ("Financiera Qapaq**", "Financiera"),
        ),
    ),
    DefinicionEntidad(
        entity_id="FINANCIERA_OH",
        nombre_canonico="Financiera Oh!",
        tipo_entidad="Financiera",
        alias_vigentes=(
            ("Financiera Uno", "Financiera"),
            ("Financiera UNO", "Financiera"),
            ("Financiera Oh!", "Financiera"),
            ("INFINANCE XP S.A.", "Financiera"),
            ("INFINANCE XP", "Financiera"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CREDINKA",
        nombre_canonico="Financiera Credinka",
        tipo_entidad="Financiera",
        alias_vigentes=(
            ("CRAC Credinka", "Caja Rural"),
            ("Caja Rural de Ahorro y Crédito Credinka", "Caja Rural"),
            ("Financiera Credinka", "Financiera"),
            ("FINANC. CREDINKA", "Financiera"),
        ),
    ),
    DefinicionEntidad(
        entity_id="FINANCIERA_TFC",
        nombre_canonico="Financiera TFC",
        tipo_entidad="Financiera",
        alias_vigentes=(
            ("Financiera TFC", "Financiera"),
            ("Financiera TFC S.A.", "Financiera"),
            ("FINANCIERA TFC EL", "Financiera"),
        ),
    ),
    DefinicionEntidad(
        entity_id="AMERIKA_FINANCIERA",
        nombre_canonico="Amérika Financiera",
        tipo_entidad="Financiera",
        alias_vigentes=(
            ("Amérika Financiera", "Financiera"),
            ("AMERIKA FINANC. EL", "Financiera"),
        ),
    ),
    DefinicionEntidad(
        entity_id="FINANCIERA_EDYFICAR",
        nombre_canonico="Financiera Edyficar",
        tipo_entidad="Financiera",
        alias_vigentes=(("Financiera Edyficar", "Financiera"),),
    ),
    DefinicionEntidad(
        entity_id="FINANCIERA_CREAR",
        nombre_canonico="Financiera Crear",
        tipo_entidad="Financiera",
        alias_vigentes=(("Financiera Crear", "Financiera"),),
    ),
    DefinicionEntidad(
        entity_id="FINANCIERA_UNIVERSAL",
        nombre_canonico="Financiera Universal",
        tipo_entidad="Financiera",
        alias_vigentes=(
            ("Financiera Universal", "Financiera"),
            ("Financiera Universal **", "Financiera"),
        ),
    ),
    DefinicionEntidad(
        entity_id="FINANCIERA_NUEVA_VISION",
        nombre_canonico="Financiera Nueva Visión",
        tipo_entidad="Financiera",
        alias_vigentes=(("Financiera Nueva Visión", "Financiera"),),
    ),
    DefinicionEntidad(
        entity_id="FINANCIERA_SURGIR",
        nombre_canonico="Financiera Surgir",
        tipo_entidad="Financiera",
        alias_vigentes=(
            ("Financiera Surgir", "Financiera"),
            ("Surgir", "Financiera"),
        ),
    ),
    DefinicionEntidad(
        entity_id="MITSUI_AUTO_FINANCE",
        nombre_canonico="Mitsui Auto Finance",
        tipo_entidad="Financiera",
        alias_vigentes=(
            ("Mitsui Auto Finance", "Financiera"),
            ("Mitsui Auto Finance Perú", "Financiera"),
        ),
    ),
    # ─── CAJAS MUNICIPALES (CMAC / CMCP) ─────────────────────────────────────
    DefinicionEntidad(
        entity_id="CMAC_AREQUIPA",
        nombre_canonico="CMAC Arequipa",
        tipo_entidad="Caja Municipal",
        alias_vigentes=(
            ("CMAC Arequipa", "Caja Municipal"),
            ("Caja Municipal de Ahorro y Crédito de Arequipa", "Caja Municipal"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CMAC_CUSCO",
        nombre_canonico="CMAC Cusco",
        tipo_entidad="Caja Municipal",
        alias_vigentes=(
            ("CMAC Cusco", "Caja Municipal"),
            ("Caja Municipal de Ahorro y Crédito Cusco", "Caja Municipal"),
            ("Caja Municipal de Ahorro y Crédito de Cusco", "Caja Municipal"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CMAC_DEL_SANTA",
        nombre_canonico="CMAC Del Santa",
        tipo_entidad="Caja Municipal",
        alias_vigentes=(
            ("CMAC Del Santa", "Caja Municipal"),
            ("Caja Municipal de Ahorro y Crédito Del Santa", "Caja Municipal"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CMAC_HUANCAYO",
        nombre_canonico="CMAC Huancayo",
        tipo_entidad="Caja Municipal",
        alias_vigentes=(
            ("CMAC Huancayo", "Caja Municipal"),
            ("Caja Municipal de Ahorro y Crédito de Huancayo", "Caja Municipal"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CMAC_ICA",
        nombre_canonico="CMAC Ica",
        tipo_entidad="Caja Municipal",
        alias_vigentes=(
            ("CMAC Ica", "Caja Municipal"),
            ("Caja Municipal de Ahorro y Crédito de Ica", "Caja Municipal"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CMAC_MAYNAS",
        nombre_canonico="CMAC Maynas",
        tipo_entidad="Caja Municipal",
        alias_vigentes=(
            ("CMAC Maynas", "Caja Municipal"),
            ("Caja Municipal de Ahorro y Crédito de Maynas", "Caja Municipal"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CMAC_PAITA",
        nombre_canonico="CMAC Paita",
        tipo_entidad="Caja Municipal",
        alias_vigentes=(
            ("CMAC Paita", "Caja Municipal"),
            ("Caja Municipal de Ahorro y Crédito de Paita", "Caja Municipal"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CMAC_PISCO",
        nombre_canonico="CMAC Pisco",
        tipo_entidad="Caja Municipal",
        alias_vigentes=(
            ("CMAC Pisco", "Caja Municipal"),
            ("Caja Municipal de Ahorro y Crédito de Pisco", "Caja Municipal"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CMAC_PIURA",
        nombre_canonico="CMAC Piura",
        tipo_entidad="Caja Municipal",
        alias_vigentes=(
            ("CMAC Piura", "Caja Municipal"),
            ("Caja Municipal de Ahorro y Crédito de Piura", "Caja Municipal"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CMAC_SULLANA",
        nombre_canonico="CMAC Sullana",
        tipo_entidad="Caja Municipal",
        alias_vigentes=(
            ("CMAC Sullana", "Caja Municipal"),
            ("Caja Municipal de Ahorro y Crédito de Sullana", "Caja Municipal"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CMAC_TACNA",
        nombre_canonico="CMAC Tacna",
        tipo_entidad="Caja Municipal",
        alias_vigentes=(
            ("CMAC Tacna", "Caja Municipal"),
            ("Caja Municipal de Ahorro y Crédito de Tacna", "Caja Municipal"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CMAC_TRUJILLO",
        nombre_canonico="CMAC Trujillo",
        tipo_entidad="Caja Municipal",
        alias_vigentes=(
            ("CMAC Trujillo", "Caja Municipal"),
            ("Caja Municipal de Ahorro y Crédito de Trujillo", "Caja Municipal"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CMCP_LIMA",
        nombre_canonico="CMCP Lima",
        tipo_entidad="Caja Municipal",
        alias_vigentes=(
            ("CMCP Lima", "Caja Municipal"),
            ("Caja Metropolitana de Lima", "Caja Municipal"),
            ("Caja Municipal de Crédito Popular de Lima", "Caja Municipal"),
        ),
    ),
    # ─── CAJAS RURALES (CRAC) ────────────────────────────────────────────────
    DefinicionEntidad(
        entity_id="CRAC_CENCOSUD_SCOTIA",
        nombre_canonico="CRAC Cencosud Scotia",
        tipo_entidad="Caja Rural",
        alias_vigentes=(
            ("Banco Cencosud", "Banco"),
            ("B. Cencosud", "Banco"),
            ("CAJA CAT PERU", "Caja Rural"),
            ("CRAC CAT", "Caja Rural"),
            ("CRAC Cencosud Scotia", "Caja Rural"),
            ("Caja Rural de Ahorro y Crédito Cencosud Scotia", "Caja Rural"),
            ("Caja Rural de Ahorro y Crédito CAT Perú", "Caja Rural"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CRAC_CAJAMARCA",
        nombre_canonico="CRAC Cajamarca",
        tipo_entidad="Caja Rural",
        alias_vigentes=(
            ("CRAC Cajamarca", "Caja Rural"),
            ("Caja Rural de Ahorro y Crédito Cajamarca", "Caja Rural"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CRAC_CHAVIN",
        nombre_canonico="CRAC Chavín",
        tipo_entidad="Caja Rural",
        alias_vigentes=(
            ("CRAC Chavín", "Caja Rural"),
            ("CRAC Chavín (*)", "Caja Rural"),
            ("Caja Rural de Ahorro y Crédito Chavín", "Caja Rural"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CRAC_DEL_CENTRO",
        nombre_canonico="CRAC Del Centro",
        tipo_entidad="Caja Rural",
        alias_vigentes=(
            ("CRAC Del Centro", "Caja Rural"),
            ("CRAC del Centro", "Caja Rural"),
            ("Caja Rural de Ahorro y Crédito Del Centro", "Caja Rural"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CRAC_INCASUR",
        nombre_canonico="CRAC Incasur",
        tipo_entidad="Caja Rural",
        alias_vigentes=(
            ("CRAC Incasur", "Caja Rural"),
            ("Caja Rural de Ahorro y Crédito Incasur", "Caja Rural"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CRAC_INCASA",
        nombre_canonico="CRAC Incasa",
        tipo_entidad="Caja Rural",
        alias_vigentes=(
            ("Incasa", "Caja Rural"),
            ("CRAC Incasa", "Caja Rural"),
            ("Caja Rural de Ahorro y Crédito Incasa", "Caja Rural"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CRAC_LIBERTADORES_AYACUCHO",
        nombre_canonico="CRAC Libertadores Ayacucho",
        tipo_entidad="Caja Rural",
        alias_vigentes=(
            ("CRAC Libertadores Ayacucho", "Caja Rural"),
            ("Caja Rural de Ahorro y Crédito Libertadores de Ayacucho", "Caja Rural"),
            ("CAJA LOS LIBERTADORE", "Caja Rural"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CRAC_LOS_ANDES",
        nombre_canonico="CRAC Los Andes",
        tipo_entidad="Caja Rural",
        alias_vigentes=(
            ("CRAC Los Andes", "Caja Rural"),
            ("Caja Rural de Ahorro y Crédito Los Andes", "Caja Rural"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CRAC_NUESTRA_GENTE",
        nombre_canonico="CRAC Nuestra Gente",
        tipo_entidad="Caja Rural",
        alias_vigentes=(
            ("CRAC Nuestra Gente", "Caja Rural"),
            ("Caja Rural de Ahorro y Crédito Nuestra Gente", "Caja Rural"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CRAC_PROFINANZAS",
        nombre_canonico="CRAC Profinanzas",
        tipo_entidad="Caja Rural",
        alias_vigentes=(
            ("CRAC Profinanzas", "Caja Rural"),
            ("Caja Rural de Ahorro y Crédito Profinanzas", "Caja Rural"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CRAC_PRYMERA",
        nombre_canonico="CRAC Prymera",
        tipo_entidad="Caja Rural",
        alias_vigentes=(
            ("CRAC Prymera", "Caja Rural"),
            ("Caja Rural de Ahorro y Crédito Prymera", "Caja Rural"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CRAC_RAIZ",
        nombre_canonico="CRAC Raíz",
        tipo_entidad="Caja Rural",
        alias_vigentes=(
            ("CRAC Raíz", "Caja Rural"),
            ("Caja Rural de Ahorro y Crédito Raíz", "Caja Rural"),
            ("CRAC Raíz en Liquida", "Caja Rural"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CRAC_SENOR_DE_LUREN",
        nombre_canonico="CRAC Señor de Luren",
        tipo_entidad="Caja Rural",
        alias_vigentes=(
            ("CRAC Señor De Luren", "Caja Rural"),
            ("CRAC Señor de Luren", "Caja Rural"),
            ("Caja Rural de Ahorro y Crédito Señor de Luren", "Caja Rural"),
            ("CR SR LUREN EL", "Caja Rural"),
        ),
    ),
    DefinicionEntidad(
        entity_id="CRAC_SIPAN",
        nombre_canonico="CRAC Señor de Sipán",
        tipo_entidad="Caja Rural",
        alias_vigentes=(
            ("CRAC Señor de Sipán", "Caja Rural"),
            ("CRAC Sipán", "Caja Rural"),
            ("Caja Rural de Ahorro y Crédito Señor de Sipán", "Caja Rural"),
            ("CRAC SIPAN LIQUID.", "Caja Rural"),
        ),
    ),
)

_EXCLUSIONES_EXPLICITAS: dict[str, str] = {
    "BANPRUEBA": "entidad_prueba_interna_sbs",
    "BANCO DE CREDITO OFICINA PERU": "duplicado_contable_oficina_peru",
    "INTERBANK OFICINA PERU": "duplicado_contable_oficina_peru",
    "SCOTIABANK OFICINA PERU": "duplicado_contable_oficina_peru",
    "AGROBANCO": "banca_estatal_segundo_piso_o_fomento",
    "COFIDE": "banca_estatal_segundo_piso_o_fomento",
    "FONDO MIVIVIENDA": "banca_estatal_segundo_piso_o_fomento",
    "AMERICA FACTORING": "otra_tipologia_fuera_de_rubrica",
    "FACTORING TOTAL": "otra_tipologia_fuera_de_rubrica",
    "LEASING PERU": "otra_tipologia_fuera_de_rubrica",
    "LEASING TOTAL": "otra_tipologia_fuera_de_rubrica",
    "MITSUI MASA LEASING": "otra_tipologia_fuera_de_rubrica",
    "VOLVO LEASING PERU": "otra_tipologia_fuera_de_rubrica",
    "CORFID": "otra_tipologia_fuera_de_rubrica",
    "FIDUPERU": "otra_tipologia_fuera_de_rubrica",
    "LA FIDUCIARIA": "otra_tipologia_fuera_de_rubrica",
    "SOLUCION ADMINISTRADORA HIPOTECARIA": "otra_tipologia_fuera_de_rubrica",
    "SURA EAH": "otra_tipologia_fuera_de_rubrica",
}


def normalizar_clave_entidad(nombre: object) -> str:
    """Normaliza variantes de escritura de entidades SBS a una clave ASCII limpia."""
    s = unicodedata.normalize("NFKD", str(nombre or ""))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.upper()
    s = re.sub(r"\(\*\)|\*+", " ", s)
    s = re.sub(r"\(\s*CON\s+SUCURSALES\s+EN\s+EL\s+EXTERIOR\)?", " ", s)
    s = re.sub(r"\bCON\s+SUCURSALES\s+EN\s+EL\s+EXTERIOR\b", " ", s)
    s = re.sub(r"\b(?:S\.?\s*A\.?\s*A\.?|S\.?\s*A\.?\s*C\.?|S\.?\s*A\.?)\b", " ", s)
    s = re.sub(r"\bCAJA MUNICIPAL DE AHORRO Y CREDITO\s+(?:DE\s+)?", "CMAC ", s)
    s = re.sub(r"\bCAJA RURAL DE AHORRO Y CREDITO\s+(?:DE\s+)?", "CRAC ", s)
    s = re.sub(r"^\s*(?:B\.|BCO\.?)\s+", "BANCO ", s)
    s = re.sub(r"[^A-Z0-9\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _construir_indice_aliases() -> dict[str, tuple[DefinicionEntidad, str]]:
    indice: dict[str, tuple[DefinicionEntidad, str]] = {}
    for definicion in CATALOGO_ENTIDADES:
        for alias, tipo_vigente in definicion.alias_vigentes:
            clave = normalizar_clave_entidad(alias)
            if clave in indice and indice[clave][0].entity_id != definicion.entity_id:
                raise ValueError(f"Colisión de alias {clave!r} entre {indice[clave][0].entity_id} y {definicion.entity_id}")
            indice[clave] = (definicion, tipo_vigente)
    return indice


_INDICE_ALIASES = _construir_indice_aliases()


def resolver_entidad(nombre_raw: object, tipo_raw: object | None = None) -> dict[str, Any]:
    """
    Homologa un nombre crudo de entidad hacia el catálogo maestro SBS.

    Retorna siempre un diccionario con:
    entidad_raw, incluida, entity_id, nombre_canonico, tipo_entidad,
    tipo_entidad_vigente, motivo_exclusion.
    """
    nombre_str = re.sub(r"\s+", " ", str(nombre_raw or "")).strip()
    clave = normalizar_clave_entidad(nombre_str)

    if not clave:
        return {
            "entidad_raw": nombre_str,
            "incluida": False,
            "entity_id": None,
            "nombre_canonico": None,
            "tipo_entidad": None,
            "tipo_entidad_vigente": None,
            "motivo_exclusion": "nombre_vacio",
        }

    # 1. Exclusiones explícitas (duplicados contables Oficina Perú, banca fomento, leasing/factoring/fidu/EAH)
    if clave in _EXCLUSIONES_EXPLICITAS:
        return {
            "entidad_raw": nombre_str,
            "incluida": False,
            "entity_id": None,
            "nombre_canonico": None,
            "tipo_entidad": None,
            "tipo_entidad_vigente": None,
            "motivo_exclusion": _EXCLUSIONES_EXPLICITAS[clave],
        }

    # 2. Exclusión por tipología ajena (EDPYME, EC, Seguros, Cooperativas, AFP, Fondos)
    tipo_raw_norm = normalizar_clave_entidad(tipo_raw) if tipo_raw is not None else ""
    if re.search(r"\bEDPYME\b|^EC\s|\bEMPRESA DE CREDITOS?\b|\bEMP CRED\b", f"{clave} {tipo_raw_norm}"):
        return {
            "entidad_raw": nombre_str,
            "incluida": False,
            "entity_id": None,
            "nombre_canonico": None,
            "tipo_entidad": None,
            "tipo_entidad_vigente": None,
            "motivo_exclusion": "edpyme_o_empresa_de_creditos",
        }
    if re.search(
        r"\b(SEGURO|SEGUROS|ASEGURADORA|COOPERATIVA|COOPAC|AFP|FONDO|FIDEICOMISO|AFIANZADORA|LEASING|FACTORING)\b",
        f"{clave} {tipo_raw_norm}",
    ):
        return {
            "entidad_raw": nombre_str,
            "incluida": False,
            "entity_id": None,
            "nombre_canonico": None,
            "tipo_entidad": None,
            "tipo_entidad_vigente": None,
            "motivo_exclusion": "otra_tipologia_fuera_de_rubrica",
        }

    # 3. Búsqueda exacta en el catálogo maestro normalizado
    if clave in _INDICE_ALIASES:
        definicion, tipo_vigente = _INDICE_ALIASES[clave]
        return {
            "entidad_raw": nombre_str,
            "incluida": True,
            "entity_id": definicion.entity_id,
            "nombre_canonico": definicion.nombre_canonico,
            "tipo_entidad": definicion.tipo_entidad,
            "tipo_entidad_vigente": tipo_vigente,
            "motivo_exclusion": "",
        }

    return {
        "entidad_raw": nombre_str,
        "incluida": False,
        "entity_id": None,
        "nombre_canonico": None,
        "tipo_entidad": None,
        "tipo_entidad_vigente": None,
        "motivo_exclusion": "entidad_no_reconocida_revisar",
    }


def generar_auditoria_homologacion(
    esf_path: Path = RAW_ESF_PATH,
    anual_path: Path = SBS_ANUAL_INDICADORES_PATH,
    clasif_raw_path: Path = CLASIF_RAW_PATH,
    output_path: Path = REPORTS_DIR / "auditoria_homologacion.csv",
) -> pd.DataFrame:
    """
    Audita todas las entidades crudas de ESF/ER, SBS anual y Clasificaciones SBS (si existe),
    verificando la tasa de match entre fuentes y exportando `reports/auditoria_homologacion.csv`.
    """
    esf_ents = set(
        pd.read_csv(esf_path, encoding="utf-8-sig", usecols=["ENTIDAD"])["ENTIDAD"]
        .dropna()
        .astype(str)
        .str.strip()
        .unique()
    )

    anual_ents: set[str] = set()
    if anual_path.exists():
        anual_ents = set(
            pd.read_parquet(anual_path, columns=["entidad_raw"])["entidad_raw"]
            .dropna()
            .astype(str)
            .str.strip()
            .unique()
        )

    clasif_ents: set[str] = set()
    mapa_tipo_clasif: dict[str, str] = {}
    if clasif_raw_path.exists():
        df_cl = pd.read_parquet(clasif_raw_path, columns=["entidad_raw", "tipo_entidad_raw"]).dropna(subset=["entidad_raw"])
        df_cl["entidad_raw"] = df_cl["entidad_raw"].astype(str).str.strip()
        clasif_ents = set(df_cl["entidad_raw"].unique())
        mapa_tipo_clasif = (
            df_cl.drop_duplicates("entidad_raw")
            .set_index("entidad_raw")["tipo_entidad_raw"]
            .astype(str)
            .to_dict()
        )

    todas_crudas = sorted(esf_ents | anual_ents | clasif_ents)
    ids_esf = {
        resolver_entidad(e)["entity_id"]
        for e in esf_ents
        if resolver_entidad(e)["incluida"]
    }
    ids_anual = {
        resolver_entidad(e)["entity_id"]
        for e in anual_ents
        if resolver_entidad(e)["incluida"]
    }
    ids_clasif = {
        resolver_entidad(e, mapa_tipo_clasif.get(e))["entity_id"]
        for e in clasif_ents
        if resolver_entidad(e, mapa_tipo_clasif.get(e))["incluida"]
    }

    pct_match_clasif = (
        round((len(ids_clasif & ids_esf) / len(ids_clasif)) * 100.0, 2)
        if ids_clasif
        else None
    )
    pct_match_anual = (
        round((len(ids_anual & ids_esf) / len(ids_anual)) * 100.0, 2)
        if ids_anual
        else None
    )

    filas: list[dict[str, Any]] = []
    for raw in todas_crudas:
        res = resolver_entidad(raw, mapa_tipo_clasif.get(raw))
        eid = res["entity_id"]
        filas.append({
            "entidad_raw": raw,
            "incluida": res["incluida"],
            "entity_id": eid,
            "nombre_canonico": res["nombre_canonico"],
            "tipo_entidad": res["tipo_entidad"],
            "tipo_entidad_vigente": res["tipo_entidad_vigente"],
            "motivo_exclusion": res["motivo_exclusion"],
            "en_esf_er": raw in esf_ents,
            "en_sbs_anual": raw in anual_ents,
            "en_clasificaciones_raw": raw in clasif_ents,
            "match_entity_id_en_esf": bool(eid and eid in ids_esf),
            "pct_match_clasif_vs_esf": pct_match_clasif,
            "pct_match_anual_vs_esf": pct_match_anual,
        })

    df_audit = pd.DataFrame(filas).sort_values(
        ["incluida", "tipo_entidad", "entity_id", "entidad_raw"],
        ascending=[False, True, True, True],
        na_position="last",
    ).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_audit.to_csv(output_path, index=False, encoding="utf-8-sig")

    n_no_rec = int((df_audit["motivo_exclusion"] == "entidad_no_reconocida_revisar").sum())
    logger.info(
        "Auditoría de homologación exportada en %s: %d nombres crudos (%d incluidos -> %d entity_id únicos, %d excluidos, %d no reconocidos).",
        output_path,
        len(df_audit),
        int(df_audit["incluida"].sum()),
        df_audit.loc[df_audit["incluida"], "entity_id"].nunique(),
        int((~df_audit["incluida"]).sum()),
        n_no_rec,
    )
    return df_audit


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    df_audit = generar_auditoria_homologacion()
    inc = df_audit[df_audit["incluida"]]
    por_tipo = inc.groupby("tipo_entidad")["entity_id"].nunique().to_dict()
    no_rec = df_audit[df_audit["motivo_exclusion"] == "entidad_no_reconocida_revisar"]["entidad_raw"].tolist()
    print(
        f"OK | Nombres crudos={len(df_audit)} | Incluidos={len(inc)} | "
        f"entity_id únicos={inc['entity_id'].nunique()} | Por tipología={por_tipo} | "
        f"No reconocidos={no_rec}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
