"""
data_bcrp.py
Módulo puente de compatibilidad hacia atrás (deprecado).
Usa directamente `src.extract.bcrp_macro`.
"""

import warnings

from src.extract.bcrp_macro import (
    COLUMNAS_MACRO,
    SERIES_CONFIG,
    obtener_macroeconomicos,
)

warnings.warn(
    "src.data_bcrp está deprecado; usa src.extract.bcrp_macro.",
    DeprecationWarning,
    stacklevel=2,
)

__all__ = ["COLUMNAS_MACRO", "SERIES_CONFIG", "obtener_macroeconomicos"]
