"""
data_sbs_target.py — MÓDULO OBSOLETO Y DESACTIVADO.

El motor sintético CAMEL que generaba etiquetas heurísticas sobre los propios ratios
financieros fue eliminado por completo para cumplir la regla de cero datos sintéticos
y cero fuga de datos.

Utiliza en su lugar:
- Extracción real: `src.extract.sbs_clasificaciones`
- Consolidación y reglas multi-clasificadora: `src.clean.target_consolidation`
"""

from __future__ import annotations

import warnings


def evaluar_secuencia_camel_sbs(*_args, **_kwargs):
    """Bloqueado: el target sintético CAMEL fue eliminado del proyecto."""
    raise RuntimeError(
        "El motor sintético CAMEL fue eliminado. Usa `src.extract.sbs_clasificaciones` "
        "y `src.clean.target_consolidation` sobre clasificaciones oficiales SBS."
    )


def obtener_clasificaciones_sbs(*_args, **_kwargs):
    """Bloqueado: el catálogo sintético fue reemplazado por `src.clean.target_consolidation`."""
    raise RuntimeError(
        "Módulo obsoleto eliminado. Usa `src.clean.target_consolidation.ejecutar_consolidacion_target()`."
    )


warnings.warn(
    "src.data_sbs_target está obsoleto y desactivado; usa src.clean.target_consolidation.",
    DeprecationWarning,
    stacklevel=2,
)
