"""
run_pipeline.py
Orquestador CLI reproducible de extremo a extremo para el pipeline de predicción
de riesgo financiero en el Sistema Financiero Peruano (SBS).

Uso:
    python run_pipeline.py --step all --solo-locales
    python run_pipeline.py --step evaluate
"""

from __future__ import annotations

import argparse
import logging

from src.clean import sbs_financials, target_consolidation
from src.config import BCRP_MACRO_PATH
from src.evaluation import metrics
from src.extract import bcrp_macro, sbs_anual_parser, sbs_clasificaciones
from src.features import build_panel
from src.models import train_all

logger = logging.getLogger(__name__)


def _ejecutar_extract(solo_locales: bool) -> int:
    rc = sbs_anual_parser.main([])
    if rc != 0:
        return rc

    if solo_locales and BCRP_MACRO_PATH.exists():
        logger.info("Reutilizando caché local de BCRP macro en %s (--solo-locales).", BCRP_MACRO_PATH)
    else:
        rc = bcrp_macro.main([])
        if rc != 0:
            return rc

    return sbs_clasificaciones.main(["--solo-locales"] if solo_locales else [])


def _ejecutar_clean() -> int:
    rc = sbs_financials.main()
    if rc != 0:
        return rc
    return target_consolidation.main()


def _ejecutar_features() -> int:
    return build_panel.main([])


def _ejecutar_train() -> int:
    return train_all.main([])


def _ejecutar_evaluate() -> int:
    return metrics.main([])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Orquestador reproducible del pipeline SBS (extracción, limpieza, features, entrenamiento y evaluación)."
    )
    parser.add_argument(
        "--step",
        choices=("extract", "clean", "features", "train", "evaluate", "all"),
        default="all",
        help="Etapa del pipeline a ejecutar (por defecto: all).",
    )
    parser.add_argument(
        "--solo-locales",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Usa exclusivamente los archivos cacheados en local sin peticiones externas (por defecto: True).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    pasos = ["extract", "clean", "features", "train", "evaluate"] if args.step == "all" else [args.step]
    for paso in pasos:
        logger.info(">>> Ejecutando etapa: %s", paso.upper())
        if paso == "extract":
            rc = _ejecutar_extract(args.solo_locales)
        elif paso == "clean":
            rc = _ejecutar_clean()
        elif paso == "features":
            rc = _ejecutar_features()
        elif paso == "train":
            rc = _ejecutar_train()
        else:
            rc = _ejecutar_evaluate()

        if rc != 0:
            logger.error("La etapa '%s' finalizó con código de error %d.", paso, rc)
            return rc

    logger.info("PIPELINE COMPLETO FINALIZADO OK (step=%s).", args.step)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
