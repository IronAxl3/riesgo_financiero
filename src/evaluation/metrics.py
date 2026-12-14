"""
metrics.py
Motor de evaluación rigurosa para clases desbalanceadas y riesgo crediticio ordinal.

Genera a partir de los archivos OOF en `reports/oof/`:
- `reports/metricas_globales.json` y `reports/metricas_globales.csv`
- `reports/metricas_por_tipologia.csv` (Bancos, Financieras, CMAC, CRAC)
- `reports/metricas_por_periodo.csv`
- `reports/matrices_confusion.json`
- Figuras PNG en `reports/figures/`: matrices de confusión, comparativa por tipología,
  evolución temporal de Macro-F1 y top 15 feature importance.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.clean.entity_catalog import TIPOLOGIAS_VALIDAS
from src.config import MAPEO_CLASES_TARGET_PATH, REPORTS_DIR
from src.models.base import FIGURES_DIR, OOF_DIR, construir_df_oof, guardar_oof

logger = logging.getLogger(__name__)

_PATRON_OOF = re.compile(r"^oof_(.+)_(expanding|rolling)_(fundamentales|completo)\.parquet$")

_FAMILIA_POR_SLUG = {
    "logreg_multinomial": ("LogReg_Multinomial", "Lineal/Estadístico"),
    "logreg_ordinal_fh": ("LogReg_Ordinal_FH", "Lineal/Estadístico"),
    "randomforest": ("RandomForest", "Random Forest"),
    "lightgbm": ("LightGBM", "Gradient Boosting"),
    "xgboost": ("XGBoost", "Gradient Boosting"),
    "mlp_tabular": ("MLP_Tabular", "Red Neuronal"),
    "lstm_secuencial": ("LSTM_Secuencial", "Red Neuronal"),
    "consenso_4familias": ("Consenso_4Familias", "Ensamble 4 Familias"),
}

CONSENSO_PESOS: dict[str, float] = {
    "logreg_ordinal_fh": 0.20,
    "randomforest": 0.40,
    "lightgbm": 0.25,
    "lstm_secuencial": 0.15,
}


def _calcular_auc_seguro(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    """
    Calcula `roc_auc_macro_ovr` y `pr_auc_macro` de forma segura incluso si alguna
    clase minoritaria no tiene observaciones positivas en el subconjunto evaluado.
    """
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(probs, dtype=np.float64)
    n_clases = p_arr.shape[1]

    rocs: list[float] = []
    prs: list[float] = []
    for c in range(n_clases):
        y_bin = (y_arr == c).astype(int)
        n_pos = int(y_bin.sum())
        if n_pos == 0 or n_pos == len(y_bin):
            continue
        rocs.append(float(roc_auc_score(y_bin, p_arr[:, c])))
        prs.append(float(average_precision_score(y_bin, p_arr[:, c])))

    roc_macro = float(np.mean(rocs)) if rocs else float("nan")
    pr_macro = float(np.mean(prs)) if prs else float("nan")
    return roc_macro, pr_macro


def calcular_metricas_bloque(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    probs: np.ndarray,
    y_prev: np.ndarray | None = None,
) -> dict[str, float]:
    """Calcula el conjunto completo de métricas ordinales, de desbalanceo y transiciones."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    ys = np.asarray(y_score, dtype=np.float64)

    clases_obs = sorted(set(yt.tolist()) | set(yp.tolist()))
    macro_f1 = float(f1_score(yt, yp, labels=sorted(set(yt.tolist())), average="macro", zero_division=0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        bal_acc = float(balanced_accuracy_score(yt, yp)) if len(set(yt.tolist())) >= 1 else float("nan")
    acc = float(accuracy_score(yt, yp))
    acc_adj1 = float(np.mean(np.abs(yp - yt) <= 1))
    qwk = float(cohen_kappa_score(yt, yp, weights="quadratic")) if len(clases_obs) >= 2 else float("nan")
    mae_ord = float(mean_absolute_error(yt, ys))
    mae_cls = float(mean_absolute_error(yt, yp))
    roc_auc, pr_auc = _calcular_auc_seguro(yt, probs)

    out: dict[str, float] = {
        "n": int(len(yt)),
        "macro_f1": round(macro_f1, 4),
        "balanced_accuracy": round(bal_acc, 4) if not np.isnan(bal_acc) else np.nan,
        "accuracy": round(acc, 4),
        "accuracy_adyacente_1": round(acc_adj1, 4),
        "cohen_kappa_quadratic": round(qwk, 4) if not np.isnan(qwk) else np.nan,
        "mae_ordinal": round(mae_ord, 4),
        "mae_clase": round(mae_cls, 4),
        "roc_auc_macro_ovr": round(roc_auc, 4) if not np.isnan(roc_auc) else np.nan,
        "pr_auc_macro": round(pr_auc, 4) if not np.isnan(pr_auc) else np.nan,
    }

    # Análisis de transiciones (downgrades y upgrades respecto a y_prev_model)
    if y_prev is not None:
        mask_prev = ~np.isnan(y_prev)
        if np.any(mask_prev):
            yt_p = yt[mask_prev]
            yp_p = yp[mask_prev]
            yv_p = y_prev[mask_prev].astype(int)

            dg_true = (yt_p > yv_p).astype(int)
            dg_pred = (yp_p > yv_p).astype(int)
            ug_true = (yt_p < yv_p).astype(int)
            ug_pred = (yp_p < yv_p).astype(int)

            out["n_downgrades_reales"] = int(dg_true.sum())
            out["downgrade_precision"] = round(float(precision_score(dg_true, dg_pred, zero_division=0)), 4)
            out["downgrade_recall"] = round(float(recall_score(dg_true, dg_pred, zero_division=0)), 4)
            out["n_upgrades_reales"] = int(ug_true.sum())
            out["upgrade_precision"] = round(float(precision_score(ug_true, ug_pred, zero_division=0)), 4)
            out["upgrade_recall"] = round(float(recall_score(ug_true, ug_pred, zero_division=0)), 4)

    return out


def _graficar_matriz_confusion(
    cm: np.ndarray,
    etiquetas: list[str],
    titulo: str,
    ruta_png: Path,
) -> None:
    cm_sum = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm.astype(float), cm_sum, out=np.zeros_like(cm, dtype=float), where=cm_sum > 0)
    anotaciones = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            anotaciones[i, j] = f"{cm_norm[i, j]*100:.1f}%\n({cm[i, j]})"

    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    sns.heatmap(cm_norm, annot=anotaciones, fmt="", cmap="Blues", xticklabels=etiquetas, yticklabels=etiquetas, vmin=0, vmax=1, ax=ax)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Clasificación Real SBS")
    ax.set_title(titulo)
    fig.tight_layout()
    ruta_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_png, dpi=140)
    plt.close(fig)


def _graficar_comparativa_tipologias(df_tip: pd.DataFrame, ruta_png: Path) -> None:
    sub = df_tip[(df_tip["esquema"] == "expanding") & (df_tip["regimen"] == "fundamentales")]
    if sub.empty:
        sub = df_tip
    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    sns.barplot(data=sub, x="tipo_entidad", y="macro_f1", hue="modelo", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Tipología SBS")
    ax.set_ylabel("Macro-F1 (OOF)")
    ax.set_title("Desempeño Desagregado por Tipología Financiera")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.tight_layout()
    ruta_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_png, dpi=140)
    plt.close(fig)


def _graficar_evolucion_temporal(df_per: pd.DataFrame, ruta_png: Path) -> None:
    sub = df_per[(df_per["esquema"] == "expanding") & (df_per["regimen"] == "fundamentales")]
    if sub.empty:
        sub = df_per
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    sns.lineplot(data=sub, x="periodo_target", y="macro_f1", hue="modelo", marker="o", ax=ax)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Corte Semestral (periodo_target)")
    ax.set_ylabel("Macro-F1 Out-of-Time")
    ax.set_title("Estabilidad Temporal de Modelos (Expanding Window)")
    plt.xticks(rotation=35, ha="right")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.tight_layout()
    ruta_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_png, dpi=140)
    plt.close(fig)


def _graficar_feature_importance(imp_path: Path, ruta_png: Path) -> None:
    if not imp_path.exists():
        return
    df_imp = pd.read_csv(imp_path)
    if df_imp.empty:
        return
    sub = df_imp[(df_imp["esquema"] == "expanding") & (df_imp["modelo"].isin(["LightGBM", "XGBoost", "RandomForest"]))].copy()
    if "regimen" in sub.columns and (sub["regimen"] == "fundamentales").any():
        sub = sub[sub["regimen"] == "fundamentales"].copy()
    if sub.empty:
        sub = df_imp.copy()

    # Normalizar a suma 1.0 dentro de cada (modelo, metodo) antes de promediar escalas distintas
    totales = sub.groupby(["modelo", "metodo"])["importancia"].transform("sum")
    sub["imp_norm"] = np.where(totales > 0, sub["importancia"] / totales, 0.0)

    top = (
        sub.groupby("feature", as_index=False)["imp_norm"]
        .mean()
        .sort_values("imp_norm", ascending=False)
        .head(15)
    )
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    sns.barplot(data=top, y="feature", x="imp_norm", color="#2b6cb0", ax=ax)
    ax.set_xlabel("Importancia Media Normalizada")
    ax.set_ylabel("Variable")
    ax.set_title("Top 15 Variables Más Importantes (Árboles — Fundamentales)")
    fig.tight_layout()
    ruta_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_png, dpi=140)
    plt.close(fig)


def _graficar_expanding_vs_rolling(df_glob: pd.DataFrame, ruta_png: Path) -> None:
    """Genera gráfico comparativo de Macro-F1 entre Expanding Window y Rolling Window."""
    if not {"expanding", "rolling"}.issubset(set(df_glob["esquema"].unique())):
        return
    regimenes = [r for r in ("fundamentales", "completo") if r in set(df_glob["regimen"].unique())]
    if not regimenes:
        return

    fig, axes = plt.subplots(1, len(regimenes), figsize=(7.0 * len(regimenes), 5.6), sharey=True)
    if len(regimenes) == 1:
        axes = [axes]

    orden_modelos = [
        "LogReg_Multinomial",
        "LogReg_Ordinal_FH",
        "RandomForest",
        "LightGBM",
        "XGBoost",
        "MLP_Tabular",
        "LSTM_Secuencial",
        "Consenso_4Familias",
    ]
    titulos_reg = {"fundamentales": "Régimen A: Fundamentales", "completo": "Régimen B: Completo"}

    for ax, reg in zip(axes, regimenes):
        sub = df_glob[df_glob["regimen"] == reg].copy()
        orden_presente = [m for m in orden_modelos if m in set(sub["modelo"])]
        sns.barplot(
            data=sub,
            x="modelo",
            y="macro_f1",
            hue="esquema",
            order=orden_presente,
            hue_order=["expanding", "rolling"],
            palette={"expanding": "#2b6cb0", "rolling": "#dd6b20"},
            ax=ax,
        )
        for cont in ax.containers:
            ax.bar_label(cont, fmt="%.2f", fontsize=7.5, padding=2)
        ax.set_ylim(0, 1.08)
        ax.set_xlabel("Modelo")
        ax.set_ylabel("Macro-F1 (OOF)")
        ax.set_title(titulos_reg.get(reg, reg))
        ax.tick_params(axis="x", rotation=30)
        for lbl in ax.get_xticklabels():
            lbl.set_ha("right")
        ax.legend(title="Esquema", frameon=False)

    fig.suptitle(
        "Impacto del Cambio Estructural Post-COVID: Expanding Window vs. Rolling Window (10 semestres)",
        fontsize=12,
        y=1.01,
    )
    fig.tight_layout()
    ruta_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(ruta_png, dpi=140, bbox_inches="tight")
    plt.close(fig)


def _construir_oof_consenso(
    oofs_escenario: dict[str, pd.DataFrame],
    pesos: dict[str, float] = CONSENSO_PESOS,
) -> pd.DataFrame | None:
    """Combina por soft-voting ponderado las probabilidades OOF de las 4 familias."""
    if not all(slug in oofs_escenario for slug in pesos):
        return None

    clave_sort = ["fold", "periodo_target", "entity_id"]
    ordenados = {
        slug: oofs_escenario[slug].sort_values(clave_sort).reset_index(drop=True)
        for slug in pesos
    }
    base = ordenados[next(iter(pesos))]
    cols_proba = sorted([c for c in base.columns if c.startswith("proba_c")], key=lambda s: int(s.split("_c")[1]))
    n_clases = len(cols_proba)

    probs_ens = np.zeros((len(base), n_clases), dtype=np.float64)
    peso_total = sum(pesos.values())
    for slug, w in pesos.items():
        df_m = ordenados[slug]
        assert (df_m["entity_id"].to_numpy() == base["entity_id"].to_numpy()).all()
        assert (df_m["periodo_target"].to_numpy() == base["periodo_target"].to_numpy()).all()
        probs_ens += (float(w) / peso_total) * df_m[cols_proba].to_numpy(dtype=np.float64)

    probs_ens = np.clip(probs_ens, 0.0, None)
    sumas = probs_ens.sum(axis=1, keepdims=True)
    probs_ens = probs_ens / np.where(sumas > 0.0, sumas, 1.0)

    partes_fold: list[pd.DataFrame] = []
    for fold_id, grp in base.groupby("fold", sort=True):
        idx = grp.index.to_numpy()
        y_prev = grp["y_prev_model"].to_numpy(dtype=float) if "y_prev_model" in grp.columns else None
        partes_fold.append(
            construir_df_oof(
                int(fold_id),
                grp,
                grp["y_true"].to_numpy(dtype=int),
                probs_ens[idx],
                n_clases,
                y_prev,
            )
        )
    return pd.concat(partes_fold, ignore_index=True)


def _registrar_evaluacion_oof(
    df: pd.DataFrame,
    slug: str,
    esquema: str,
    regimen: str,
    etiquetas_map: dict[str, str],
    figures_dir: Path,
    filas_globales: list[dict[str, Any]],
    filas_tipologia: list[dict[str, Any]],
    filas_periodo: list[dict[str, Any]],
    matrices_json: dict[str, Any],
) -> None:
    """Calcula métricas globales, matriz de confusión, por tipología y por periodo de un OOF."""
    nombre_mod, familia = _FAMILIA_POR_SLUG.get(slug, (slug, "Otro"))
    cols_proba = sorted([c for c in df.columns if c.startswith("proba_c")], key=lambda s: int(s.split("_c")[1]))
    n_clases = len(cols_proba)
    probs = df[cols_proba].to_numpy(dtype=np.float64)
    y_prev = df["y_prev_model"].to_numpy(dtype=float) if "y_prev_model" in df.columns else None

    met_oof = calcular_metricas_bloque(
        df["y_true"].to_numpy(), df["y_pred"].to_numpy(), df["y_score_continuo"].to_numpy(), probs, y_prev
    )

    f1s_fold, bals_fold = [], []
    for _, grp_f in df.groupby("fold"):
        mf = calcular_metricas_bloque(
            grp_f["y_true"].to_numpy(),
            grp_f["y_pred"].to_numpy(),
            grp_f["y_score_continuo"].to_numpy(),
            grp_f[cols_proba].to_numpy(dtype=np.float64),
        )
        f1s_fold.append(mf["macro_f1"])
        bals_fold.append(mf["balanced_accuracy"])

    filas_globales.append({
        "modelo": nombre_mod,
        "familia": familia,
        "esquema": esquema,
        "regimen": regimen,
        **met_oof,
        "macro_f1_fold_mean": round(float(np.nanmean(f1s_fold)), 4),
        "macro_f1_fold_std": round(float(np.nanstd(f1s_fold)), 4),
        "balanced_acc_fold_mean": round(float(np.nanmean(bals_fold)), 4),
    })

    etiquetas = [etiquetas_map.get(str(c), f"C{c}") for c in range(n_clases)]
    cm = confusion_matrix(df["y_true"].to_numpy(), df["y_pred"].to_numpy(), labels=list(range(n_clases)))
    clave_cm = f"{nombre_mod}|{esquema}|{regimen}"
    matrices_json[clave_cm] = {"etiquetas": etiquetas, "matriz": cm.tolist()}
    if esquema == "expanding":
        _graficar_matriz_confusion(
            cm,
            etiquetas,
            f"Matriz de Confusión — {nombre_mod} ({esquema} / {regimen})",
            figures_dir / f"confusion_{slug}_{esquema}_{regimen}.png",
        )

    for tipo in TIPOLOGIAS_VALIDAS:
        sub_t = df[df["tipo_entidad"] == tipo]
        if sub_t.empty:
            continue
        mt = calcular_metricas_bloque(
            sub_t["y_true"].to_numpy(),
            sub_t["y_pred"].to_numpy(),
            sub_t["y_score_continuo"].to_numpy(),
            sub_t[cols_proba].to_numpy(dtype=np.float64),
            sub_t["y_prev_model"].to_numpy(dtype=float) if "y_prev_model" in sub_t.columns else None,
        )
        filas_tipologia.append({
            "modelo": nombre_mod,
            "familia": familia,
            "esquema": esquema,
            "regimen": regimen,
            "tipo_entidad": tipo,
            **mt,
        })

    for per, sub_p in df.groupby("periodo_target", sort=True):
        mp = calcular_metricas_bloque(
            sub_p["y_true"].to_numpy(),
            sub_p["y_pred"].to_numpy(),
            sub_p["y_score_continuo"].to_numpy(),
            sub_p[cols_proba].to_numpy(dtype=np.float64),
        )
        filas_periodo.append({
            "modelo": nombre_mod,
            "familia": familia,
            "esquema": esquema,
            "regimen": regimen,
            "periodo_target": str(per),
            **mp,
        })


def evaluar_todos_los_oof(
    oof_dir: Path = OOF_DIR,
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    mapeo_path: Path = MAPEO_CLASES_TARGET_PATH,
) -> dict[str, pd.DataFrame]:
    """Evalúa todos los archivos `oof_*.parquet` y exporta tablas JSON/CSV y gráficas PNG."""
    archivos_oof = sorted(oof_dir.glob("oof_*.parquet")) if oof_dir.exists() else []
    if not archivos_oof:
        raise FileNotFoundError(
            f"No se encontraron predicciones OOF en {oof_dir}. "
            "Ejecute primero `python -m src.models.train_all` con `panel_model.parquet` real."
        )

    etiquetas_map: dict[str, str] = {}
    if mapeo_path.exists():
        with open(mapeo_path, "r", encoding="utf-8") as fh:
            etiquetas_map = json.load(fh).get("etiquetas_nivel", {})

    filas_globales: list[dict[str, Any]] = []
    filas_tipologia: list[dict[str, Any]] = []
    filas_periodo: list[dict[str, Any]] = []
    matrices_json: dict[str, Any] = {}

    oofs_por_escenario: dict[tuple[str, str], dict[str, pd.DataFrame]] = {}
    for ruta in archivos_oof:
        m = _PATRON_OOF.match(ruta.name)
        if not m:
            continue
        slug, esquema, regimen = m.groups()
        if slug == "consenso_4familias":
            continue

        df = pd.read_parquet(ruta)
        oofs_por_escenario.setdefault((esquema, regimen), {})[slug] = df
        _registrar_evaluacion_oof(
            df, slug, esquema, regimen, etiquetas_map, figures_dir,
            filas_globales, filas_tipologia, filas_periodo, matrices_json,
        )

    for (esquema, regimen), oofs_esc in sorted(oofs_por_escenario.items()):
        df_cons = _construir_oof_consenso(oofs_esc, pesos=CONSENSO_PESOS)
        if df_cons is None:
            continue
        guardar_oof(df_cons, "Consenso_4Familias", esquema, regimen, oof_dir=oof_dir)
        _registrar_evaluacion_oof(
            df_cons, "consenso_4familias", esquema, regimen, etiquetas_map, figures_dir,
            filas_globales, filas_tipologia, filas_periodo, matrices_json,
        )

    df_glob = pd.DataFrame(filas_globales).sort_values(
        ["esquema", "regimen", "macro_f1"], ascending=[True, True, False]
    ).reset_index(drop=True)
    df_tip = pd.DataFrame(filas_tipologia).sort_values(
        ["esquema", "regimen", "tipo_entidad", "macro_f1"], ascending=[True, True, True, False]
    ).reset_index(drop=True)
    df_per = pd.DataFrame(filas_periodo).sort_values(
        ["esquema", "regimen", "modelo", "periodo_target"]
    ).reset_index(drop=True)

    reports_dir.mkdir(parents=True, exist_ok=True)
    df_glob.to_csv(reports_dir / "metricas_globales.csv", index=False, encoding="utf-8-sig")
    df_tip.to_csv(reports_dir / "metricas_por_tipologia.csv", index=False, encoding="utf-8-sig")
    df_per.to_csv(reports_dir / "metricas_por_periodo.csv", index=False, encoding="utf-8-sig")

    with open(reports_dir / "metricas_globales.json", "w", encoding="utf-8") as fh:
        json.dump(df_glob.replace({np.nan: None}).to_dict(orient="records"), fh, indent=2, ensure_ascii=False)
    with open(reports_dir / "matrices_confusion.json", "w", encoding="utf-8") as fh:
        json.dump(matrices_json, fh, indent=2, ensure_ascii=False)

    if not df_tip.empty:
        _graficar_comparativa_tipologias(df_tip, figures_dir / "comparativa_por_tipologia.png")
    if not df_per.empty:
        _graficar_evolucion_temporal(df_per, figures_dir / "evolucion_temporal_macro_f1.png")
    _graficar_expanding_vs_rolling(df_glob, figures_dir / "comparativa_expanding_vs_rolling.png")
    _graficar_feature_importance(reports_dir / "feature_importance.csv", figures_dir / "feature_importance_top15.png")

    logger.info("Evaluación completa guardada en %s y figuras en %s.", reports_dir, figures_dir)
    return {"globales": df_glob, "tipologia": df_tip, "periodo": df_per}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evalúa OOF de modelos y genera tablas/figuras de Fase 4.")
    parser.add_argument("--oof-dir", type=Path, default=OOF_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    try:
        res = evaluar_todos_los_oof(
            oof_dir=args.oof_dir,
            reports_dir=args.reports_dir,
            figures_dir=args.reports_dir / "figures",
        )
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    print("\n=== MÉTRICAS GLOBALES (OOF) ===")
    cols_show = [
        "modelo", "familia", "esquema", "regimen", "macro_f1",
        "balanced_accuracy", "roc_auc_macro_ovr", "pr_auc_macro",
        "cohen_kappa_quadratic", "mae_ordinal",
    ]
    print(res["globales"][cols_show].to_string(index=False))

    print("\n=== MÉTRICAS POR TIPOLOGÍA (EXPANDING / FUNDAMENTALES) ===")
    sub_t = res["tipologia"][
        (res["tipologia"]["esquema"] == "expanding") & (res["tipologia"]["regimen"] == "fundamentales")
    ]
    print(sub_t[["tipo_entidad", "modelo", "n", "macro_f1", "balanced_accuracy", "cohen_kappa_quadratic"]].to_string(index=False))

    imp_path = args.reports_dir / "feature_importance.csv"
    if imp_path.exists():
        df_imp = pd.read_csv(imp_path)
        sub_i = df_imp[(df_imp["esquema"] == "expanding") & (df_imp["modelo"].isin(["LightGBM", "XGBoost", "RandomForest"]))]
        if not sub_i.empty:
            print("\n=== TOP 10 VARIABLES MÁS IMPORTANTES (ÁRBOLES) ===")
            top10 = sub_i.groupby("feature", as_index=False)["importancia"].mean().sort_values("importancia", ascending=False).head(10)
            print(top10.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
