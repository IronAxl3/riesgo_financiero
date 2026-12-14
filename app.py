"""
app.py
Monitor interactivo de Riesgo Financiero del Sistema Financiero Peruano (SBS + BCRP).
Conecta directamente con los artefactos reales del pipeline modular (4 familias,
validación temporal Expanding/Rolling y horizonte estricto h = 6 meses).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf

from src.config import (
    BCRP_MACRO_PATH,
    COLORES_CLASE,
    FEATURE_GROUPS_PATH,
    FINANCIALS_CLEAN_PATH,
    MAPEO_CLASES_TARGET_PATH,
    MODELS_DIR,
    PANEL_MODEL_PATH,
    REPORTS_DIR,
    TARGET_CLEAN_PATH,
    formatear_periodo,
)
from src.models.base import alinear_probabilidades

st.set_page_config(
    page_title="Monitor de Riesgo Financiero SBS",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <meta name="google" content="notranslate">
    <style>
        .notranslate { translate: no; }
        div[data-testid="stMetric"] {
            background-color: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.10);
            border-radius: 10px;
            padding: 10px 14px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

TIPOLOGIAS = ["Banco", "Financiera", "Caja Municipal", "Caja Rural"]

_MESES_NOMBRE = {
    "01": "Enero", "02": "Febrero", "03": "Marzo", "04": "Abril",
    "05": "Mayo", "06": "Junio", "07": "Julio", "08": "Agosto",
    "09": "Septiembre", "10": "Octubre", "11": "Noviembre", "12": "Diciembre",
}

_DESCRIPCION_NIVEL: dict[str, tuple[str, str]] = {
    "A+/A": ("Muy Sólida (Riesgo Mínimo)", "Entidad con alta solvencia patrimonial, baja morosidad y rentabilidad consistente."),
    "A-": ("Sólida (Riesgo Bajo)", "Respaldo financiero estable con indicadores dentro de márgenes prudenciales."),
    "B+": ("Aceptable (Riesgo Moderado-Bajo)", "Operación estable con exposición moderada en calidad de cartera o eficiencia."),
    "B": ("Regular (Riesgo Moderado)", "Requiere seguimiento preventivo en morosidad, márgenes o cobertura."),
    "B-": ("Sensible (Riesgo Moderado-Alto)", "Presenta señales de deterioro o presión en solvencia y generación de utilidades."),
    "C+/C/C-/D/E": ("Alerta (Riesgo Alto / Crítico)", "Vulnerabilidad financiera elevada, pérdida patrimonial o situación de intervención/salida."),
}

_NOMBRES_FAMILIAS = {
    "LogReg_Ordinal_FH": ("LogReg Ordinal", "Lineal/Estadístico (Umbrales Frank & Hall)"),
    "RandomForest": ("Random Forest", "Bosque Aleatorio Calibrado"),
    "LightGBM": ("LightGBM", "Gradient Boosting"),
    "MLP_Tabular": ("Red Neuronal MLP", "Perceptrón Multicapa (PCA + LayerNorm)"),
    "CONSENSO": ("Consenso Multi-Familia", "Ensamble Ponderado (4 Familias)"),
}

_CONSENSO_PESOS_SIM = {
    "LogReg_Ordinal_FH": 0.20,
    "RandomForest": 0.40,
    "LightGBM": 0.25,
    "MLP_Tabular": 0.15,
}


def formatear_fecha_legible(periodo_ym: str) -> str:
    """Convierte '2026-09' en 'Septiembre de 2026 (2026-09)'."""
    try:
        anio, mes = str(periodo_ym).split("-")
        nombre_mes = _MESES_NOMBRE.get(f"{int(mes):02d}", mes)
        return f"{nombre_mes} de {anio} ({periodo_ym})"
    except Exception:
        return str(periodo_ym)


def _gauge(score_0_5: float, titulo: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score_0_5,
            title={"text": titulo, "font": {"size": 15, "color": "#f8f9fa"}},
            number={"font": {"size": 40}, "valueformat": ".2f"},
            gauge={
                "axis": {
                    "range": [0, 5],
                    "tickvals": [0, 1, 2, 3, 4, 5],
                    "ticktext": ["0 (A+/A)", "1 (A-)", "2 (B+)", "3 (B)", "4 (B-)", "5 (C+/D/E)"],
                    "tickwidth": 1,
                    "tickcolor": "white",
                },
                "bar": {"color": "rgba(255,255,255,0.75)", "thickness": 0.18},
                "steps": [
                    {"range": [0, 1.5], "color": "#1a9850"},
                    {"range": [1.5, 3.5], "color": "#fdae61"},
                    {"range": [3.5, 5], "color": "#d73027"},
                ],
                "threshold": {
                    "line": {"color": "white", "width": 4},
                    "thickness": 0.82,
                    "value": score_0_5,
                },
            },
        )
    )
    fig.update_layout(
        height=265,
        margin=dict(t=45, b=15, l=25, r=25),
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="white",
    )
    return fig


def _barras_prob(probs: np.ndarray, idx_pred: int, etiquetas: list[str]) -> go.Figure:
    colores = [COLORES_CLASE.get(etiquetas[i], "#2b6cb0") if i == idx_pred else "#3d5a80" for i in range(len(etiquetas))]
    fig = go.Figure(
        go.Bar(
            x=probs,
            y=etiquetas,
            orientation="h",
            marker_color=colores,
            text=[f"{p:.1%}" for p in probs],
            textposition="auto",
        )
    )
    fig.update_layout(
        xaxis=dict(range=[0, 1.05], showgrid=False, visible=False),
        yaxis=dict(autorange="reversed", title="Nivel SBS"),
        height=290,
        margin=dict(t=10, b=10, l=35, r=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white",
    )
    return fig


@st.cache_data(show_spinner="Cargando series reales SBS, BCRP y métricas de evaluación...")
def cargar_datos_y_reportes() -> dict:
    with open(MAPEO_CLASES_TARGET_PATH, "r", encoding="utf-8") as fh:
        mapeo = json.load(fh)
    with open(FEATURE_GROUPS_PATH, "r", encoding="utf-8") as fh:
        feature_groups = json.load(fh)
    with open(REPORTS_DIR / "matrices_confusion.json", "r", encoding="utf-8") as fh:
        matrices = json.load(fh)

    target_clean = pd.read_parquet(TARGET_CLEAN_PATH)
    fin_clean = pd.read_parquet(FINANCIALS_CLEAN_PATH)
    macro = pd.read_parquet(BCRP_MACRO_PATH)
    panel = pd.read_parquet(PANEL_MODEL_PATH)

    metricas_glob = pd.read_csv(REPORTS_DIR / "metricas_globales.csv")
    metricas_tip = pd.read_csv(REPORTS_DIR / "metricas_por_tipologia.csv")
    metricas_per = pd.read_csv(REPORTS_DIR / "metricas_por_periodo.csv")
    feat_imp = pd.read_csv(REPORTS_DIR / "feature_importance.csv")

    return {
        "mapeo": mapeo,
        "feature_groups": feature_groups,
        "matrices": matrices,
        "target_clean": target_clean,
        "fin_clean": fin_clean,
        "macro": macro,
        "panel": panel,
        "metricas_glob": metricas_glob,
        "metricas_tip": metricas_tip,
        "metricas_per": metricas_per,
        "feat_imp": feat_imp,
    }


@st.cache_data(show_spinner=False)
def cargar_oof_modelo(slug: str, esquema: str, regimen: str) -> pd.DataFrame:
    ruta = REPORTS_DIR / "oof" / f"oof_{slug}_{esquema}_{regimen}.parquet"
    if not ruta.exists():
        return pd.DataFrame()
    return pd.read_parquet(ruta)


@st.cache_resource(show_spinner="Cargando las 4 familias de modelos entrenados...")
def cargar_modelos_produccion() -> dict:
    m_ord = joblib.load(MODELS_DIR / "modelo_linear_ordinal_fundamentales.joblib")
    m_rf = joblib.load(MODELS_DIR / "modelo_rf_fundamentales.joblib")
    m_lgb = joblib.load(MODELS_DIR / "modelo_lgbm_fundamentales.joblib")
    prep_mlp = joblib.load(MODELS_DIR / "prep_nn_mlp_fundamentales.joblib")
    m_mlp = tf.keras.models.load_model(MODELS_DIR / "modelo_nn_mlp_fundamentales.keras")
    return {
        "LogReg_Ordinal_FH": m_ord,
        "RandomForest": m_rf,
        "LightGBM": m_lgb,
        "MLP_Tabular": {"modelo": m_mlp, **prep_mlp},
    }


def predecir_simulador_4_familias(
    fila_df: pd.DataFrame,
    modelos: dict,
    feature_cols: list[str],
    etiquetas_nivel: dict[str, str],
) -> dict[str, dict]:
    X_raw = fila_df[feature_cols].to_numpy(dtype=np.float64)
    n_clases = len(etiquetas_nivel)
    escala = np.arange(n_clases, dtype=np.float64)
    resultados: dict[str, dict] = {}
    probs_consenso = np.zeros(n_clases, dtype=np.float64)

    for nombre in ["LogReg_Ordinal_FH", "RandomForest", "LightGBM"]:
        art = modelos[nombre]
        X_imp = art["imputer"].transform(X_raw)
        X_esc = art["scaler"].transform(X_imp)
        probs_raw = art["modelo"].predict_proba(X_esc)
        if nombre == "LightGBM":
            probs = alinear_probabilidades(probs_raw, art["clases_modelo"], n_clases)[0]
        else:
            probs = np.clip(np.asarray(probs_raw[0], dtype=np.float64), 0.0, 1.0)
            probs = probs / probs.sum()
        idx = int(np.argmax(probs))
        probs_consenso += _CONSENSO_PESOS_SIM[nombre] * probs
        resultados[nombre] = {
            "clase_idx": idx,
            "etiqueta": etiquetas_nivel[str(idx)],
            "score": float(probs @ escala),
            "confianza": float(probs[idx]),
            "probs": probs,
        }

    mlp_art = modelos["MLP_Tabular"]
    X_imp_nn = mlp_art["imputer"].transform(X_raw)
    X_esc_nn = mlp_art["scaler"].transform(X_imp_nn)
    if mlp_art.get("pca") is not None:
        X_esc_nn = mlp_art["pca"].transform(X_esc_nn).astype(np.float32)
    probs_nn = np.clip(np.asarray(mlp_art["modelo"](X_esc_nn, training=False).numpy()[0], dtype=np.float64), 0.0, 1.0)
    probs_nn = probs_nn / probs_nn.sum()
    idx_nn = int(np.argmax(probs_nn))
    probs_consenso += _CONSENSO_PESOS_SIM["MLP_Tabular"] * probs_nn
    resultados["MLP_Tabular"] = {
        "clase_idx": idx_nn,
        "etiqueta": etiquetas_nivel[str(idx_nn)],
        "score": float(probs_nn @ escala),
        "confianza": float(probs_nn[idx_nn]),
        "probs": probs_nn,
    }

    probs_consenso = probs_consenso / probs_consenso.sum()
    idx_c = int(np.argmax(probs_consenso))
    resultados["CONSENSO"] = {
        "clase_idx": idx_c,
        "etiqueta": etiquetas_nivel[str(idx_c)],
        "score": float(probs_consenso @ escala),
        "confianza": float(probs_consenso[idx_c]),
        "probs": probs_consenso,
    }
    return resultados


datos = cargar_datos_y_reportes()
mapeo = datos["mapeo"]
etiquetas_nivel: dict[str, str] = mapeo["etiquetas_nivel"]
etiquetas_lista: list[str] = [etiquetas_nivel[str(i)] for i in range(len(etiquetas_nivel))]
rating_a_nivel: dict[str, int] = mapeo["mapeo_rating_a_nivel"]

target_clean = datos["target_clean"]
fin_clean = datos["fin_clean"]
macro = datos["macro"]
panel = datos["panel"]
metricas_glob = datos["metricas_glob"]
metricas_tip = datos["metricas_tip"]
metricas_per = datos["metricas_per"]
feat_imp = datos["feat_imp"]

ultimo_corte_sbs = str(target_clean["periodo"].max())
ultimo_corte_fin = str(fin_clean["periodo"].max())
entidades_vigentes_2026 = set(target_clean[target_clean["periodo"] == ultimo_corte_sbs]["entity_id"].unique())

with st.sidebar:
    st.markdown('<div class="notranslate" translate="no">', unsafe_allow_html=True)
    st.title("🏦 Guía Rápida SBS")
    st.caption(
        "Cobertura oficial del **Sistema Financiero Peruano** en 4 tipologías: "
        "Bancos, Financieras, Cajas Municipales (CMAC) y Cajas Rurales (CRAC)."
    )
    st.divider()
    c_s1, c_s2 = st.columns(2)
    c_s1.metric("Cortes SBS", int(target_clean["periodo"].nunique()))
    c_s2.metric("Entidades Panel", int(panel["entity_id"].nunique()))
    c_s3, c_s4 = st.columns(2)
    c_s3.metric("Horizonte", "6 meses")
    c_s4.metric("Features", len(datos["feature_groups"]["FEATURES_FUNDAMENTALES"]))

    st.divider()
    st.markdown("**🚦 Escala Ordinal de Riesgo**")
    st.markdown(
        """
        - 🟢 **0 · A+/A y 1 · A-** → Sólida (Bajo Riesgo)
        - 🟡 **2 · B+ y 3 · B** → Moderada
        - 🟠 **4 · B-** → Sensible
        - 🔴 **5 · C+/C/C-/D/E** → Alerta / Crítica
        """
    )
    st.divider()
    st.caption(f"📅 Clasificaciones SBS: **{formatear_fecha_legible(ultimo_corte_sbs)}**")
    st.caption(f"📊 EE.FF. SBS (ESF/ER): **{formatear_fecha_legible(ultimo_corte_fin)}**")
    st.caption(f"📈 Macro BCRP: **{macro['periodo'].min()} → {macro['periodo'].max()}**")
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown(
    """
    <div class="notranslate" translate="no">
        <h1 style="margin-bottom:0.1rem;">🏦 Monitor de Riesgo Financiero (Sistema Financiero Peruano)</h1>
        <p style="color:#adb5bd; font-size:1.02rem; margin-top:0;">
            Predicción de clasificaciones oficiales de fortaleza financiera SBS a horizonte de 6 meses
            mediante 4 familias de modelos (Lineal/Ordinal, Random Forest, Gradient Boosting y Red Neuronal).
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tabs = st.tabs([
    "📊 1. Resumen y Datos Reales",
    "🛡️ 2. Metodología y Anti-Leakage",
    "🏆 3. Comparación de 4 Familias y Tipologías",
    "🔎 4. Diagnóstico por Entidad y Contraste SBS",
    "🎛️ 5. Simulador de Estrés Multi-Modelo",
])

with tabs[0]:
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Serie Clasificaciones SBS", f"{target_clean['periodo'].min()} → {ultimo_corte_sbs}")
    k2.metric("Registros Consolidados SBS", int(len(target_clean)))
    k3.metric("Observaciones Panel (h=6m)", int(len(panel)))
    k4.metric("Variables Fundamentales", len(datos["feature_groups"]["FEATURES_FUNDAMENTALES"]))

    st.divider()
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        tip_sel = st.multiselect("Filtrar por tipología SBS", TIPOLOGIAS, default=TIPOLOGIAS, key="tab1_tip")
    with col_f2:
        periodos_disp = sorted(target_clean["periodo"].unique().tolist(), reverse=True)
        per_sel = st.selectbox("Corte semestral SBS", periodos_disp, index=0, key="tab1_per")

    df_vista_tgt = target_clean[(target_clean["tipo_entidad"].isin(tip_sel)) & (target_clean["periodo"] == per_sel)]
    st.subheader(f"Clasificaciones Oficiales SBS — {formatear_fecha_legible(per_sel)}")
    st.dataframe(
        df_vista_tgt[["nombre_canonico", "tipo_entidad", "rating_conservador", "rating_mediana", "n_clasificadoras"]]
        .rename(columns={
            "nombre_canonico": "Entidad Financiera",
            "tipo_entidad": "Tipología",
            "rating_conservador": "Rating Conservador",
            "rating_mediana": "Rating Mediana",
            "n_clasificadoras": "N° Clasificadoras",
        })
        .sort_values(["Tipología", "Entidad Financiera"]),
        width="stretch",
        hide_index=True,
    )

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        dist_clases = (
            panel["target_model"]
            .value_counts()
            .sort_index()
            .rename(index=lambda k: f"Nivel {k}: {etiquetas_nivel[str(k)]}")
            .reset_index()
        )
        dist_clases.columns = ["Nivel SBS", "Observaciones"]
        fig_dist = px.bar(
            dist_clases,
            x="Nivel SBS",
            y="Observaciones",
            color="Nivel SBS",
            title="Distribución de Clases Reales en el Panel (target_model)",
        )
        fig_dist.update_layout(
            showlegend=False, height=340, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="white"
        )
        st.plotly_chart(fig_dist, width="stretch", key="tab1_dist_cls")

    with col_g2:
        dist_tip = panel.groupby("tipo_entidad")["entity_id"].count().reset_index(name="Observaciones")
        fig_tip = px.pie(
            dist_tip,
            names="tipo_entidad",
            values="Observaciones",
            hole=0.42,
            title="Cobertura por Tipología de Entidad",
        )
        fig_tip.update_layout(
            height=340, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="white"
        )
        st.plotly_chart(fig_tip, width="stretch", key="tab1_dist_tip")

    st.subheader(f"Ratios Financieros LTM Oficiales al Cierre {formatear_fecha_legible(ultimo_corte_fin)}")
    df_fin_ultimo = fin_clean[(fin_clean["periodo"] == ultimo_corte_fin) & (fin_clean["tipo_entidad"].isin(tip_sel))].copy()
    cols_ltm = [
        "nombre_canonico", "tipo_entidad", "morosidad", "cobertura_provisiones",
        "roe_ltm", "patrimonio_activo", "rcg_oficial", "liquidez_mn",
    ]
    st.dataframe(
        df_fin_ultimo[cols_ltm].round(2).sort_values(["tipo_entidad", "nombre_canonico"]),
        width="stretch",
        hide_index=True,
    )

with tabs[1]:
    st.subheader("Arquitectura Metodológica y Control Estricto Anti-Leakage")
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.info(
            "**1. Horizonte Real de Predicción (h = 6 meses)**\n\n"
            "Para predecir la clasificación oficial SBS publicada en `periodo_target = t` (marzo o septiembre), "
            "toda variable contable SBS, indicador macro BCRP y rating histórico proviene estrictamente de `fecha <= t - 6 meses`."
        )
        st.info(
            "**2. Corrección Contable YTD → LTM (12 meses móviles)**\n\n"
            "Las cuentas del Estado de Resultados se desacumulan mes a mes dentro de cada año calendario "
            "para construir flujos móviles de 12 meses (`roe_ltm`, `roa_ltm`, `eficiencia_operativa_ltm`), "
            "eliminando el diente de sierra entre enero y diciembre."
        )
    with col_m2:
        st.info(
            "**3. Regla Conservadora Multi-Clasificadora y Homologación**\n\n"
            "Cuando coexisten múltiples clasificadoras para una entidad en el mismo corte SBS, se toma la nota "
            "más conservadora (mayor riesgo ordinal). Las fusiones y cambios de razón social (Pichincha, GNB, Alfin, "
            "Compartamos, Santander Consumer, Oh!) se consolidan bajo un `entity_id` canónico."
        )
        st.info(
            "**4. Validación Temporal Estricta (Expanding & Rolling)**\n\n"
            "`SimpleImputer(median)`, `StandardScaler`, `PCA(0.95)`, `EarlyStopping` y `TemperatureScaling` se ajustan "
            "únicamente dentro del conjunto pasado de cada fold temporal."
        )

    col_v1, col_v2 = st.columns(2)
    with col_v1:
        df_mapeo = pd.DataFrame([
            {
                "Nivel Ordinal": int(k),
                "Categorías SBS": v,
                "Descripción": _DESCRIPCION_NIVEL.get(v, ("", ""))[0],
                "Observaciones Panel": int(mapeo["soporte_agrupado"].get(f"{k} ({v})", 0)),
            }
            for k, v in etiquetas_nivel.items()
        ])
        st.markdown("##### Mapeo Ordinal Oficial de Clases Objetivo")
        st.dataframe(df_mapeo, width="stretch", hide_index=True)

    with col_v2:
        df_comp_esq = metricas_glob[metricas_glob["regimen"] == "fundamentales"].copy()
        fig_esq = px.bar(
            df_comp_esq,
            x="modelo",
            y="macro_f1",
            color="esquema",
            barmode="group",
            title="Impacto del Cambio Estructural: Expanding vs. Rolling (Fundamentales)",
        )
        fig_esq.update_layout(
            height=330, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="white"
        )
        st.plotly_chart(fig_esq, width="stretch", key="tab2_exp_rol")

    bcp_serie = fin_clean[(fin_clean["entity_id"] == "BANCO_CREDITO") & (fin_clean["periodo"] >= "2022-01")].sort_values("periodo")
    if not bcp_serie.empty:
        fig_ltm = px.line(
            bcp_serie,
            x="periodo",
            y="roe_ltm",
            markers=True,
            title="Evidencia de Estabilidad Contable LTM — ROE LTM (%) de Banco de Crédito del Perú (2022–2025)",
        )
        fig_ltm.update_layout(
            height=290, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="white"
        )
        st.plotly_chart(fig_ltm, width="stretch", key="tab2_bcp_ltm")

with tabs[2]:
    st.subheader("Evaluación Out-of-Time de las 4 Familias de Modelos y Consenso")
    c_e1, c_e2 = st.columns(2)
    with c_e1:
        esquema_sel = st.selectbox("Esquema temporal", ["expanding", "rolling"], index=0, key="tab3_esq")
    with c_e2:
        regimenes_disp = sorted(metricas_glob[metricas_glob["esquema"] == esquema_sel]["regimen"].unique().tolist())
        regimen_sel = st.selectbox("Régimen de características", regimenes_disp, index=0, key="tab3_reg")

    df_m = metricas_glob[(metricas_glob["esquema"] == esquema_sel) & (metricas_glob["regimen"] == regimen_sel)].copy()
    cols_show = [
        "modelo", "familia", "macro_f1", "balanced_accuracy", "cohen_kappa_quadratic",
        "roc_auc_macro_ovr", "pr_auc_macro", "mae_ordinal", "downgrade_recall",
    ]
    cols_presentes = [c for c in cols_show if c in df_m.columns]
    st.dataframe(df_m[cols_presentes].sort_values("macro_f1", ascending=False), width="stretch", hide_index=True)

    col_c1, col_c2 = st.columns(2)
    with col_c1:
        df_t = metricas_tip[(metricas_tip["esquema"] == esquema_sel) & (metricas_tip["regimen"] == regimen_sel)]
        fig_tip_m = px.bar(
            df_t,
            x="tipo_entidad",
            y="macro_f1",
            color="modelo",
            barmode="group",
            title=f"Desempeño Desagregado por las 4 Tipologías ({esquema_sel} / {regimen_sel})",
        )
        fig_tip_m.update_layout(
            height=380, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="white"
        )
        st.plotly_chart(fig_tip_m, width="stretch", key="tab3_tip_bar")

    with col_c2:
        df_p = metricas_per[(metricas_per["esquema"] == esquema_sel) & (metricas_per["regimen"] == regimen_sel)]
        fig_per_m = px.line(
            df_p,
            x="periodo_target",
            y="macro_f1",
            color="modelo",
            markers=True,
            title=f"Evolución Semestral de Macro-F1 ({esquema_sel} / {regimen_sel})",
        )
        fig_per_m.update_layout(
            height=380, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="white"
        )
        st.plotly_chart(fig_per_m, width="stretch", key="tab3_per_line")

    col_cm, col_fi = st.columns(2)
    with col_cm:
        modelo_cm = st.selectbox("Matriz de Confusión OOF", df_m["modelo"].tolist(), index=0, key="tab3_cm")
        clave_cm = f"{modelo_cm}|{esquema_sel}|{regimen_sel}"
        if clave_cm in datos["matrices"]:
            bloque_cm = datos["matrices"][clave_cm]
            cm_arr = np.array(bloque_cm["matriz"])
            etqs = bloque_cm.get("etiquetas", etiquetas_lista)
            fig_cm = px.imshow(
                cm_arr,
                x=etqs,
                y=etqs,
                text_auto=True,
                color_continuous_scale="Blues",
                labels={"x": "Predicción", "y": "Real SBS"},
                title=f"Matriz de Confusión — {modelo_cm}",
            )
            fig_cm.update_layout(
                height=390, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="white"
            )
            st.plotly_chart(fig_cm, width="stretch", key="tab3_cm_plot")

    with col_fi:
        modelos_fi = [m for m in ["RandomForest", "LightGBM", "XGBoost", "LogReg_Ordinal_FH"] if m in set(feat_imp["modelo"])]
        mod_fi_sel = st.selectbox("Modelo para Importancia de Variables", modelos_fi, index=0, key="tab3_fi_mod")
        df_fi = feat_imp[(feat_imp["regimen"] == regimen_sel) & (feat_imp["modelo"] == mod_fi_sel)]
        if "metodo" in df_fi.columns and (df_fi["metodo"] == "gini_importance").any():
            df_fi = df_fi[df_fi["metodo"] == "gini_importance"]
        df_fi = df_fi.sort_values("importancia", ascending=False).head(15)
        fig_fi = px.bar(
            df_fi.iloc[::-1],
            x="importancia",
            y="feature",
            orientation="h",
            title=f"Top 15 Variables — {mod_fi_sel} ({regimen_sel})",
        )
        fig_fi.update_layout(
            height=390, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="white"
        )
        st.plotly_chart(fig_fi, width="stretch", key="tab3_fi_plot")

with tabs[3]:
    st.subheader("Diagnóstico Histórico por Entidad y Contraste Oficial SBS")
    c_d1, c_d2, c_d3 = st.columns([1.2, 2.0, 1.2])
    with c_d1:
        tip_ent = st.selectbox("Tipología", TIPOLOGIAS, index=0, key="tab4_tip")
    entidades_tip = sorted(target_clean[target_clean["tipo_entidad"] == tip_ent]["nombre_canonico"].unique().tolist())
    idx_bcp = next((i for i, n in enumerate(entidades_tip) if "Crédito" in n or "BCP" in n), 0)
    with c_d2:
        ent_sel = st.selectbox("Entidad Financiera", entidades_tip, index=idx_bcp, key="tab4_ent")
    with c_d3:
        reg_diag = st.selectbox("Régimen OOF", ["fundamentales", "completo"], index=0, key="tab4_reg")

    eid_sel = target_clean[target_clean["nombre_canonico"] == ent_sel]["entity_id"].iloc[0]
    hist_real = target_clean[target_clean["entity_id"] == eid_sel].sort_values("periodo").copy()
    hist_real["nivel_model"] = hist_real["rating_conservador"].map(rating_a_nivel)
    ult_reg = hist_real.iloc[-1]
    ult_per_ent = str(ult_reg["periodo"])
    vigente = eid_sel in entidades_vigentes_2026

    if vigente:
        st.markdown(
            f"""
            <div class="notranslate" translate="no" style="background:rgba(26, 152, 80, 0.15); border-left: 6px solid #2ecc71; border-radius:10px; padding:14px 20px; margin: 10px 0 16px 0;">
                <div style="font-size:17px; font-weight:800; color:#2ecc71;">✅ ENTIDAD VIGENTE EN ÚLTIMO CORTE OFICIAL SBS ({ultimo_corte_sbs})</div>
                <div style="font-size:14.5px; color:#f1faee; margin-top:4px;">
                    <b>{ent_sel}</b> ({tip_ent}) — Última clasificación conservadora: <b>{ult_reg['rating_conservador']}</b>
                    (Mediana: {ult_reg['rating_mediana']} | {int(ult_reg['n_clasificadoras'])} clasificadora(s)) | Cortes históricos: {len(hist_real)}.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="notranslate" translate="no" style="background:rgba(215, 48, 39, 0.16); border-left: 6px solid #e63946; border-radius:10px; padding:14px 20px; margin: 10px 0 16px 0;">
                <div style="font-size:17px; font-weight:800; color:#ff6b6b;">🚨 ENTIDAD SIN VIGENCIA EN {ultimo_corte_sbs} (FUSIÓN / SALIDA / LIQUIDACIÓN)</div>
                <div style="font-size:14.5px; color:#f1faee; margin-top:4px;">
                    <b>{ent_sel}</b> ({tip_ent}) registra su último corte clasificado en <b>{formatear_fecha_legible(ult_per_ent)}</b>
                    con nota conservadora <b>{ult_reg['rating_conservador']}</b> ({len(hist_real)} cortes históricos).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    fin_ent = fin_clean[fin_clean["entity_id"] == eid_sel].sort_values("periodo")
    if not fin_ent.empty:
        ult_f = fin_ent.iloc[-1]
        kf1, kf2, kf3, kf4 = st.columns(4)
        kf1.metric(f"Morosidad ({ult_f['periodo']})", f"{ult_f['morosidad']:.2f}%" if pd.notna(ult_f["morosidad"]) else "N/D")
        kf2.metric("ROE LTM", f"{ult_f['roe_ltm']:.2f}%" if pd.notna(ult_f["roe_ltm"]) else "N/D")
        kf3.metric("Patrimonio / Activo", f"{ult_f['patrimonio_activo'] * 100:.2f}%" if pd.notna(ult_f["patrimonio_activo"]) else "N/D")
        kf4.metric("Liquidez MN", f"{ult_f['liquidez_mn'] * 100:.1f}%" if pd.notna(ult_f["liquidez_mn"]) else "N/D")

    fig_hist = go.Figure()
    fig_hist.add_trace(go.Scatter(
        x=hist_real["periodo"],
        y=hist_real["nivel_model"],
        mode="lines+markers",
        name="Real SBS (Nivel Ordinal)",
        line={"width": 3.5, "color": "#f8fafc"},
        text=hist_real["rating_conservador"],
    ))

    for slug, nombre_m in [
        ("consenso_4familias", "Consenso 4 Familias (OOF)"),
        ("randomforest", "RandomForest (OOF)"),
        ("lightgbm", "LightGBM (OOF)"),
        ("logreg_ordinal_fh", "LogReg Ordinal (OOF)"),
        ("lstm_secuencial", "LSTM Secuencial (OOF)"),
    ]:
        df_oof = cargar_oof_modelo(slug, "expanding", reg_diag)
        if not df_oof.empty:
            sub_oof = df_oof[df_oof["entity_id"] == eid_sel].sort_values("periodo_target")
            if not sub_oof.empty:
                fig_hist.add_trace(go.Scatter(
                    x=sub_oof["periodo_target"],
                    y=sub_oof["y_score_continuo"],
                    mode="lines+markers",
                    name=nombre_m,
                ))

    fig_hist.update_layout(
        title=f"Trayectoria Histórica SBS ({hist_real['periodo'].min()} → {ult_per_ent}) vs. Predicciones Out-of-Time — {ent_sel}",
        xaxis_title="Periodo Semestral",
        yaxis_title="Nivel Ordinal (0 = A+/A, 5 = C+/C/C-/D/E)",
        height=390,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white",
    )
    st.plotly_chart(fig_hist, width="stretch", key="tab4_traj")

    col_h1, col_h2 = st.columns(2)
    with col_h1:
        if not fin_ent.empty:
            fig_mor_e = px.line(fin_ent, x="periodo", y="morosidad", title="Histórico Mensual de Morosidad (%)")
            fig_mor_e.update_layout(
                height=300, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="white"
            )
            st.plotly_chart(fig_mor_e, width="stretch", key="tab4_mor")
    with col_h2:
        st.markdown("##### Últimos Cortes Oficiales SBS")
        st.dataframe(
            hist_real[["periodo", "rating_conservador", "rating_mediana", "n_clasificadoras"]].tail(10).iloc[::-1],
            width="stretch",
            hide_index=True,
        )

with tabs[4]:
    st.subheader("Simulador de Estrés Financiero y Macroeconómico (4 Familias)")
    st.caption(
        "Perturba los indicadores clave del último vector real de la entidad seleccionada y observa "
        "simultáneamente la respuesta de las 4 familias de modelos."
    )

    entidades_sim = sorted(panel["nombre_canonico"].unique().tolist())
    idx_sim_def = next((i for i, n in enumerate(entidades_sim) if "Crédito" in n or "BCP" in n), 0)
    ent_sim = st.selectbox("Entidad financiera base", entidades_sim, index=idx_sim_def, key="tab5_ent")
    fila_base = panel[panel["nombre_canonico"] == ent_sim].sort_values("periodo_target").iloc[[-1]].copy()
    st.caption(
        f"Corte base de variables: `{fila_base['fecha_corte_features'].iloc[0]}` → "
        f"Horizonte objetivo: `{fila_base['periodo_target'].iloc[0]}` | "
        f"Nota real registrada: **{fila_base['rating_raw'].iloc[0]}**"
    )

    defaults_sim = {
        "sim_mor": float(np.clip(np.nan_to_num(fila_base["morosidad_lag0"].iloc[0], nan=4.5), 0.0, 35.0)),
        "sim_cob": float(np.clip(np.nan_to_num(fila_base["cobertura_provisiones_lag0"].iloc[0], nan=140.0), 20.0, 350.0)),
        "sim_liq": float(np.clip(np.nan_to_num(fila_base["liquidez_mn_lag0"].iloc[0], nan=0.25), 0.02, 1.20)),
        "sim_roe": float(np.clip(np.nan_to_num(fila_base["roe_ltm_lag0"].iloc[0], nan=12.0), -60.0, 45.0)),
        "sim_sol": float(np.clip(np.nan_to_num(fila_base["patrimonio_activo_lag0"].iloc[0], nan=0.13), 0.02, 0.45)),
        "sim_rcg": float(np.clip(np.nan_to_num(fila_base["rcg_oficial_lag0"].iloc[0], nan=15.0), 6.0, 45.0)),
        "sim_pbi": float(np.clip(np.nan_to_num(fila_base["pbi_real"].iloc[0], nan=3.0), -15.0, 15.0)),
        "sim_inf": float(np.clip(np.nan_to_num(fila_base["inflacion_ipc"].iloc[0], nan=2.5), 0.0, 12.0)),
        "sim_tc": float(np.clip(np.nan_to_num(fila_base["tipo_cambio"].iloc[0], nan=3.70), 2.50, 4.80)),
    }
    if st.session_state.get("sim_last_ent") != ent_sim:
        st.session_state["sim_last_ent"] = ent_sim
        for k_s, v_s in defaults_sim.items():
            st.session_state[k_s] = v_s

    with st.container(border=True):
        col_s1, col_s2, col_s3 = st.columns(3)
        with col_s1:
            st.markdown("##### 🔴 Calidad de Cartera y Liquidez")
            mor_val = st.slider("Morosidad (%)", 0.0, 35.0, step=0.25, key="sim_mor")
            cob_val = st.slider("Cobertura de Provisiones (%)", 20.0, 350.0, step=2.5, key="sim_cob")
            liq_val = st.slider("Liquidez MN (ratio)", 0.02, 1.20, step=0.01, key="sim_liq")
        with col_s2:
            st.markdown("##### 🔵 Solvencia y Rentabilidad")
            roe_val = st.slider("ROE LTM (%)", -60.0, 45.0, step=0.5, key="sim_roe")
            sol_val = st.slider("Patrimonio / Activo (ratio)", 0.02, 0.45, step=0.005, key="sim_sol")
            rcg_val = st.slider("Ratio Capital Global SBS (%)", 6.0, 45.0, step=0.25, key="sim_rcg")
        with col_s3:
            st.markdown("##### 🟡 Entorno Macro BCRP")
            pbi_val = st.slider("PBI Real (var. % 12m)", -15.0, 15.0, step=0.25, key="sim_pbi")
            inf_val = st.slider("Inflación IPC (%)", 0.0, 12.0, step=0.1, key="sim_inf")
            tc_val = st.slider("Tipo de Cambio (S/ por US$)", 2.50, 4.80, step=0.02, key="sim_tc")

    fila_sim = fila_base.copy()
    fila_sim["morosidad_lag0"] = mor_val
    fila_sim["cobertura_provisiones_lag0"] = cob_val
    fila_sim["liquidez_mn_lag0"] = liq_val
    fila_sim["roe_ltm_lag0"] = roe_val
    fila_sim["patrimonio_activo_lag0"] = sol_val
    fila_sim["rcg_oficial_lag0"] = rcg_val
    fila_sim["pbi_real"] = pbi_val
    fila_sim["inflacion_ipc"] = inf_val
    fila_sim["tipo_cambio"] = tc_val

    modelos_prod = cargar_modelos_produccion()
    feat_cols_fund = datos["feature_groups"]["FEATURES_FUNDAMENTALES"]
    preds_base = predecir_simulador_4_familias(fila_base, modelos_prod, feat_cols_fund, etiquetas_nivel)
    preds_sim = predecir_simulador_4_familias(fila_sim, modelos_prod, feat_cols_fund, etiquetas_nivel)

    st.markdown("##### 🧠 Respuesta Simultánea de las 4 Familias y Consenso")
    cols_cards = st.columns(5)
    orden_cards = ["LogReg_Ordinal_FH", "RandomForest", "LightGBM", "MLP_Tabular", "CONSENSO"]
    for col_c, key_m in zip(cols_cards, orden_cards):
        d_m = preds_sim[key_m]
        etq_m = str(d_m["etiqueta"])
        clr_m = COLORES_CLASE.get(etq_m, "#3b82f6")
        tit_m, sub_m = _NOMBRES_FAMILIAS[key_m]
        borde = "2px solid #ffffff" if key_m == "CONSENSO" else "1px solid rgba(255,255,255,0.16)"
        with col_c:
            st.markdown(
                f'<div class="notranslate" translate="no" style="border:{borde}; border-radius:12px; padding:12px 10px; text-align:center; background:rgba(255,255,255,0.03);">'
                f'<div style="font-size:14px; color:#fff; font-weight:700;">{tit_m}</div>'
                f'<div style="font-size:11px; color:#adb5bd; margin-bottom:4px;">{sub_m}</div>'
                f'<div style="font-size:32px; font-weight:900; color:{clr_m}; line-height:1.15;">{etq_m}</div>'
                f'<div style="font-size:13px; color:#eee; margin-top:4px;">Puntaje: <b>{d_m["score"]:.2f}</b> / 5</div>'
                f'<div style="font-size:12px; color:#adb5bd;">Certeza: <b>{d_m["confianza"]:.0%}</b></div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    c_r1, c_r2, c_r3 = st.columns([1, 1, 1.3])
    with c_r1:
        st.plotly_chart(
            _gauge(preds_base["CONSENSO"]["score"], f"Base: {preds_base['CONSENSO']['etiqueta']}"),
            key="tab5_gauge_base",
            width="stretch",
        )
    with c_r2:
        st.plotly_chart(
            _gauge(preds_sim["CONSENSO"]["score"], f"Simulado: {preds_sim['CONSENSO']['etiqueta']}"),
            key="tab5_gauge_sim",
            width="stretch",
        )
    with c_r3:
        st.plotly_chart(
            _barras_prob(preds_sim["CONSENSO"]["probs"], preds_sim["CONSENSO"]["clase_idx"], etiquetas_lista),
            key="tab5_probs_sim",
            width="stretch",
        )

    filas_comp = []
    for key_m in orden_cards:
        b = preds_base[key_m]
        s = preds_sim[key_m]
        delta = float(s["score"]) - float(b["score"])
        filas_comp.append({
            "Modelo": _NOMBRES_FAMILIAS[key_m][0],
            "Familia": _NOMBRES_FAMILIAS[key_m][1],
            "Nivel Base": b["etiqueta"],
            "Score Base": round(float(b["score"]), 2),
            "Nivel Simulado": s["etiqueta"],
            "Score Simulado": round(float(s["score"]), 2),
            "Variación": "⬆️ Mayor Riesgo" if delta > 0.15 else ("⬇️ Menor Riesgo" if delta < -0.15 else "➡️ Estable"),
        })
    st.dataframe(pd.DataFrame(filas_comp), width="stretch", hide_index=True)
