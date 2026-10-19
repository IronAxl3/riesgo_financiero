"""
app.py
Panel Amigable de Riesgo Financiero Peruano — Entidades con Cobertura FSD
Predicción con 4 Redes Neuronales (LSTM, GRU, CNN-1D, MLP) y Detección de Entidades Desaparecidas (> 2 meses sin reporte).
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from src.config import (
    BCRP_MACRO_PATH,
    CLASIFICACIONES_PATH,
    CLASES_LABELS,
    COLORES_CLASE,
    FEATURES,
    HISTORIA_PATH,
    METRICS_PATH,
    N_CLASES,
    RATIOS_PATH,
    SCALER_PATH,
)
from src.model import cargar_todos_los_modelos, predecir, predecir_consenso

st.set_page_config(
    page_title="Riesgo Financiero Perú (Entidades FSD)",
    page_icon="🏦",
    layout="wide",
)

# Blindaje contra el error React 'removeChild' causado por el traductor automático del navegador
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

_MESES_NOMBRE = {
    "01": "Enero", "02": "Febrero", "03": "Marzo", "04": "Abril",
    "05": "Mayo", "06": "Junio", "07": "Julio", "08": "Agosto",
    "09": "Septiembre", "10": "Octubre", "11": "Noviembre", "12": "Diciembre",
}

_DESCRIPCION_NIVEL = {
    "A+": ("Excelente (Riesgo Mínimo)", "La entidad tiene cuentas muy sólidas, bajísima morosidad y alta solvencia."),
    "A":  ("Muy Buena (Riesgo Muy Bajo)", "Entidad financiera saludable y con fuerte respaldo patrimonial."),
    "A-": ("Buena (Riesgo Bajo)", "Entidad solvente y estable, con indicadores dentro de rangos seguros."),
    "B+": ("Aceptable (Riesgo Moderado-Bajo)", "Opera con normalidad, aunque con morosidad o rentabilidad intermedias."),
    "B":  ("Regular (Riesgo Moderado)", "Requiere seguimiento preventivo en su cartera de créditos o ganancias."),
    "B-": ("Sensible (Riesgo Moderado-Alto)", "Presenta señales de desgaste financiero que deben vigilarse de cerca."),
    "C+": ("Delicada (Riesgo Alto)", "Morosidad elevada o caídas importantes en su rentabilidad."),
    "C":  ("Muy Delicada (Riesgo Muy Alto)", "Serio deterioro en sus indicadores financieros y pérdidas acumuladas."),
    "C-": ("Crítica (Riesgo Extremo)", "Fragilidad severa, insolvencia o en situación de intervención/salida del mercado."),
}

_NOMBRES_AMIGABLES_REDES = {
    "LSTM": ("Red LSTM", "Memoria de Corto y Largo Plazo"),
    "GRU": ("Red GRU", "Memoria Recurrente Ágil"),
    "CNN-1D": ("Red CNN-1D", "Detectora de Tendencias"),
    "MLP": ("Red MLP", "Perceptrón Multicapa"),
    "CONSENSO": ("Consenso IA (4 Redes)", "Promedio Inteligente de las 4 Redes"),
}


def formatear_fecha_legible(periodo_ym: str) -> str:
    """Convierte '2024-06' en 'Junio de 2024 (2024-06)'."""
    try:
        anio, mes = str(periodo_ym).split("-")
        nombre_mes = _MESES_NOMBRE.get(f"{int(mes):02d}", mes)
        return f"{nombre_mes} de {anio} ({periodo_ym})"
    except Exception:
        return str(periodo_ym)


# =============================================================================
# CARGA DE RECURSOS (CACHÉ)
# =============================================================================
@st.cache_resource(show_spinner="Cargando las 4 Redes Neuronales de Inteligencia Artificial...")
def cargar_modelos_y_scaler():
    if not SCALER_PATH.exists():
        st.error("Falta el archivo del escalador. Ejecuta 'python -m src.model' para entrenar las redes.")
        st.stop()
    try:
        modelos = cargar_todos_los_modelos()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    scaler = joblib.load(SCALER_PATH)
    return modelos, scaler


@st.cache_data(show_spinner="Cargando datos históricos de entidades cubiertas por el FSD...")
def cargar_datos_reales():
    df_hist = pd.read_parquet(HISTORIA_PATH)
    df_clases = pd.read_parquet(CLASIFICACIONES_PATH)
    df_ratios = pd.read_parquet(RATIOS_PATH)
    df_macro = pd.read_parquet(BCRP_MACRO_PATH)

    df_ratios["fecha_dt"] = pd.to_datetime(df_ratios["periodo"], format="%Y-%m", errors="coerce")
    df_ratios = df_ratios.sort_values(["empresa", "fecha_dt"]).reset_index(drop=True)

    metricas = {}
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metricas = json.load(f)

    return df_hist, df_clases, df_ratios, df_macro, metricas


# =============================================================================
# FUNCIONES DE PREDICCIÓN Y GRÁFICOS AMIGABLES
# =============================================================================
def predecir_con_todas_las_redes(
    modelos: dict[str, object], scaler, X_seq_raw: np.ndarray
) -> dict[str, dict[str, object]]:
    if X_seq_raw.ndim == 2:
        X_seq_raw = X_seq_raw[np.newaxis, ...]

    n, t, f = X_seq_raw.shape
    X_sc = scaler.transform(X_seq_raw.reshape(n * t, f)).reshape(n, t, f).astype(np.float32)

    resultados: dict[str, dict[str, object]] = {}
    for nombre_red, mod in modelos.items():
        sc, cl, pr = predecir(mod, X_sc)
        idx = int(cl[0])
        resultados[nombre_red] = {
            "score": float(sc[0]),
            "clase_idx": idx,
            "etiqueta": CLASES_LABELS[idx],
            "probs": pr[0],
            "confianza": float(pr[0][idx]),
        }

    sc_c, cl_c, pr_c = predecir_consenso(modelos, X_sc)
    idx_c = int(cl_c[0])
    resultados["CONSENSO"] = {
        "score": float(sc_c[0]),
        "clase_idx": idx_c,
        "etiqueta": CLASES_LABELS[idx_c],
        "probs": pr_c[0],
        "confianza": float(pr_c[0][idx_c]),
    }
    return resultados


def _gauge(score: float, titulo: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            title={"text": titulo, "font": {"size": 15, "color": "#f8f9fa"}},
            number={"font": {"size": 42}, "valueformat": ".2f"},
            gauge={
                "axis": {
                    "range": [1, 9],
                    "tickvals": [1, 3, 5, 7, 9],
                    "ticktext": ["1 (A+)", "3 (A-)", "5 (B)", "7 (C+)", "9 (C-)"],
                    "tickwidth": 1,
                    "tickcolor": "white",
                },
                "bar": {"color": "rgba(255,255,255,0.75)", "thickness": 0.18},
                "steps": [
                    {"range": [1, 3.5], "color": "#1a9850"},
                    {"range": [3.5, 6.5], "color": "#fdae61"},
                    {"range": [6.5, 9], "color": "#d73027"},
                ],
                "threshold": {
                    "line": {"color": "white", "width": 4},
                    "thickness": 0.82,
                    "value": score,
                },
            },
        )
    )
    fig.update_layout(
        height=260,
        margin=dict(t=45, b=15, l=25, r=25),
        paper_bgcolor="rgba(0,0,0,0)",
        font_color="white",
    )
    return fig


def _barras_prob(probs: np.ndarray, idx_pred: int) -> go.Figure:
    colores = [COLORES_CLASE[CLASES_LABELS[i]] if i == idx_pred else "#3d5a80" for i in range(N_CLASES)]
    fig = go.Figure(
        go.Bar(
            x=probs,
            y=CLASES_LABELS,
            orientation="h",
            marker_color=colores,
            text=[f"{p:.1%}" for p in probs],
            textposition="auto",
        )
    )
    fig.update_layout(
        xaxis=dict(range=[0, 1.05], showgrid=False, visible=False),
        yaxis=dict(autorange="reversed", title="Categoría"),
        height=290,
        margin=dict(t=10, b=10, l=35, r=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="white",
    )
    return fig


# =============================================================================
# CARGA DE DATOS Y BARRA LATERAL SENCILLA
# =============================================================================
modelos_g, scaler_g = cargar_modelos_y_scaler()
df_hist_g, df_clases_g, df_ratios_g, df_macro_g, metricas_g = cargar_datos_reales()

max_periodo_global = str(df_ratios_g["periodo"].max())
n_total_entidades = len(df_clases_g)
n_activas = int(df_clases_g["activa"].sum())
n_inactivas = int((~df_clases_g["activa"]).sum())

with st.sidebar:
    st.markdown('<div class="notranslate" translate="no">', unsafe_allow_html=True)
    st.title("🏦 Guía Rápida")
    st.caption(
        "Solo se incluyen entidades con **Cobertura del Fondo de Seguro de Depósitos (FSD)** "
        "(Bancos, Financieras, Cajas Municipales y Cajas Rurales)."
    )
    st.divider()

    c_s1, c_s2 = st.columns(2)
    c_s1.metric("Activas hoy", n_activas)
    c_s2.metric("Desaparecidas", n_inactivas)

    filtro_estado = st.radio(
        "📋 ¿Qué entidades deseas ver?",
        options=[
            f"Todas las entidades FSD ({n_total_entidades})",
            f"Solo Activas ({n_activas})",
            f"Solo Desaparecidas ({n_inactivas})",
        ],
        index=0,
    )

    st.divider()
    st.markdown("**🚦 ¿Cómo leer la calificación?**")
    st.markdown(
        """
        - 🟢 **A+ · A · A-** → **Sólida (Bajo Riesgo)**
        - 🟡 **B+ · B · B-** → **Regular (Riesgo Moderado)**
        - 🔴 **C+ · C · C-** → **Alerta (Alto Riesgo)**
        """
    )
    st.divider()
    st.caption(f"📅 Último corte oficial SBS: **{formatear_fecha_legible(max_periodo_global)}**")
    st.markdown("</div>", unsafe_allow_html=True)

# Filtrar catálogo según el botón elegido
if filtro_estado.startswith("Solo Activas"):
    df_catalogo_filtrado = df_clases_g[df_clases_g["activa"]].copy()
elif filtro_estado.startswith("Solo Desaparecidas"):
    df_catalogo_filtrado = df_clases_g[~df_clases_g["activa"]].copy()
else:
    df_catalogo_filtrado = df_clases_g.copy()

mapa_info_entidad = df_clases_g.set_index("empresa").to_dict(orient="index")
lista_empresas = df_catalogo_filtrado["empresa"].sort_values().tolist()

# Seleccionar por defecto una entidad conocida (ej. Banco de Crédito) si está en la lista
idx_default = lista_empresas.index("Banco de Crédito") if "Banco de Crédito" in lista_empresas else 0


def _formatear_opcion_empresa(emp: str) -> str:
    info = mapa_info_entidad.get(emp, {})
    tipo = info.get("tipo_entidad", "")
    if info.get("activa", True):
        return f"🟢 {emp}  —  ({tipo} · En operación)"
    return f"🔴 {emp}  —  ({tipo} · Desaparecida en {info.get('ultimo_periodo', 'N/D')})"


# =============================================================================
# ENCABEZADO Y SELECTOR DE ENTIDAD
# =============================================================================
st.markdown(
    """
    <div class="notranslate" translate="no">
        <h1 style="margin-bottom:0.1rem;">🏦 Monitor de Salud Financiera (Entidades con FSD)</h1>
        <p style="color:#adb5bd; font-size:1.02rem; margin-top:0;">
            Consulta de forma sencilla la solvencia de Bancos, Financieras y Cajas evaluada por <b>4 Redes Neuronales</b>,
            y verifica si alguna entidad dejó de operar.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

col_sel_emp, col_sel_red = st.columns([3, 1.4])
with col_sel_emp:
    entidad_sel = st.selectbox(
        "🔎 1. Elige el Banco, Financiera o Caja que quieres consultar:",
        options=lista_empresas,
        index=idx_default,
        format_func=_formatear_opcion_empresa,
        key="sel_entidad_fsd",
    )
with col_sel_red:
    red_principal = st.selectbox(
        "🧠 2. Modelo para el gráfico principal:",
        options=["CONSENSO", "LSTM", "GRU", "CNN-1D", "MLP"],
        format_func=lambda k: _NOMBRES_AMIGABLES_REDES[k][0],
        index=0,
        key="sel_red_fsd",
    )

info_ent = mapa_info_entidad[entidad_sel]
es_activa = bool(info_ent["activa"])
ultimo_periodo_ent = str(info_ent["ultimo_periodo"])
primer_periodo_ent = str(info_ent.get("primer_periodo", "N/D"))
meses_sin_reportar = int(info_ent["meses_inactivos"])
n_reportes_ent = int(info_ent.get("n_reportes", 0))
etiq_real = str(info_ent["clasificacion_raw"])
score_real = float(info_ent["score_continuo"])
tipo_entidad_sel = str(info_ent["tipo_entidad"])

# =============================================================================
# TARJETA DE ESTADO OPERATIVO (HTML ESTABLE — EVITA ERROR 'removeChild' DE REACT)
# =============================================================================
if not es_activa:
    banner_html = f"""
    <div class="notranslate" translate="no" style="background:rgba(215, 48, 39, 0.16); border-left: 6px solid #e63946; border-radius:10px; padding:16px 20px; margin: 10px 0 18px 0;">
        <div style="font-size:18px; font-weight:800; color:#ff6b6b; margin-bottom:6px;">
            🚨 ENTIDAD FINANCIERA DESAPARECIDA / FUERA DE OPERACIÓN
        </div>
        <div style="font-size:15px; color:#f1faee; line-height:1.5;">
            <b>{entidad_sel}</b> ({tipo_entidad_sel}) <b>dejó de existir o fue intervenida/absorbida</b>: lleva
            <b>{meses_sin_reportar} meses sin enviar reportes</b> a la SBS (superando el límite de 2 meses).<br>
            📅 <b>Fecha de su último reporte enviado:</b> <span style="background:#e63946; color:white; padding:2px 8px; border-radius:5px; font-weight:700;">{formatear_fecha_legible(ultimo_periodo_ent)}</span>
            &nbsp;|&nbsp; 🕰️ <b>Tiempo que operó:</b> {primer_periodo_ent} a {ultimo_periodo_ent} ({n_reportes_ent} meses).
        </div>
    </div>
    """
else:
    banner_html = f"""
    <div class="notranslate" translate="no" style="background:rgba(26, 152, 80, 0.15); border-left: 6px solid #2ecc71; border-radius:10px; padding:14px 20px; margin: 10px 0 18px 0;">
        <div style="font-size:17px; font-weight:800; color:#2ecc71; margin-bottom:4px;">
            ✅ ENTIDAD ACTIVA Y CUBIERTA POR EL FONDO DE SEGURO DE DEPÓSITOS (FSD)
        </div>
        <div style="font-size:14.5px; color:#f1faee; line-height:1.45;">
            <b>{entidad_sel}</b> ({tipo_entidad_sel}) opera con normalidad y envía sus reportes al día.
            &nbsp;|&nbsp; 📅 <b>Último reporte oficial:</b> <b>{formatear_fecha_legible(ultimo_periodo_ent)}</b> ({n_reportes_ent} meses de historial).
        </div>
    </div>
    """

st.markdown(banner_html, unsafe_allow_html=True)

# Obtener secuencia de los últimos 5 meses y predecir con las 4 redes neuronales
df_ent_hist = df_hist_g[df_hist_g["empresa"] == entidad_sel].sort_values("mes_idx")
df_ent_ratios = df_ratios_g[df_ratios_g["empresa"] == entidad_sel]

X_ent_raw = df_ent_hist[df_ent_hist["mes_idx"] <= 5][FEATURES].values.astype(np.float32)
preds_4_redes = predecir_con_todas_las_redes(modelos_g, scaler_g, X_ent_raw)

pred_activa = preds_4_redes[red_principal]
score_pred = float(pred_activa["score"])  # type: ignore[arg-type]
clase_pred = int(pred_activa["clase_idx"])  # type: ignore[arg-type]
etiq_pred = str(pred_activa["etiqueta"])
probs_pred = np.asarray(pred_activa["probs"], dtype=np.float32)

# Pestañas con nombres claros y amigables
tab_diag, tab_sim, tab_desap, tab_datos = st.tabs([
    "📊 1. Diagnóstico Fácil (4 Redes)",
    "🎛️ 2. Simulador: ¿Qué pasaría si...?",
    "🏛️ 3. Entidades Desaparecidas y Precisión IA",
    "📈 4. Historial Completo (SBS y BCRP)",
])

# =============================================================================
# PESTAÑA 1: DIAGNÓSTICO FÁCIL Y LAS 4 REDES NEURONALES
# =============================================================================
with tab_diag:
    resumen_titulo, resumen_explicacion = _DESCRIPCION_NIVEL.get(
        etiq_pred, ("Calificación Calculada", "")
    )
    color_principal = COLORES_CLASE.get(etiq_pred, "#457b9d")

    # Bloque de resumen en lenguaje sencillo para el usuario
    st.markdown(
        f"""
        <div class="notranslate" translate="no" style="background:rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.12); border-radius:12px; padding:18px 22px; margin-bottom:18px;">
            <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px;">
                <div>
                    <div style="font-size:13px; color:#adb5bd; text-transform:uppercase; letter-spacing:0.5px;">
                        Resultado de Salud Financiera ({_NOMBRES_AMIGABLES_REDES[red_principal][0]})
                    </div>
                    <div style="font-size:24px; font-weight:800; color:{color_principal}; margin-top:2px;">
                        Calificación {etiq_pred} — {resumen_titulo}
                    </div>
                    <div style="font-size:15px; color:#e9ecef; margin-top:4px;">
                        {resumen_explicacion}
                    </div>
                </div>
                <div style="text-align:right; min-width:160px;">
                    <div style="font-size:13px; color:#adb5bd;">Calificación Referencial SBS</div>
                    <div style="font-size:28px; font-weight:900; color:{COLORES_CLASE.get(etiq_real, '#fff')};">
                        {etiq_real} <span style="font-size:15px; color:#ccc; font-weight:400;">(Puntaje {score_real:.2f}/9)</span>
                    </div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 4 Indicadores principales explicados en palabras sencillas
    mes5_real = df_ent_hist[df_ent_hist["mes_idx"] == 5].iloc[0]
    st.markdown("##### 📌 Indicadores Financieros Clave (al último reporte)")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Morosidad de Clientes",
        f"{mes5_real['morosidad']:.2f}%",
        help="Porcentaje de préstamos atrasados. Menos de 5% es saludable; más de 10% es riesgoso.",
    )
    k2.metric(
        "Rentabilidad (ROE)",
        f"{mes5_real['roe'] * 100:.2f}%",
        help="Ganancia neta sobre el patrimonio de la entidad. Si es negativo, la entidad está perdiendo dinero.",
    )
    k3.metric(
        "Respaldo de Capital",
        f"{mes5_real['solvencia'] * 100:.2f}%",
        help="Qué porcentaje de todos sus activos está respaldado por capital propio.",
    )
    k4.metric(
        "Liquidez Disponible (Soles)",
        f"{mes5_real['liquidez_mn'] * 100:.1f}%",
        help="Dinero efectivo disponible frente a los depósitos del público en moneda nacional.",
    )

    st.divider()
    st.markdown("##### 🧠 ¿Qué dicen las 4 Redes Neuronales? (Comparación Simultánea)")
    st.caption(
        "El profesor solicitó evaluar con **4 redes neuronales distintas**. Aquí puedes ver la predicción de cada arquitectura para esta entidad:"
    )

    cols_redes = st.columns(5)
    orden_tarjetas = ["LSTM", "GRU", "CNN-1D", "MLP", "CONSENSO"]
    for col_ui, nombre_r in zip(cols_redes, orden_tarjetas):
        datos_r = preds_4_redes[nombre_r]
        etq_r = str(datos_r["etiqueta"])
        sc_r = float(datos_r["score"])  # type: ignore[arg-type]
        conf_r = float(datos_r["confianza"])  # type: ignore[arg-type]
        clr_r = COLORES_CLASE.get(etq_r, "#555")
        titulo_r, subtitulo_r = _NOMBRES_AMIGABLES_REDES[nombre_r]
        borde = "2px solid #ffffff" if nombre_r == red_principal else "1px solid rgba(255,255,255,0.16)"
        with col_ui:
            st.markdown(
                f'<div class="notranslate" translate="no" style="border:{borde}; border-radius:12px; padding:12px 10px; text-align:center; background:rgba(255,255,255,0.03);">'
                f'<div style="font-size:14px; color:#fff; font-weight:700;">{titulo_r}</div>'
                f'<div style="font-size:11px; color:#adb5bd; margin-bottom:4px;">{subtitulo_r}</div>'
                f'<div style="font-size:44px; font-weight:900; color:{clr_r}; line-height:1.1;">{etq_r}</div>'
                f'<div style="font-size:13px; color:#eee; margin-top:4px;">Puntaje: <b>{sc_r:.2f}</b> / 9</div>'
                f'<div style="font-size:12px; color:#adb5bd;">Certeza: <b>{conf_r:.0%}</b></div>'
                f"</div>",
                unsafe_allow_html=True,
            )

    st.divider()

    col_g, col_v = st.columns([1.1, 1.2])
    with col_g:
        st.markdown(f"##### 🧭 Termómetro de Riesgo ({_NOMBRES_AMIGABLES_REDES[red_principal][0]})")
        st.caption("Escala del **1.0 (Verde = Muy Segura)** al **9.0 (Rojo = Crítica)**")
        st.plotly_chart(
            _gauge(score_pred, f"Puntaje: {score_pred:.2f} ({etiq_pred})"),
            key="gauge_pred",
            width="stretch",
        )
    with col_v:
        st.markdown(f"##### 📊 Nivel de Seguridad de la Predicción ({_NOMBRES_AMIGABLES_REDES[red_principal][0]})")
        st.caption("Porcentaje de certeza que asigna la red neuronal a cada letra:")
        st.plotly_chart(
            _barras_prob(probs_pred, clase_pred),
            key="bar_pred",
            width="stretch",
        )

# =============================================================================
# PESTAÑA 2: SIMULADOR AMIGABLE ("¿QUÉ PASARÍA SI...?")
# =============================================================================
with tab_sim:
    st.markdown(f"### 🎛️ Simulador Interactivo: ¿Qué pasaría con **{entidad_sel}**?")
    st.caption(
        "Mueve los controles para simular una crisis (por ejemplo, si sube la morosidad o cae la economía) y observa cómo cambia la calificación en las 4 redes neuronales."
    )

    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("##### 🔴 1. Préstamos y Liquidez")
            v_mor = float(np.clip(mes5_real["morosidad"], 0.0, 60.0))
            morosidad = st.slider(
                "Morosidad de clientes (%)",
                0.0,
                max(35.0, round(v_mor * 1.8, 1)),
                v_mor,
                step=0.1,
                help="Si sube la morosidad, más clientes dejan de pagar sus créditos y el riesgo aumenta.",
            )

            v_lmn = float(np.clip(mes5_real["liquidez_mn"], 0.0, 5.0))
            liq_mn = st.slider(
                "Liquidez disponible en Soles",
                0.0,
                max(3.0, round(v_lmn * 1.5, 2)),
                v_lmn,
                step=0.01,
            )

        with c2:
            st.markdown("##### 🔵 2. Ganancias y Capital")
            v_sol = float(np.clip(mes5_real["solvencia"], -0.2, 1.0))
            solvencia = st.slider(
                "Respaldo de Capital propio",
                0.0,
                max(0.5, round(v_sol * 1.5, 3)),
                max(0.0, v_sol),
                step=0.005,
            )

            v_roe = float(np.clip(mes5_real["roe"], -1.0, 1.0))
            roe = st.slider(
                "Rentabilidad (ROE)",
                min(-0.6, round(v_roe * 1.5, 2)),
                max(0.6, round(v_roe * 1.5, 2)),
                v_roe,
                step=0.01,
            )

        with c3:
            st.markdown("##### 🟡 3. Economía del País (BCRP)")
            v_pbi = float(np.clip(mes5_real["pbi_real"], -15.0, 15.0))
            pbi = st.slider("Crecimiento del PBI (%)", -15.0, 15.0, v_pbi, step=0.1)

            v_inf = float(np.clip(mes5_real["inflacion_ipc"], 0.0, 15.0))
            inf = st.slider("Inflación Anual (%)", 0.0, 15.0, v_inf, step=0.1)

    X_4_meses = df_ent_hist[df_ent_hist["mes_idx"] <= 4][FEATURES].values.astype(np.float32)
    roa_sim = float(np.clip(roe * max(solvencia, 0.05), -0.5, 0.5))
    mes5_simulado = np.array(
        [[
            morosidad,
            liq_mn,
            float(mes5_real["liquidez_me"]),
            solvencia,
            roe,
            roa_sim,
            pbi,
            inf,
            float(mes5_real["tipo_cambio"]),
        ]],
        dtype=np.float32,
    )

    X_sim = np.concatenate([X_4_meses, mes5_simulado], axis=0)
    preds_sim_4 = predecir_con_todas_las_redes(modelos_g, scaler_g, X_sim)

    sc_sim = float(preds_sim_4[red_principal]["score"])  # type: ignore[arg-type]
    etiq_sim = str(preds_sim_4[red_principal]["etiqueta"])

    col_res_b, col_res_s = st.columns(2)
    with col_res_b:
        st.subheader(f"Situación Actual: {etiq_pred} (Puntaje {score_pred:.2f})")
        st.plotly_chart(
            _gauge(score_pred, "Situación Actual"),
            key="gauge_base_sim",
            width="stretch",
        )

    with col_res_s:
        st.subheader(f"Situación Simulada: {etiq_sim} (Puntaje {sc_sim:.2f})")
        st.plotly_chart(
            _gauge(sc_sim, "Situación Simulada"),
            key="gauge_simulado",
            width="stretch",
        )

    st.markdown("##### Comparación Antes vs. Después en las 4 Redes Neuronales")
    filas_sim = []
    for nombre_r in ["LSTM", "GRU", "CNN-1D", "MLP", "CONSENSO"]:
        b = preds_4_redes[nombre_r]
        s = preds_sim_4[nombre_r]
        d_sc = float(s["score"]) - float(b["score"])  # type: ignore[arg-type]
        filas_sim.append({
            "Modelo IA": _NOMBRES_AMIGABLES_REDES[nombre_r][0],
            "Calificación Actual": b["etiqueta"],
            "Puntaje Actual": round(float(b["score"]), 2),  # type: ignore[arg-type]
            "Calificación Simulada": s["etiqueta"],
            "Puntaje Simulado": round(float(s["score"]), 2),  # type: ignore[arg-type]
            "Cambio en Riesgo": "⬆️ Subió el riesgo" if d_sc > 0.15 else ("⬇️ Bajó el riesgo" if d_sc < -0.15 else "➡️ Sin cambio"),
        })
    st.dataframe(pd.DataFrame(filas_sim), width="stretch", hide_index=True)

# =============================================================================
# PESTAÑA 3: ENTIDADES DESAPARECIDAS Y PRECISIÓN DE LAS 4 REDES
# =============================================================================
with tab_desap:
    st.markdown("### 🚨 Entidades Financieras con FSD que Dejaron de Existir (> 2 meses sin reporte)")
    st.caption(
        f"Cuando una entidad financiera deja de enviar sus estados financieros a la SBS por más de **2 meses** "
        f"(respecto al corte `{max_periodo_global}`), el sistema la cataloga como **Desaparecida / Fuera de Operación** y muestra la fecha exacta de su último reporte."
    )

    df_desaparecidas = (
        df_clases_g[~df_clases_g["activa"]][
            [
                "empresa",
                "tipo_entidad",
                "ultimo_periodo",
                "meses_inactivos",
                "primer_periodo",
                "n_reportes",
                "clasificacion_raw",
                "score_continuo",
            ]
        ]
        .sort_values("ultimo_periodo", ascending=False)
        .copy()
    )
    df_desaparecidas["ultimo_periodo_legible"] = df_desaparecidas["ultimo_periodo"].apply(formatear_fecha_legible)

    df_mostrar_desap = df_desaparecidas[
        [
            "empresa",
            "tipo_entidad",
            "ultimo_periodo_legible",
            "meses_inactivos",
            "n_reportes",
            "clasificacion_raw",
            "score_continuo",
        ]
    ].rename(
        columns={
            "empresa": "Entidad Financiera Desaparecida",
            "tipo_entidad": "Tipo de Entidad",
            "ultimo_periodo_legible": "Fecha del Último Reporte",
            "meses_inactivos": "Meses sin Reportar",
            "n_reportes": "Meses que Operó",
            "clasificacion_raw": "Última Calificación",
            "score_continuo": "Último Puntaje (1-9)",
        }
    )
    st.dataframe(df_mostrar_desap, width="stretch", hide_index=True)

    st.divider()
    st.markdown("### 🏆 Exactitud de las 4 Redes Neuronales (Validación Sin Fuga de Datos)")
    st.caption(
        "Comparativa de las 4 arquitecturas evaluadas sobre entidades de prueba nunca vistas durante el entrenamiento:"
    )

    if metricas_g:
        filas_met = []
        for k, v in metricas_g.items():
            filas_met.append({
                "Red Neuronal": _NOMBRES_AMIGABLES_REDES.get(k, (k, ""))[0],
                "Especialidad": _NOMBRES_AMIGABLES_REDES.get(k, (k, ""))[1],
                "Exactitud Exacta (%)": round(float(v["accuracy"]) * 100, 2),
                "Exactitud ±1 Nivel (%)": round(float(v["accuracy_adyacente"]) * 100, 2),
                "Error Medio (MAE)": round(float(v["score_mae"]), 4),
                "F1-Score": round(float(v["f1_weighted"]), 4),
                "Parámetros": int(v["parametros"]),
            })
        df_met = pd.DataFrame(filas_met)
        st.dataframe(df_met, width="stretch", hide_index=True)

# =============================================================================
# PESTAÑA 4: HISTORIAL DE DATOS (SBS + BCRP)
# =============================================================================
with tab_datos:
    st.markdown(f"### 📈 Evolución Histórica de **{entidad_sel}** ({primer_periodo_ent} → {ultimo_periodo_ent})")

    if not df_ent_ratios.empty and "fecha_dt" in df_ent_ratios.columns:
        c_graf1, c_graf2 = st.columns(2)
        with c_graf1:
            fig_mor = px.line(
                df_ent_ratios,
                x="fecha_dt",
                y="morosidad",
                title="Histórico de Morosidad (%)",
                labels={"morosidad": "Morosidad (%)", "fecha_dt": "Año"},
            )
            fig_mor.update_traces(line_color="#e74c3c", line_width=2.5)
            fig_mor.update_layout(
                height=310,
                margin=dict(t=40, b=20, l=20, r=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="white",
            )
            st.plotly_chart(fig_mor, width="stretch", key="line_mor")

        with c_graf2:
            df_rent_plot = df_ent_ratios.copy()
            df_rent_plot["ROE (%)"] = df_rent_plot["roe"] * 100.0
            df_rent_plot["Capital (%)"] = df_rent_plot["solvencia"] * 100.0
            fig_rent = px.line(
                df_rent_plot,
                x="fecha_dt",
                y=["ROE (%)", "Capital (%)"],
                title="Histórico de Rentabilidad (ROE %) y Capital (%)",
                labels={"value": "Porcentaje (%)", "fecha_dt": "Año", "variable": "Indicador"},
                color_discrete_map={"ROE (%)": "#2ecc71", "Capital (%)": "#3498db"},
            )
            fig_rent.update_layout(
                height=310,
                margin=dict(t=40, b=20, l=20, r=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="white",
            )
            st.plotly_chart(fig_rent, width="stretch", key="line_rent")

    st.markdown("##### Tabla Mensual de Indicadores Financieros (Fuente: SBS)")
    cols_ocultar = [c for c in ["fecha_dt", "prima_fsd"] if c in df_ent_ratios.columns]
    st.dataframe(
        df_ent_ratios.drop(columns=cols_ocultar).sort_values("periodo", ascending=False),
        width="stretch",
        hide_index=True,
    )