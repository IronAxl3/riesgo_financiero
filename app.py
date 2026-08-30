"""
app.py -- Panel de Riesgo Financiero Peruano (v2 -- LSTM + Series de Tiempo)

Tabs:
    1. Datos       -- Extraccion BCRP/SBS (todas las entidades) + dataset historico
    2. Metodologia -- Arquitectura LSTM, ventanas temporales, matriz de confusion
    3. Prediccion  -- Dashboard por entidad: score continuo + clasificacion + comparacion SBS
    4. Simulador   -- Estres en mes 5 -> proyeccion de mes 6 con LSTM
"""

import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# -- Rutas --------------------------------------------------------------------
ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")
logger = logging.getLogger("app")

# -- Streamlit config ---------------------------------------------------------
st.set_page_config(
    page_title="Riesgo Financiero Peru - LSTM",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# -- Importaciones del proyecto -----------------------------------------------
from src.model import (
    CLASES_LABELS, MODEL_PATH, N_CLASES,
    cargar_modelo, entrenar_modelo,
    matriz_confusion_historica, obtener_etiqueta, predecir,
)
from src.preprocessing import (
    FEATURES, FEATURES_MACRO, FEATURES_MICRO,
    N_FEATURES, N_TIMESTEPS, HISTORIA_PATH, SCALER_PATH,
    consolidar_y_construir_ventanas, escalar_secuencias,
    escalar_secuencia_una, construir_secuencia_simulada,
    obtener_historia_entidad,
)

# -- Paleta visual ------------------------------------------------------------
COLORES_CLASE: dict[str, str] = {
    "A+": "#1a9850", "A": "#66bd63", "A-": "#a6d96a",
    "B+": "#fdae61", "B": "#f46d43", "B-": "#d73027",
    "C+": "#a50026", "C": "#7a0026", "C-": "#4d0020",
}

# -- Funciones cacheadas ------------------------------------------------------

@st.cache_data(show_spinner="Extrayendo datos BCRP + SBS (todas las entidades)...")
def _cargar_datos_y_ventanas(version: int = 0):
    """
    Construye ventanas temporales completas. El argumento version
    invalida la cache cuando el usuario fuerza una re-extraccion.
    """
    return consolidar_y_construir_ventanas(forzar=(version > 0))


@st.cache_resource(show_spinner="Entrenando LSTM multi-task...")
def _entrenar(n_muestras: int):
    """Entrena el modelo y retorna los arrays escalados junto con las metricas."""
    X, y_cont, y_cls, entidades, df_hist = consolidar_y_construir_ventanas(forzar=False)
    X_sc = escalar_secuencias(X, entrenar=True)
    modelo, _, metricas = entrenar_modelo(X_sc, y_cont, y_cls, epochs=120)
    return modelo, X_sc, y_cont, y_cls, entidades, df_hist, metricas


@st.cache_resource(show_spinner="Cargando modelo LSTM...")
def _cargar():
    """Carga el modelo serializado desde disco."""
    return cargar_modelo()


# -- Helpers de visualizacion -------------------------------------------------

def _gauge(score: float, titulo: str = "Score de Riesgo") -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        title={"text": titulo, "font": {"size": 15}},
        number={"font": {"size": 40}, "valueformat": ".2f"},
        gauge={
            "axis": {"range": [1, 9], "tickwidth": 1},
            "bar": {"color": "#2c3e50", "thickness": 0.25},
            "steps": [
                {"range": [1, 3], "color": "#2ecc71"},
                {"range": [3, 6], "color": "#f39c12"},
                {"range": [6, 9], "color": "#e74c3c"},
            ],
            "threshold": {
                "line": {"color": "black", "width": 4},
                "thickness": 0.75,
                "value": score,
            },
        },
    ))
    fig.update_layout(height=270, margin=dict(t=50, b=10, l=20, r=20))
    return fig


def _letra_grande(etiqueta: str, subtitulo: str = "Clasificacion predicha") -> None:
    color = COLORES_CLASE.get(etiqueta, "#666")
    st.markdown(
        f"""
        <div style="text-align:center;padding:16px;">
            <span style="font-size:88px;font-weight:bold;color:{color};">{etiqueta}</span>
            <br/><span style="font-size:13px;color:#888;">{subtitulo}</span>
        </div>""",
        unsafe_allow_html=True,
    )


def _barras_prob(probs: np.ndarray, idx_pred: int) -> go.Figure:
    colores = ["#e74c3c" if i == idx_pred else "#3498db" for i in range(N_CLASES)]
    fig = go.Figure(go.Bar(
        x=probs, y=CLASES_LABELS, orientation="h",
        marker_color=colores,
        text=[f"{p:.1%}" for p in probs],
        textposition="auto",
    ))
    fig.update_layout(
        title="Probabilidades por clase",
        xaxis=dict(range=[0, 1]),
        xaxis_title="Probabilidad",
        yaxis_title="Categoria",
        height=310,
        margin=dict(t=44, b=30, l=50, r=20),
    )
    return fig


def _heatmap_cm(cm: np.ndarray) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=cm, x=CLASES_LABELS, y=CLASES_LABELS,
        colorscale="Blues",
        text=cm, texttemplate="%{text}",
        showscale=True,
    ))
    fig.update_layout(
        title="Matriz de Confusion -- Dataset historico",
        xaxis_title="Prediccion",
        yaxis_title="Real",
        height=440,
        margin=dict(t=60, b=60, l=60, r=30),
    )
    return fig


def _serie_temporal_feature(df_hist: pd.DataFrame, feature: str) -> go.Figure:
    fig = go.Figure()
    for empresa in df_hist["empresa"].unique():
        d = df_hist[df_hist["empresa"] == empresa].sort_values("mes_idx")
        fig.add_trace(go.Scatter(
            x=d["mes_idx"], y=d[feature],
            mode="lines", name=empresa, opacity=0.6,
        ))
    fig.update_layout(
        title=f"Evolucion de {feature} por entidad (6 meses)",
        xaxis_title="Mes (1 = mas antiguo, 6 = septiembre)",
        yaxis_title=feature,
        height=320,
        margin=dict(t=50, b=40, l=50, r=20),
        showlegend=False,
    )
    return fig


# -- Estado de sesion ---------------------------------------------------------
if "version_datos" not in st.session_state:
    st.session_state.version_datos = 0
if "modelo_listo" not in st.session_state:
    st.session_state.modelo_listo = MODEL_PATH.exists()

# -- Barra lateral ------------------------------------------------------------
with st.sidebar:
    st.title("Riesgo Financiero")
    st.caption("Sistema Financiero Peruano -- LSTM")
    st.divider()

    st.subheader("Arquitectura")
    st.code(
        "Input(5 pasos, 9 features)\n"
        "-> LSTM(64, return_sequences=True)\n"
        "-> Dropout(0.3)\n"
        "-> LSTM(32)\n"
        "-> Dropout(0.2)\n"
        "-> Dense(16, relu)\n"
        "   |- Dense(1, linear)   [score]\n"
        "   +- Dense(9, softmax)  [clase]",
        language=None,
    )

    st.divider()
    st.subheader("Escala de riesgo")
    for label, color in COLORES_CLASE.items():
        st.markdown(
            f'<span style="color:{color};font-weight:bold;">|</span> {label}',
            unsafe_allow_html=True,
        )
    st.divider()
    st.caption(
        "Fuentes: BCRP, SBS.\n"
        "Entidades: Bancos, CMAC, CRAC, Financieras, Seguros."
    )

# -- Tabs ---------------------------------------------------------------------
tab_datos, tab_metod, tab_pred, tab_sim = st.tabs([
    "Datos",
    "Metodologia",
    "Prediccion",
    "Simulador",
])


# =============================================================================
# TAB 1 -- DATOS
# =============================================================================
with tab_datos:
    st.header("Extraccion y dataset historico (6 meses)")
    st.markdown(
        "Extrae datos de **todas** las entidades supervisadas por la SBS "
        "(Bancos, Cajas Municipales, Cajas Rurales, Financieras y Seguros) "
        "combinados con variables macro del BCRP, organizados en "
        "**ventanas de 6 periodos mensuales**."
    )

    col_btn1, col_btn2, _ = st.columns([1, 1, 3])
    with col_btn1:
        if st.button("Actualizar datos", type="primary"):
            for p in [
                Path("data/processed/sbs_ratios.parquet"),
                Path("data/processed/sbs_clasificaciones.parquet"),
                Path("data/processed/dataset_lstm.parquet"),
                Path("data/processed/historia_entidades.parquet"),
                Path("data/processed/X.npy"),
                Path("data/processed/y_cont.npy"),
                Path("data/processed/y_cls.npy"),
                Path("data/processed/entidades.csv"),
            ]:
                p.unlink(missing_ok=True)
            _cargar_datos_y_ventanas.clear()
            st.session_state.version_datos += 1
            st.rerun()

    try:
        resultado = _cargar_datos_y_ventanas(st.session_state.version_datos)
        X_raw, y_cont_raw, y_cls_raw, entidades_raw, df_hist_raw = resultado
    except Exception as exc:
        st.error(f"Error al cargar datos: {exc}")
        st.stop()

    # Metricas
    st.subheader("Resumen del dataset")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Entidades totales", len(entidades_raw))
    m2.metric("Pasos de tiempo (X)", f"{N_TIMESTEPS} meses")
    m3.metric("Features por paso", N_FEATURES)
    m4.metric("Forma del tensor", f"({N_TIMESTEPS}, {N_FEATURES})")
    m5.metric("Clases objetivo (y)", "9  [A+ ... C-]")

    st.divider()

    # Historial por tipo de entidad
    st.subheader("Historial mensual por entidad")
    tipos_disp = (
        sorted(df_hist_raw["tipo_entidad"].unique().tolist())
        if "tipo_entidad" in df_hist_raw.columns else []
    )
    tipo_sel = st.selectbox("Filtrar por tipo:", ["Todos"] + tipos_disp)

    df_display = df_hist_raw.copy()
    if tipo_sel != "Todos" and "tipo_entidad" in df_display.columns:
        df_display = df_display[df_display["tipo_entidad"] == tipo_sel]

    st.dataframe(
        df_display.style.format(
            {f: "{:.2f}" for f in FEATURES if f in df_display.columns}
        ),
        use_container_width=True,
        height=380,
    )

    # Distribucion de clasificaciones objetivo (mes 6)
    st.subheader("Distribucion de clasificaciones SBS -- mes 6 (septiembre)")
    cont_cls = (
        pd.Series([CLASES_LABELS[c] for c in y_cls_raw], name="Clasificacion")
        .value_counts()
        .reindex(CLASES_LABELS, fill_value=0)
    )
    fig_dist = go.Figure(go.Bar(
        x=cont_cls.index, y=cont_cls.values,
        marker_color=[COLORES_CLASE.get(c, "#888") for c in cont_cls.index],
        text=cont_cls.values, textposition="auto",
    ))
    fig_dist.update_layout(
        xaxis_title="Clasificacion SBS (mes 6)",
        yaxis_title="N. de entidades",
        height=280,
        margin=dict(t=20, b=40, l=40, r=20),
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    st.divider()

    # Serie temporal de un indicador
    st.subheader("Evolucion temporal de un indicador")
    feat_vis = st.selectbox("Indicador:", FEATURES, index=0, key="feat_vis_datos")
    st.plotly_chart(_serie_temporal_feature(df_hist_raw, feat_vis), use_container_width=True)

    st.divider()

    # Entrenamiento
    st.subheader("Entrenamiento de la LSTM")
    if st.button("Entrenar LSTM", type="secondary"):
        with st.spinner("Entrenando red LSTM... (puede tardar 2 minutos)"):
            try:
                _entrenar.clear()
                modelo_tr, X_sc_tr, yc_tr, yk_tr, ents_tr, _, met_tr = (
                    _entrenar(len(entidades_raw))
                )
                st.session_state.modelo_listo = True
                c1, c2, c3 = st.columns(3)
                c1.metric("MAE Score", f"{met_tr.get('score_mae', 0):.4f}")
                c2.metric("Accuracy Clase", f"{met_tr.get('clase_accuracy', 0):.2%}")
                c3.metric("Estado", "Modelo guardado")
            except Exception as exc:
                st.error(f"Error en entrenamiento: {exc}")
    elif MODEL_PATH.exists():
        st.success(f"Modelo LSTM disponible: {MODEL_PATH}")


# =============================================================================
# TAB 2 -- METODOLOGIA
# =============================================================================
with tab_metod:
    st.header("Metodologia: LSTM y ventanas temporales")

    col_a, col_b = st.columns([3, 2])

    with col_a:
        st.subheader("Arquitectura LSTM multi-task")
        st.markdown("""
        La red procesa **secuencias de 5 meses** por entidad para predecir
        la clasificacion del **mes 6 (septiembre)**:

        ```
        Input(5 pasos de tiempo x 9 features)
              |
        LSTM(64 unidades, return_sequences=True)
        Dropout(30%)
              |
        LSTM(32 unidades)
        Dropout(20%)
              |
        Dense(16, ReLU)
              |
        +-----+-----+
        |           |
        Dense(1)   Dense(9, softmax)
        [score]    [clase A+ ... C-]
        ```

        | Parametro | Valor |
        |---|---|
        | Optimizador | Adam (lr=1e-3) |
        | Perdida score | MSE (peso 0.4) |
        | Perdida clase | Sparse CE (peso 0.6) |
        | Epochs maximos | 120 + Early Stopping |
        | Regularizacion | Dropout 0.3 / 0.2 |
        """)

    with col_b:
        st.subheader("Diseno de ventanas temporales")
        st.markdown("""
        Para cada entidad se construye una secuencia de 6 meses:

        | Mes | Rol |
        |---|---|
        | t-5 | Entrada X[:,0,:] |
        | t-4 | Entrada X[:,1,:] |
        | t-3 | Entrada X[:,2,:] |
        | t-2 | Entrada X[:,3,:] |
        | t-1 | Entrada X[:,4,:] |
        | **t (sep)** | **Target y** |

        Cada paso de tiempo tiene **9 features**:
        """)
        df_feat_info = pd.DataFrame({
            "Feature": FEATURES,
            "Fuente": ["SBS"] * 6 + ["BCRP"] * 3,
        })
        st.dataframe(df_feat_info, hide_index=True, height=330)

    st.divider()

    st.subheader("Mapeo ordinal de clasificaciones")
    mapeo_df = pd.DataFrame({
        "Clasificacion": CLASES_LABELS,
        "Indice (clase)": list(range(9)),
        "Ordinal (score)": list(range(1, 10)),
        "Nivel": [
            "Menor riesgo", "Muy bajo", "Bajo",
            "Moderado-bajo", "Moderado", "Moderado-alto",
            "Alto", "Muy alto", "Mayor riesgo",
        ],
    })

    def _color_row(row):
        c = COLORES_CLASE.get(row["Clasificacion"], "#888")
        return [f"color:{c};font-weight:bold"] * len(row)

    st.dataframe(
        mapeo_df.style.apply(_color_row, axis=1),
        use_container_width=True,
        height=345,
        hide_index=True,
    )

    st.divider()

    st.subheader("Matriz de confusion -- efectividad historica")
    if MODEL_PATH.exists() and HISTORIA_PATH.exists():
        try:
            with st.spinner("Calculando..."):
                modelo_cm = _cargar()
                X_cm, y_cont_cm, y_cls_cm, _, _ = consolidar_y_construir_ventanas(forzar=False)
                X_sc_cm = escalar_secuencias(X_cm, entrenar=False)
                cm = matriz_confusion_historica(modelo_cm, X_sc_cm, y_cls_cm)
            st.plotly_chart(_heatmap_cm(cm), use_container_width=True)

            with_data = cm.sum(axis=1) > 0
            acc_clase = np.where(
                with_data,
                cm.diagonal() / (cm.sum(axis=1) + 1e-9),
                np.nan,
            )
            df_acc = pd.DataFrame({"Clase": CLASES_LABELS, "Precision": acc_clase})
            st.dataframe(
                df_acc.style.format(
                    {"Precision": lambda v: f"{v:.1%}" if not np.isnan(v) else "--"}
                ),
                use_container_width=True,
                height=350,
                hide_index=True,
            )
        except Exception as exc:
            st.warning(f"No se pudo calcular la matriz de confusion: {exc}")
    else:
        st.info("Entrena el modelo en la pestana Datos para ver la matriz de confusion.")


# =============================================================================
# TAB 3 -- PREDICCION
# =============================================================================
with tab_pred:
    st.header("Prediccion por entidad financiera")

    if not MODEL_PATH.exists():
        st.warning("Entrena el modelo en la pestana Datos primero.")
    else:
        try:
            X_p, y_cont_p, y_cls_p, entidades_p, df_hist_p = (
                consolidar_y_construir_ventanas(forzar=False)
            )
        except Exception as exc:
            st.error(f"Error al cargar datos: {exc}")
            st.stop()

        tipos_pred = (
            sorted(df_hist_p["tipo_entidad"].unique().tolist())
            if "tipo_entidad" in df_hist_p.columns else []
        )
        col_tipo, col_ent = st.columns([1, 2])
        with col_tipo:
            tipo_filtro = st.selectbox(
                "Tipo de entidad:", ["Todos"] + tipos_pred, key="tipo_pred"
            )
        with col_ent:
            if tipo_filtro != "Todos" and "tipo_entidad" in df_hist_p.columns:
                ents_filtradas = sorted(
                    df_hist_p[df_hist_p["tipo_entidad"] == tipo_filtro]["empresa"]
                    .unique().tolist()
                )
            else:
                ents_filtradas = sorted(entidades_p)
            entidad_sel = st.selectbox("Entidad:", ents_filtradas)

        try:
            idx_ent = entidades_p.index(entidad_sel)
        except ValueError:
            st.error(f"Entidad '{entidad_sel}' no encontrada en el dataset.")
            st.stop()

        X_ent = X_p[idx_ent : idx_ent + 1]
        X_ent_sc = escalar_secuencia_una(X_ent)

        try:
            modelo_pred = _cargar()
            scores, clases, probs = predecir(modelo_pred, X_ent_sc)
        except Exception as exc:
            st.error(f"Error en prediccion: {exc}")
            st.stop()

        score_pred = float(scores[0])
        clase_pred = int(clases[0])
        etiq_pred  = obtener_etiqueta(clase_pred)
        probs_1d   = probs[0]
        etiq_real  = obtener_etiqueta(int(y_cls_p[idx_ent]))
        ordinal_real = int(y_cls_p[idx_ent]) + 1

        st.subheader(entidad_sel)
        col_g, col_l, col_c = st.columns([2, 1, 2])

        with col_g:
            st.plotly_chart(
                _gauge(score_pred, "Score predicho (LSTM)"),
                use_container_width=True,
            )
        with col_l:
            _letra_grande(etiq_pred)
        with col_c:
            st.subheader("Comparacion con SBS")
            delta_score = score_pred - float(ordinal_real)
            cca, ccb = st.columns(2)
            cca.metric("Clasificacion SBS", etiq_real)
            ccb.metric(
                "Prediccion LSTM", etiq_pred,
                delta=f"{delta_score:+.2f} pts",
                delta_color="inverse",
            )
            st.metric("Score SBS (ordinal)", f"{ordinal_real:.1f}")

            if etiq_pred == etiq_real:
                st.success("Concordancia exacta con la clasificacion SBS.")
            elif abs(clase_pred - int(y_cls_p[idx_ent])) <= 1:
                st.warning("Diferencia de 1 nivel respecto a la clasificacion SBS.")
            else:
                st.error("Divergencia significativa con la clasificacion SBS.")

        st.divider()

        col_pb, col_hist = st.columns([2, 1])
        with col_pb:
            st.plotly_chart(
                _barras_prob(probs_1d, clase_pred),
                use_container_width=True,
            )
        with col_hist:
            st.subheader("Historial de entrada (meses 1-5)")
            df_ent_hist = obtener_historia_entidad(entidad_sel)
            df_in = (
                df_ent_hist[df_ent_hist["mes_idx"] <= 5][["mes_idx"] + FEATURES]
                .copy()
            )
            st.dataframe(
                df_in.style.format(
                    {"mes_idx": "{:.0f}", **{f: "{:.2f}" for f in FEATURES}}
                ),
                use_container_width=True,
                hide_index=True,
                height=280,
            )


# =============================================================================
# TAB 4 -- SIMULADOR (ESTRES EN MES 5 -> PROYECCION MES 6)
# =============================================================================
with tab_sim:
    st.header("Simulador de Estres -- Proyeccion del Mes 6")
    st.markdown(
        "La LSTM utiliza la **historia real de los meses 1 al 4** "
        "de la entidad seleccionada. Modifica los sliders para alterar "
        "el **mes 5** y observa como cambia la clasificacion proyectada "
        "para el **mes 6 (septiembre)**."
    )

    if not MODEL_PATH.exists():
        st.warning("Entrena el modelo en la pestana Datos primero.")
        st.stop()

    try:
        X_sim_all, _, _, entidades_sim, df_hist_sim = (
            consolidar_y_construir_ventanas(forzar=False)
        )
    except Exception as exc:
        st.error(f"Error al cargar datos para simulador: {exc}")
        st.stop()

    # Selector de entidad
    col_tipo_s, col_ent_s = st.columns([1, 2])
    with col_tipo_s:
        tipos_sim = (
            sorted(df_hist_sim["tipo_entidad"].unique().tolist())
            if "tipo_entidad" in df_hist_sim.columns else []
        )
        tipo_sim = st.selectbox("Tipo:", ["Todos"] + tipos_sim, key="tipo_sim")
    with col_ent_s:
        if tipo_sim != "Todos":
            ents_sim = sorted(
                df_hist_sim[df_hist_sim["tipo_entidad"] == tipo_sim]["empresa"]
                .unique().tolist()
            )
        else:
            ents_sim = sorted(entidades_sim)
        empresa_sim = st.selectbox("Entidad base:", ents_sim, key="ent_sim")

    # Historia real (meses 1-4)
    try:
        df_hist_ent = obtener_historia_entidad(empresa_sim)
    except Exception as exc:
        st.error(f"Historia no disponible para {empresa_sim}: {exc}")
        st.stop()

    df_hist_4 = df_hist_ent[df_hist_ent["mes_idx"] <= 4].sort_values("mes_idx")
    df_mes5   = df_hist_ent[df_hist_ent["mes_idx"] == 5]

    if df_mes5.empty:
        vals_mes5_real = {f: float(df_hist_4.iloc[-1][f]) for f in FEATURES}
    else:
        vals_mes5_real = {f: float(df_mes5.iloc[0][f]) for f in FEATURES}

    st.divider()
    st.subheader("Historia real -- Meses 1 a 4")
    st.dataframe(
        df_hist_4[["mes_idx"] + FEATURES].style.format(
            {"mes_idx": "{:.0f}", **{f: "{:.2f}" for f in FEATURES}}
        ),
        use_container_width=True,
        hide_index=True,
        height=200,
    )

    st.divider()
    st.subheader("Mes 5 simulado -- Ajusta los parametros")
    st.caption(
        "Valores por defecto: mes 5 real de la entidad. "
        "Modifica para simular escenarios de estres."
    )

    col_s1, col_s2, col_s3 = st.columns(3)

    with col_s1:
        st.markdown("**Indicadores de riesgo crediticio**")
        morosidad = st.slider(
            "Morosidad (%)", 0.5, 25.0,
            float(round(vals_mes5_real["morosidad"], 2)), 0.1, key="s_mor",
        )
        liquidez_mn = st.slider(
            "Liquidez MN (%)", 5.0, 100.0,
            float(round(vals_mes5_real["liquidez_mn"], 2)), 0.5, key="s_lmn",
        )
        liquidez_me = st.slider(
            "Liquidez ME (%)", 10.0, 150.0,
            float(round(vals_mes5_real["liquidez_me"], 2)), 0.5, key="s_lme",
        )

    with col_s2:
        st.markdown("**Solvencia y rentabilidad**")
        solvencia = st.slider(
            "Ratio capital global (%)", 8.0, 35.0,
            float(round(vals_mes5_real["solvencia"], 2)), 0.1, key="s_sol",
        )
        roe = st.slider(
            "ROE (%)", -15.0, 50.0,
            float(round(vals_mes5_real["roe"], 2)), 0.5, key="s_roe",
        )
        roa = st.slider(
            "ROA (%)", -3.0, 8.0,
            float(round(vals_mes5_real["roa"], 2)), 0.1, key="s_roa",
        )

    with col_s3:
        st.markdown("**Variables macroeconomicas (BCRP)**")
        pbi = st.slider(
            "PBI real (var. % mensual)", -8.0, 12.0,
            float(round(vals_mes5_real["pbi_real"], 2)), 0.1, key="s_pbi",
        )
        inflacion = st.slider(
            "Inflacion IPC (% mensual)", 0.0, 15.0,
            float(round(vals_mes5_real["inflacion_ipc"], 2)), 0.1, key="s_inf",
        )
        tipo_cambio = st.slider(
            "Tipo de cambio USD/PEN", 2.5, 5.5,
            float(round(vals_mes5_real["tipo_cambio"], 2)), 0.01, key="s_tc",
        )

    # Construccion de la secuencia: 4 meses reales + mes 5 simulado
    X4 = df_hist_4[FEATURES].values.astype(np.float32)
    mes5_sim = {
        "morosidad":     morosidad,
        "liquidez_mn":   liquidez_mn,
        "liquidez_me":   liquidez_me,
        "solvencia":     solvencia,
        "roe":           roe,
        "roa":           roa,
        "pbi_real":      pbi,
        "inflacion_ipc": inflacion,
        "tipo_cambio":   tipo_cambio,
    }

    st.divider()
    st.subheader("Proyeccion LSTM -- Mes 6 (septiembre)")

    try:
        modelo_sim = _cargar()

        # Prediccion base (mes 5 real)
        idx_ent_sim = entidades_sim.index(empresa_sim)
        X_base_sc = escalar_secuencia_una(X_sim_all[idx_ent_sim : idx_ent_sim + 1])
        scores_base, clases_base, probs_base = predecir(modelo_sim, X_base_sc)
        score_base = float(scores_base[0])
        etiq_base  = obtener_etiqueta(int(clases_base[0]))

        # Prediccion simulada (mes 5 modificado)
        X_sim_sc = construir_secuencia_simulada(X4, mes5_sim)
        scores_sim2, clases_sim2, probs_sim2 = predecir(modelo_sim, X_sim_sc)
        score_sim2 = float(scores_sim2[0])
        etiq_sim2  = obtener_etiqueta(int(clases_sim2[0]))

        col_lbl_real, col_lbl_sim = st.columns(2)
        col_lbl_real.markdown("**Base: mes 5 real**")
        col_lbl_sim.markdown("**Escenario: mes 5 simulado**")

        col_g_r, col_l_r, col_g_s, col_l_s = st.columns([2, 1, 2, 1])
        with col_g_r:
            st.plotly_chart(_gauge(score_base, "Score base"), use_container_width=True)
        with col_l_r:
            _letra_grande(etiq_base, "Clase base")
        with col_g_s:
            st.plotly_chart(_gauge(score_sim2, "Score simulado"), use_container_width=True)
        with col_l_s:
            _letra_grande(etiq_sim2, "Clase proyectada")

        # Impacto del estres
        st.divider()
        delta_sc  = score_sim2 - score_base
        delta_cls = int(clases_sim2[0]) - int(clases_base[0])

        col_d1, col_d2, col_d3 = st.columns(3)
        col_d1.metric("Score base", f"{score_base:.2f}")
        col_d2.metric(
            "Score simulado", f"{score_sim2:.2f}",
            delta=f"{delta_sc:+.2f} pts",
            delta_color="inverse",
        )
        col_d3.metric(
            "Cambio en clase",
            f"{delta_cls:+d} nivel(es)" if delta_cls != 0 else "Sin cambio",
        )

        # Probabilidades comparadas
        st.subheader("Probabilidades comparadas")
        col_pb1, col_pb2 = st.columns(2)
        with col_pb1:
            st.caption("Base (mes 5 real)")
            st.plotly_chart(
                _barras_prob(probs_base[0], int(clases_base[0])),
                use_container_width=True,
            )
        with col_pb2:
            st.caption("Escenario simulado")
            st.plotly_chart(
                _barras_prob(probs_sim2[0], int(clases_sim2[0])),
                use_container_width=True,
            )

        # Alerta de riesgo
        if score_sim2 >= 7.0:
            st.error(
                f"ALERTA -- Estres severo: Score {score_sim2:.2f} ({etiq_sim2}). "
                "Los parametros del mes 5 simulado proyectan una situacion critica para septiembre."
            )
        elif score_sim2 >= 4.5:
            st.warning(
                f"Precaucion: Score {score_sim2:.2f} ({etiq_sim2}) -- Riesgo moderado."
            )
        else:
            st.success(
                f"Situacion estable: Score {score_sim2:.2f} ({etiq_sim2})."
            )

        # Secuencia completa enviada a la LSTM
        with st.expander("Ver secuencia completa enviada a la LSTM"):
            seq_df = df_hist_4[["mes_idx"] + FEATURES].copy()
            mes5_row = pd.DataFrame([{"mes_idx": 5, **mes5_sim}])
            seq_completa = pd.concat([seq_df, mes5_row], ignore_index=True)
            seq_completa["rol"] = ["Historia real"] * 4 + ["Mes 5 simulado"]
            st.dataframe(
                seq_completa[["mes_idx", "rol"] + FEATURES].style.format(
                    {"mes_idx": "{:.0f}", **{f: "{:.2f}" for f in FEATURES}}
                ),
                use_container_width=True,
                hide_index=True,
            )

    except FileNotFoundError as exc:
        st.error(f"Scaler no disponible: {exc}")
    except Exception as exc:
        st.error(f"Error en simulacion: {exc}")
        logger.exception("Error en simulador")
