"""
app.py
Panel interactivo de predicción de riesgo financiero peruano.

Tabs:
    1. Datos       — Extracción BCRP + SBS y visualización del dataset
    2. Metodología — Arquitectura del modelo y matriz de confusión
    3. Predicción  — Dashboard por entidad (gauge continuo + letra)
    4. Simulador   — Pruebas de estrés con sliders en tiempo real
"""

import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ─── Configuración de rutas ───────────────────────────────────────────────────
ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

# ─── Configuración de logging ─────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("app")

# ─── Configuración de Streamlit ───────────────────────────────────────────────
st.set_page_config(
    page_title="Riesgo Financiero Perú",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Importaciones del proyecto ───────────────────────────────────────────────
from src.model import (
    CLASES_LABELS,
    MODEL_PATH,
    N_CLASES,
    cargar_modelo,
    entrenar_modelo,
    matriz_confusion_historica,
    obtener_etiqueta,
    predecir,
)
from src.preprocessing import (
    DATASET_PATH,
    FEATURES,
    SCALER_PATH,
    TARGET_CLASE,
    TARGET_CONTINUO,
    consolidar_dataset,
    escalar_features,
    escalar_fila,
)

# ─── Constantes visuales ──────────────────────────────────────────────────────
COLOR_BAJO = "#2ecc71"   # Verde: riesgo bajo (A+)
COLOR_ALTO = "#e74c3c"   # Rojo:  riesgo alto (C-)
COLOR_MEDIO = "#f39c12"  # Naranja: riesgo medio

COLORES_CLASE = {
    "A+": "#1a9850", "A": "#66bd63", "A-": "#a6d96a",
    "B+": "#fdae61", "B": "#f46d43", "B-": "#d73027",
    "C+": "#a50026", "C": "#7a0026", "C-": "#4d0020",
}

# ─── Funciones cacheadas ──────────────────────────────────────────────────────

@st.cache_data(show_spinner="Extrayendo datos del BCRP y la SBS...")
def _cargar_datos() -> pd.DataFrame:
    """Carga y consolida el dataset completo (con caché de Streamlit)."""
    return consolidar_dataset(forzar=True)


@st.cache_resource(show_spinner="Entrenando red neuronal...")
def _entrenar_y_cargar_modelo(n_muestras: int):
    """
    Entrena el modelo si no existe o si hay nuevos datos.
    El argumento n_muestras invalida el caché cuando el dataset crece.
    """
    dataset = consolidar_dataset(forzar=False)
    X, y_cont, y_clase = escalar_features(dataset, entrenar=True)
    modelo, _, metricas = entrenar_modelo(X, y_cont, y_clase, epochs=100)
    return modelo, X, y_cont, y_clase, metricas


@st.cache_resource(show_spinner="Cargando modelo entrenado...")
def _solo_cargar_modelo():
    """Carga el modelo ya entrenado desde disco."""
    return cargar_modelo()


# ─── Helpers de visualización ─────────────────────────────────────────────────

def _gauge_score(score: float, titulo: str = "Score de Riesgo") -> go.Figure:
    """Gráfico de medidor para el score continuo [1, 9]."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        title={"text": titulo, "font": {"size": 18}},
        number={"font": {"size": 36}, "valueformat": ".2f"},
        gauge={
            "axis": {"range": [1, 9], "tickwidth": 1, "tickcolor": "darkblue"},
            "bar": {"color": "darkblue", "thickness": 0.25},
            "bgcolor": "white",
            "borderwidth": 2,
            "bordercolor": "gray",
            "steps": [
                {"range": [1, 3], "color": COLOR_BAJO},
                {"range": [3, 6], "color": COLOR_MEDIO},
                {"range": [6, 9], "color": COLOR_ALTO},
            ],
            "threshold": {
                "line": {"color": "black", "width": 4},
                "thickness": 0.75,
                "value": score,
            },
        },
    ))
    fig.update_layout(height=280, margin=dict(t=50, b=20, l=30, r=30))
    return fig


def _letra_grande(etiqueta: str) -> None:
    """Renderiza la etiqueta de clasificación en grande con color."""
    color = COLORES_CLASE.get(etiqueta, "#666666")
    st.markdown(
        f"""
        <div style="text-align:center; padding:20px;">
            <span style="font-size:80px; font-weight:bold; color:{color};">
                {etiqueta}
            </span>
            <br/>
            <span style="font-size:14px; color:#666;">Clasificación predicha</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _matriz_confusion_fig(cm: np.ndarray) -> go.Figure:
    """Heatmap de matriz de confusión con Plotly."""
    fig = go.Figure(go.Heatmap(
        z=cm,
        x=CLASES_LABELS,
        y=CLASES_LABELS,
        colorscale="Blues",
        text=cm,
        texttemplate="%{text}",
        showscale=True,
        hoverongaps=False,
    ))
    fig.update_layout(
        title="Matriz de Confusión — Conjunto histórico",
        xaxis_title="Predicción",
        yaxis_title="Real",
        height=450,
        margin=dict(t=60, b=60, l=60, r=40),
    )
    return fig


def _barras_probabilidades(probs: np.ndarray, idx_predicho: int) -> go.Figure:
    """Barras horizontales de probabilidades softmax."""
    colores = [
        "#e74c3c" if i == idx_predicho else "#3498db"
        for i in range(N_CLASES)
    ]
    fig = go.Figure(go.Bar(
        x=probs,
        y=CLASES_LABELS,
        orientation="h",
        marker_color=colores,
        text=[f"{p:.1%}" for p in probs],
        textposition="auto",
    ))
    fig.update_layout(
        title="Probabilidades por clase",
        xaxis_title="Probabilidad",
        yaxis_title="Categoría",
        height=320,
        margin=dict(t=50, b=40, l=60, r=30),
        xaxis=dict(range=[0, 1]),
    )
    return fig


# ─── Estado de sesión ─────────────────────────────────────────────────────────

if "datos_cargados" not in st.session_state:
    st.session_state.datos_cargados = False
if "modelo_entrenado" not in st.session_state:
    st.session_state.modelo_entrenado = False


# ─── Barra lateral ────────────────────────────────────────────────────────────

with st.sidebar:
    st.image(
        "https://upload.wikimedia.org/wikipedia/commons/thumb/6/6a/Peru_flag_300.png/320px-Peru_flag_300.png",
        width=120,
    )
    st.title("🏦 Riesgo Financiero")
    st.caption("Sistema Financiero Peruano")
    st.divider()

    # Estado del sistema
    st.subheader("Estado del sistema")
    col_a, col_b = st.columns(2)
    col_a.metric("Fuente datos", "BCRP + SBS")
    col_b.metric("Escala", "1 (A+) — 9 (C-)")

    st.divider()
    st.caption(
        "Red neuronal multi-task: regresión continua + clasificación ordinal (9 clases). "
        "Datos: Banco Central de Reserva del Perú y Superintendencia de Banca y Seguros."
    )

    # Referencia de colores
    st.subheader("Escala de riesgo")
    for label, color in COLORES_CLASE.items():
        st.markdown(
            f'<span style="color:{color}; font-weight:bold;">■</span> {label}',
            unsafe_allow_html=True,
        )


# ─── Tabs principales ─────────────────────────────────────────────────────────

tab_datos, tab_metodologia, tab_prediccion, tab_simulador = st.tabs([
    "📊 Datos",
    "🔬 Metodología",
    "🎯 Predicción",
    "⚡ Simulador",
])


# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — DATOS
# ════════════════════════════════════════════════════════════════════════════════

with tab_datos:
    st.header("Extracción y visualización de datos")
    st.markdown(
        "Pulsa el botón para extraer datos en tiempo real del BCRP y la SBS. "
        "El proceso puede tardar 30–60 segundos según la disponibilidad de los portales."
    )

    col_btn, col_estado = st.columns([1, 3])
    with col_btn:
        if st.button("🔄 Actualizar datos", type="primary", use_container_width=True):
            # Limpiar caché para forzar re-extracción
            _cargar_datos.clear()
            st.session_state.datos_cargados = False

    dataset = None
    try:
        dataset = _cargar_datos()
        st.session_state.datos_cargados = True
    except Exception as exc:
        st.error(f"Error al cargar datos: {exc}")

    if dataset is not None and not dataset.empty:
        # Métricas resumen
        st.subheader("Resumen del dataset")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Entidades financieras", dataset["empresa"].nunique())
        m2.metric("Variables predictoras", len(FEATURES))
        m3.metric(
            "Score promedio",
            f"{dataset[TARGET_CONTINUO].mean():.2f}",
            help="1 = menor riesgo, 9 = mayor riesgo",
        )
        m4.metric(
            "Clasificación más frecuente",
            dataset["clasificacion_raw"].mode().iloc[0] if "clasificacion_raw" in dataset.columns else "N/D",
        )

        st.divider()

        # Dataset completo
        st.subheader("Dataset consolidado (BCRP + SBS)")
        cols_mostrar = ["empresa"] + [c for c in FEATURES if c in dataset.columns] + ["clasificacion_raw", TARGET_CONTINUO]
        cols_disponibles = [c for c in cols_mostrar if c in dataset.columns]
        st.dataframe(
            dataset[cols_disponibles].style.format(
                {c: "{:.2f}" for c in FEATURES if c in dataset.columns}
            ),
            use_container_width=True,
            height=400,
        )

        # Distribución de clasificaciones
        st.subheader("Distribución de clasificaciones SBS")
        if "clasificacion_raw" in dataset.columns:
            conteo = (
                dataset["clasificacion_raw"]
                .value_counts()
                .reindex(CLASES_LABELS, fill_value=0)
                .reset_index()
            )
            conteo.columns = ["Clasificación", "Entidades"]
            colores_barras = [COLORES_CLASE.get(c, "#888") for c in conteo["Clasificación"]]
            fig_dist = go.Figure(go.Bar(
                x=conteo["Clasificación"],
                y=conteo["Entidades"],
                marker_color=colores_barras,
                text=conteo["Entidades"],
                textposition="auto",
            ))
            fig_dist.update_layout(
                xaxis_title="Categoría de riesgo",
                yaxis_title="N.° de entidades",
                height=300,
                margin=dict(t=30, b=40, l=40, r=20),
            )
            st.plotly_chart(fig_dist, use_container_width=True)

        st.divider()

        # Botón de entrenamiento
        st.subheader("Entrenamiento del modelo")
        if st.button("🧠 Entrenar red neuronal", type="secondary", use_container_width=False):
            with st.spinner("Entrenando... esto puede tomar 1–2 minutos."):
                try:
                    _entrenar_y_cargar_modelo.clear()
                    modelo, X_scaled, y_cont, y_clase, metricas = _entrenar_y_cargar_modelo(
                        len(dataset)
                    )
                    st.session_state.modelo_entrenado = True
                    col_m1, col_m2, col_m3 = st.columns(3)
                    col_m1.metric("MAE Score", f"{metricas.get('score_mae', 0):.4f}")
                    col_m2.metric("Accuracy Clase", f"{metricas.get('clase_accuracy', 0):.2%}")
                    col_m3.metric("Estado", "✅ Modelo guardado")
                except Exception as exc:
                    st.error(f"Error durante el entrenamiento: {exc}")
        elif MODEL_PATH.exists():
            st.success(f"✅ Modelo ya entrenado y disponible en `{MODEL_PATH}`.")
            st.session_state.modelo_entrenado = True

    else:
        st.info("No hay datos cargados. Pulsa 'Actualizar datos' para comenzar.")


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — METODOLOGÍA
# ════════════════════════════════════════════════════════════════════════════════

with tab_metodologia:
    st.header("Metodología y arquitectura del modelo")

    col_arq, col_mapeo = st.columns([3, 2])

    with col_arq:
        st.subheader("Arquitectura multi-task learning")
        st.markdown("""
        La red neuronal comparte un **tronco común** para extraer representaciones
        de los datos financieros y macroeconómicos, y se bifurca en dos cabezas
        especializadas:

        ```
        Input(9 features)
            │
            ├─ Dense(128, ReLU) → Dropout(30%)
            ├─ Dense(64,  ReLU) → Dropout(20%)
            └─ Dense(32,  ReLU)
                    │
            ┌───────┴────────┐
            ▼                ▼
        Dense(1, linear)  Dense(9, softmax)
        [Score continuo]  [Clase ordinal]
        ```

        | Parámetro | Valor |
        |---|---|
        | Optimizador | Adam (lr = 1e-3) |
        | Pérdida score | MSE (peso 0.4) |
        | Pérdida clase | Sparse CE (peso 0.6) |
        | Regularización | Dropout (0.3 / 0.2) |
        | Early stopping | patience = 15 epochs |
        | Max epochs | 100 |
        """)

    with col_mapeo:
        st.subheader("Mapeo ordinal de clasificaciones")
        mapeo_df = pd.DataFrame({
            "Clasificación": ["A+", "A", "A-", "B+", "B", "B-", "C+", "C", "C-"],
            "Valor ordinal": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "Interpretación": [
                "Menor riesgo", "Muy bajo", "Bajo",
                "Moderado-bajo", "Moderado", "Moderado-alto",
                "Alto", "Muy alto", "Mayor riesgo",
            ],
        })
        # Color por fila
        def _color_mapeo(row):
            c = COLORES_CLASE.get(row["Clasificación"], "#888")
            return [f"color: {c}; font-weight:bold"] * len(row)

        st.dataframe(
            mapeo_df.style.apply(_color_mapeo, axis=1),
            use_container_width=True,
            height=358,
        )

    st.divider()

    # Variables de entrada
    st.subheader("Variables de entrada (features)")
    info_features = {
        "morosidad": ("SBS", "Ratio de cartera atrasada sobre créditos directos (%)"),
        "liquidez_mn": ("SBS", "Ratio de liquidez en moneda nacional (%)"),
        "liquidez_me": ("SBS", "Ratio de liquidez en moneda extranjera (%)"),
        "solvencia": ("SBS", "Ratio de capital global (%)"),
        "roe": ("SBS", "Rentabilidad sobre patrimonio (%)"),
        "roa": ("SBS", "Rentabilidad sobre activos (%)"),
        "pbi_real": ("BCRP", "Variación del PBI real mensual (%)"),
        "inflacion_ipc": ("BCRP", "Variación del IPC — Inflación mensual (%)"),
        "tipo_cambio": ("BCRP", "Tipo de cambio USD/PEN (soles)"),
    }
    df_feat = pd.DataFrame(
        [(f, src, desc) for f, (src, desc) in info_features.items()],
        columns=["Feature", "Fuente", "Descripción"],
    )
    st.dataframe(df_feat, use_container_width=True, hide_index=True)

    st.divider()

    # Matriz de confusión
    st.subheader("Matriz de confusión — Efectividad histórica del modelo")
    if MODEL_PATH.exists() and DATASET_PATH.exists():
        try:
            with st.spinner("Calculando matriz de confusión..."):
                modelo_cm = _solo_cargar_modelo()
                dataset_cm = consolidar_dataset(forzar=False)
                X_cm, _, y_clase_cm = escalar_features(dataset_cm, entrenar=False)
                cm = matriz_confusion_historica(modelo_cm, X_cm, y_clase_cm)
            st.plotly_chart(_matriz_confusion_fig(cm), use_container_width=True)

            # Accuracy por clase
            accuracy_por_clase = cm.diagonal() / (cm.sum(axis=1) + 1e-9)
            df_acc = pd.DataFrame({
                "Clase": CLASES_LABELS,
                "Precisión": accuracy_por_clase,
            })
            st.dataframe(
                df_acc.style.format({"Precisión": "{:.1%}"}),
                use_container_width=True,
                height=360,
                hide_index=True,
            )
        except Exception as exc:
            st.warning(f"No se pudo calcular la matriz de confusión: {exc}")
    else:
        st.info(
            "Entrena el modelo primero desde la pestaña **📊 Datos** "
            "para ver la matriz de confusión."
        )


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — PREDICCIÓN
# ════════════════════════════════════════════════════════════════════════════════

with tab_prediccion:
    st.header("Predicción por entidad financiera")

    if not MODEL_PATH.exists():
        st.warning(
            "El modelo no ha sido entrenado. Ve a la pestaña **📊 Datos** "
            "y pulsa 'Entrenar red neuronal' primero."
        )
    else:
        # Cargar datos y modelo
        try:
            dataset_pred = consolidar_dataset(forzar=False)
            entidades = sorted(dataset_pred["empresa"].unique().tolist())
        except Exception:
            dataset_pred = pd.DataFrame()
            entidades = []

        if not entidades:
            st.error("No hay entidades disponibles. Actualiza los datos en la pestaña **📊 Datos**.")
        else:
            # Selector de entidad
            entidad_sel = st.selectbox(
                "Selecciona una entidad financiera:",
                entidades,
                index=0,
            )

            fila_entidad = dataset_pred[dataset_pred["empresa"] == entidad_sel]

            if fila_entidad.empty:
                st.error(f"No se encontraron datos para: {entidad_sel}")
            else:
                fila = fila_entidad.iloc[0]
                fila_dict = {f: fila[f] for f in FEATURES if f in fila.index}

                try:
                    modelo_pred = _solo_cargar_modelo()
                    X_fila = escalar_fila(fila_dict)
                    scores, clases, probs = predecir(modelo_pred, X_fila)
                    score_pred = float(scores[0])
                    clase_pred = int(clases[0])
                    etiqueta_pred = obtener_etiqueta(clase_pred)
                    probs_1d = probs[0]
                except Exception as exc:
                    st.error(f"Error en predicción: {exc}")
                    st.stop()

                # Clasificación real (SBS)
                clase_real = fila.get("clasificacion_raw", "N/D")
                score_real = float(fila.get(TARGET_CONTINUO, 0))

                # Diseño del dashboard
                st.subheader(f"📋 {entidad_sel}")
                col_gauge, col_letra, col_comp = st.columns([2, 1, 2])

                with col_gauge:
                    st.plotly_chart(
                        _gauge_score(score_pred, "Score predicho (red neuronal)"),
                        use_container_width=True,
                    )

                with col_letra:
                    _letra_grande(etiqueta_pred)

                with col_comp:
                    st.subheader("Comparación con SBS")
                    delta = score_pred - score_real
                    delta_label = "↑ Más riesgo" if delta > 0 else "↓ Menos riesgo" if delta < 0 else "—"
                    ccc1, ccc2 = st.columns(2)
                    ccc1.metric(
                        "Clasificación SBS",
                        clase_real,
                        delta=None,
                    )
                    ccc2.metric(
                        "Predicción modelo",
                        etiqueta_pred,
                        delta=f"{delta:+.2f} pts",
                        delta_color="inverse",
                    )
                    st.metric(
                        "Score SBS (ordinal)",
                        f"{score_real:.1f}",
                        help="Valor numérico de la clasificación SBS actual",
                    )

                    # Semáforo de concordancia
                    if etiqueta_pred == clase_real:
                        st.success("✅ El modelo coincide con la clasificación SBS.")
                    else:
                        idx_real = CLASES_LABELS.index(clase_real) if clase_real in CLASES_LABELS else -1
                        if idx_real >= 0 and abs(clase_pred - idx_real) <= 1:
                            st.warning("⚠️ Diferencia de 1 nivel con la SBS.")
                        else:
                            st.error("❌ Divergencia significativa con la SBS.")

                st.divider()

                # Probabilidades por clase
                col_prob, col_feat = st.columns([2, 1])
                with col_prob:
                    st.plotly_chart(
                        _barras_probabilidades(probs_1d, clase_pred),
                        use_container_width=True,
                    )
                with col_feat:
                    st.subheader("Valores de entrada")
                    df_entrada = pd.DataFrame(
                        [(k, f"{v:.4f}") for k, v in fila_dict.items()],
                        columns=["Feature", "Valor"],
                    )
                    st.dataframe(df_entrada, use_container_width=True, hide_index=True, height=340)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 4 — SIMULADOR (PRUEBAS DE ESTRÉS)
# ════════════════════════════════════════════════════════════════════════════════

with tab_simulador:
    st.header("Simulador de pruebas de estrés")
    st.markdown(
        "Ajusta los parámetros con los sliders para ver cómo la red neuronal "
        "recalcula la predicción de riesgo en tiempo real."
    )

    if not MODEL_PATH.exists():
        st.warning(
            "Entrena el modelo primero desde la pestaña **📊 Datos**."
        )
    else:
        # ── Valores de referencia ─────────────────────────────────────────────
        try:
            dataset_sim = consolidar_dataset(forzar=False)
            # Calcular percentiles para definir rangos de sliders
            stats = dataset_sim[FEATURES].describe()
        except Exception:
            dataset_sim = pd.DataFrame()
            stats = pd.DataFrame()

        def _rango(feat: str, default: float, lo: float, hi: float, step: float):
            """Helper para obtener percentiles o usar rangos por defecto."""
            if not stats.empty and feat in stats.columns:
                p5 = stats.loc["min", feat]
                p95 = stats.loc["max", feat]
                return max(lo, p5), min(hi, p95)
            return lo, hi

        st.subheader("⚙️ Parámetros de simulación")

        col_s1, col_s2, col_s3 = st.columns(3)

        # ── Sliders macroeconómicos ───────────────────────────────────────────
        with col_s1:
            st.markdown("**🌐 Variables macroeconómicas (BCRP)**")
            pbi = st.slider(
                "PBI real (var. % mensual)",
                min_value=-5.0, max_value=10.0,
                value=2.0, step=0.1,
                help="Variación porcentual mensual del PBI real.",
            )
            inflacion = st.slider(
                "Inflación IPC (% mensual)",
                min_value=0.0, max_value=12.0,
                value=3.5, step=0.1,
                help="Índice de precios al consumidor — variación mensual.",
            )
            tipo_cambio = st.slider(
                "Tipo de cambio USD/PEN",
                min_value=2.5, max_value=5.0,
                value=3.75, step=0.01,
                help="Soles peruanos por un dólar americano.",
            )

        # ── Sliders microeconómicos ───────────────────────────────────────────
        with col_s2:
            st.markdown("**🏛️ Variables de la entidad (SBS)**")
            morosidad = st.slider(
                "Morosidad (%)",
                min_value=0.5, max_value=20.0,
                value=4.0, step=0.1,
                help="Cartera atrasada / créditos directos.",
            )
            liquidez_mn = st.slider(
                "Liquidez MN (%)",
                min_value=5.0, max_value=80.0,
                value=28.0, step=0.5,
                help="Ratio de liquidez en moneda nacional.",
            )
            liquidez_me = st.slider(
                "Liquidez ME (%)",
                min_value=10.0, max_value=120.0,
                value=50.0, step=0.5,
                help="Ratio de liquidez en moneda extranjera.",
            )

        with col_s3:
            st.markdown("**📈 Rentabilidad y solvencia (SBS)**")
            solvencia = st.slider(
                "Ratio capital global (%)",
                min_value=8.0, max_value=30.0,
                value=15.0, step=0.1,
                help="Patrimonio efectivo / activos ponderados por riesgo.",
            )
            roe = st.slider(
                "ROE (%)",
                min_value=-10.0, max_value=40.0,
                value=12.0, step=0.5,
                help="Retorno sobre patrimonio.",
            )
            roa = st.slider(
                "ROA (%)",
                min_value=-2.0, max_value=6.0,
                value=1.5, step=0.1,
                help="Retorno sobre activos.",
            )

        # ── Predicción en tiempo real ─────────────────────────────────────────
        fila_simulada = {
            "morosidad": morosidad,
            "liquidez_mn": liquidez_mn,
            "liquidez_me": liquidez_me,
            "solvencia": solvencia,
            "roe": roe,
            "roa": roa,
            "pbi_real": pbi,
            "inflacion_ipc": inflacion,
            "tipo_cambio": tipo_cambio,
        }

        st.divider()
        st.subheader("🔮 Predicción en tiempo real")

        try:
            modelo_sim = _solo_cargar_modelo()
            X_sim = escalar_fila(fila_simulada)
            scores_sim, clases_sim, probs_sim = predecir(modelo_sim, X_sim)
            score_s = float(scores_sim[0])
            clase_s = int(clases_sim[0])
            etiqueta_s = obtener_etiqueta(clase_s)
            probs_s = probs_sim[0]

            col_r1, col_r2, col_r3 = st.columns([2, 1, 2])

            with col_r1:
                st.plotly_chart(
                    _gauge_score(score_s, "Score simulado"),
                    use_container_width=True,
                )

            with col_r2:
                _letra_grande(etiqueta_s)

            with col_r3:
                st.plotly_chart(
                    _barras_probabilidades(probs_s, clase_s),
                    use_container_width=True,
                )

            # Tabla resumen de la simulación
            st.subheader("Resumen de la simulación")
            resumen = pd.DataFrame(
                [{"Parámetro": k, "Valor": f"{v:.4f}"} for k, v in fila_simulada.items()]
            )
            resumen.loc[len(resumen)] = {"Parámetro": "→ Score predicho", "Valor": f"{score_s:.4f}"}
            resumen.loc[len(resumen)] = {"Parámetro": "→ Clase predicha", "Valor": etiqueta_s}
            st.dataframe(resumen, use_container_width=True, hide_index=True)

            # Alerta de riesgo extremo
            if score_s >= 7.0:
                st.error(
                    f"⚠️ ALERTA: Score {score_s:.2f} — Nivel de riesgo ALTO ({etiqueta_s}). "
                    "Los parámetros configurados indican una entidad en situación de estrés severo."
                )
            elif score_s >= 4.5:
                st.warning(
                    f"Precaución: Score {score_s:.2f} — Nivel de riesgo MODERADO ({etiqueta_s})."
                )
            else:
                st.success(
                    f"Score {score_s:.2f} — Nivel de riesgo BAJO ({etiqueta_s}). Situación estable."
                )

        except FileNotFoundError:
            st.error("El scaler no está disponible. Entrena el modelo desde **📊 Datos** primero.")
        except Exception as exc:
            st.error(f"Error en simulación: {exc}")
            logger.exception("Error en simulador")
