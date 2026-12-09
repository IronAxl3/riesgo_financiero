# Panel de Riesgo Financiero — Sistema Financiero Peruano

Panel interactivo con **4 redes neuronales multi-task** (`LSTM`, `GRU`, `CNN-1D`, `MLP`) y detección de supervivencia/desaparición de entidades financieras para predecir la clasificación de riesgo de entidades supervisadas por la SBS (9 niveles: `A+` → `C-`).

## Características Principales

- **Datos Reales SBS + BCRP (2010–2025)**:
  - **SBS Micro**: 6 ratios financieros calculados sobre los estados financieros (`ESF` y `ER`): Morosidad de cartera bruta, Liquidez MN, Liquidez ME, Solvencia patrimonial, ROE y ROA.
  - **BCRP Macro**: 3 series mensuales oficiales de la API REST del BCRP (`PN01728AM` PBI real var. % interanual, `PN01273PM` Inflación IPC Lima 12m, `PN01207PM` Tipo de cambio interbancario promedio mensual).
- **4 Redes Neuronales Multi-Task (Keras/TensorFlow)**:
  1. **LSTM** (`modelo_riesgo_lstm.keras`) — Red recurrente de memoria a largo y corto plazo.
  2. **GRU** (`modelo_riesgo_gru.keras`) — Unidad recurrente con compuertas de actualización y reinicio.
  3. **CNN-1D** (`modelo_riesgo_cnn1d.keras`) — Red convolucional temporal 1D sobre las ventanas de 5 meses.
  4. **MLP** (`modelo_riesgo_mlp.keras`) — Perceptrón multicapa profundo sobre la ventana temporal.
  - Más el **Consenso Multi-Red (Ensemble)** que combina las distribuciones Softmax y scores continuos de las 4 arquitecturas.
- **Detección de Desaparición / Inactividad de Entidades Financieras**:
  - Identifica automáticamente si una entidad financiera dejó de enviar reportes a la SBS por un plazo mayor a **2 meses**, alertando en la interfaz web que la entidad dejó de operar/existir junto con la **fecha exacta de su último reporte** (`YYYY-MM`).
- **Interfaz Streamlit con 4 Pestañas**:
  1. `1. Predicción Multi-Red (4 Redes)`
  2. `2. Simulador de Estrés`
  3. `3. Comparativa de Redes y Entidades Desaparecidas`
  4. `4. Base de Datos Reales (SBS + BCRP)`

## Escala Regulatoria de Riesgo SBS

| Clasificación | Valor | Nivel |
|---|---|---|
| A+ | 1 | Menor riesgo |
| A  | 2 | Muy bajo |
| A- | 3 | Bajo |
| B+ | 4 | Moderado-bajo |
| B  | 5 | Moderado |
| B- | 6 | Moderado-alto |
| C+ | 7 | Alto |
| C  | 8 | Muy alto |
| C- | 9 | Mayor riesgo |

## Instalación y Ejecución

```powershell
# Activar entorno virtual
.\.venv\Scripts\Activate.ps1

# Instalar dependencias
pip install -r requirements.txt

# Iniciar el panel web Streamlit con los modelos ya entrenados
streamlit run app.py
```

> Los comandos legacy `python -m src.preprocessing` y `python -m src.model`
> quedaron deshabilitados: el target CAMEL sintético fue eliminado para evitar
> fuga de datos. El nuevo flujo experimental se describe en la sección
> **Pipeline Modular v2**.

## Indicadores Anuales SBS (Opcional)

Descarga los reportes oficiales de **indicadores financieros al cierre de diciembre**
de bancos, financieras, cajas municipales y cajas rurales (2012 en adelante).
Sirven para contrastar los ratios calculados por el pipeline con la fuente oficial.

```powershell
# Descargar todos los tipos y años disponibles (por defecto 2012 → año anterior)
python -m src.data_sbs_anual

# Rango y tipos específicos
python -m src.data_sbs_anual --desde 2012 --hasta 2025 --tipos Banco Caja_Rural
```

Los archivos se guardan en `data/raw/sbs_anual/` con la nomenclatura oficial
`{Tipo}_{Codigo}_di{Anio}.xls`. Este módulo es independiente del entrenamiento:
no modifica los datos procesados ni los modelos.

## Pipeline Modular v2

Además del panel Streamlit, el repositorio incluye un pipeline modular para la
evaluación académica rigurosa: 4 familias de modelos (lineal, Random Forest,
Gradient Boosting y redes neuronales), validación temporal sin fuga de datos y
métricas OOF por tipología y periodo.

```bash
# 1. Extracción: indicadores anuales SBS, macro BCRP y clasificaciones oficiales
python -m src.data_sbs_anual
python -m src.extract.sbs_anual_parser
python -m src.extract.bcrp_macro
python -m src.extract.sbs_clasificaciones

# 2. Limpieza y consolidación del target oficial
python -m src.clean.entity_catalog
python -m src.clean.sbs_financials
python -m src.clean.target_consolidation

# 3. Panel, features, entrenamiento y evaluación
python -m src.features.build_panel
python -m src.models.train_all
python -m src.evaluation.metrics
```

> El portal de clasificaciones de la SBS bloquea descargas automatizadas (WAF).
> Si `src.extract.sbs_clasificaciones` no puede descargar, coloca los cortes
> manuales en `data/raw/sbs_clasificaciones/` y ejecuta
> `python -m src.clean.target_consolidation`.

Suite de pruebas:

```bash
pytest -q
```

## Estructura del Proyecto

```
riesgo_financiero/
├── app.py                          # Panel Streamlit (4 pestañas y 4 redes)
├── requirements.txt                # Dependencias del proyecto
├── src/
│   ├── config.py                   # Constantes, rutas y reglas de tipología SBS
│   ├── data_sbs_anual.py           # Descarga de indicadores anuales SBS (cierre diciembre)
│   ├── extract/                    # BCRP macro, parser anual SBS y clasificaciones oficiales
│   ├── clean/                      # Catálogo de entidades, ratios y consolidación del target
│   ├── features/                   # Panel semestral y tensor secuencial sin fuga
│   ├── validation/                 # Expanding/Rolling window y preprocesamiento por fold
│   ├── models/                     # Lineal, Random Forest, GBDT, MLP/LSTM y orquestador
│   ├── evaluation/                 # Métricas OOF, matrices de confusión y figuras
│   ├── model.py                    # App: entrenamiento legacy de las 4 redes
│   └── preprocessing.py            # App: ventanas, split y scaler legacy
├── tests/                          # Suite pytest (20 pruebas)
├── reports/                        # Auditorías y resultados de evaluación
├── data/
│   ├── raw/                        # ESF/ER, indicadores anuales y cortes SBS
│   └── processed/                  # Parquets y tensores procesados (SBS + BCRP)
└── models/                         # Modelos .keras, scaler.joblib y métricas
```
