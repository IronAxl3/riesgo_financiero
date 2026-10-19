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

# (Opcional) Reconstruir preprocesamiento y re-entrenar las 4 redes neuronales
python -m src.preprocessing
python -m src.model

# Iniciar el panel web Streamlit
streamlit run app.py
```

## Estructura del Proyecto

```
riesgo_financiero/
├── app.py                              # Aplicación web Streamlit (4 pestañas y 4 redes)
├── requirements.txt                    # Dependencias del proyecto
├── src/
│   ├── config.py                       # Constantes, rutas y clasificación de subsistemas SBS
│   ├── data_bcrp.py                    # Extracción API REST BCRP (PN01728AM, PN01273PM, PN01207PM)
│   ├── data_sbs_ratios.py              # Cálculo contable de 6 ratios SBS y normalización YYYY-MM
│   ├── data_sbs_target.py              # Motor CAMEL/SBS y detección de entidades desaparecidas (>2m)
│   ├── preprocessing.py                # Ventanas deslizantes, split por entidad (0% fuga) y StandardScaler
│   ├── model.py                        # Entrenamiento y evaluación de las 4 redes (LSTM, GRU, CNN-1D, MLP)
│   └── baseline.py                     # Comparativa frente a red estática de 1 solo mes
├── data/
│   ├── raw/                            # Estados financieros crudos SBS (ESF y ER)
│   └── processed/                      # Parquets y tensores procesados (SBS + BCRP)
└── models/                             # 4 modelos .keras, scaler.joblib y metricas_modelos.json
```
