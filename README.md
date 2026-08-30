# Panel de Riesgo Financiero — Sistema Financiero Peruano

Panel interactivo con redes neuronales para predecir la clasificación de riesgo de entidades financieras peruanas.

## Descripción

- **Datos**: BCRP (PBI, inflación, tipo de cambio) + SBS (ratios financieros + clasificaciones)
- **Modelo**: Red neuronal multi-task (Keras/TensorFlow) — score continuo + clasificación ordinal 9 clases
- **Interfaz**: Streamlit con 4 pestañas (Datos, Metodología, Predicción, Simulador)

## Escala de riesgo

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

## Requisitos

- Python 3.11
- Ver `requirements.txt`

## Instalación

```powershell
# Crear y activar entorno virtual
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1

# Instalar dependencias
pip install -r requirements.txt
```

## Ejecución

```powershell
.\venv\Scripts\Activate.ps1
streamlit run app.py
```

## Estructura

```
riesgo-financiero/
├── app.py                    # Aplicación Streamlit
├── requirements.txt
├── src/
│   ├── data_bcrp.py          # Extracción BCRP (PBI, inflación, TC)
│   ├── data_sbs_ratios.py    # Ratios SBS (Portal Datos Abiertos)
│   ├── data_sbs_target.py    # Clasificaciones SBS (web scraping)
│   ├── preprocessing.py      # Consolidación y StandardScaler
│   └── model.py              # Red neuronal multi-task Keras
├── data/
│   ├── raw/                  # Datos crudos (ignorado por Git)
│   └── processed/            # Datos procesados (ignorado por Git)
└── models/                   # Modelos y scaler (ignorado por Git)
```

## Fuentes de datos

- **BCRP**: [estadisticas.bcrp.gob.pe](https://estadisticas.bcrp.gob.pe)
- **SBS Ratios**: [datosabiertos.gob.pe](https://www.datosabiertos.gob.pe)
- **SBS Clasificaciones**: [sbs.gob.pe](https://www.sbs.gob.pe/app/pu/rgd/asp/MostrarResumenClasificaciones.aspx)
