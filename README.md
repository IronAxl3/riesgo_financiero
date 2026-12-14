# Predicción de Riesgo Financiero en el Sistema Financiero Peruano (SBS)

Sistema reproducible de ingeniería de datos y Machine Learning para predecir la clasificación oficial de fortaleza financiera de la **Superintendencia de Banca, Seguros y AFP (SBS)** a un horizonte estricto de **6 meses (`h = 1 semestre`)**, cubriendo las 4 tipologías supervisadas: **Bancos**, **Financieras**, **Cajas Municipales (CMAC)** y **Cajas Rurales (CRAC)**.

---

## Integrantes

- Hiron Axl Ortega Yucra
- Cristian Josue Bernal Nuñez
- Dylan Lúcar
- Jefferson Vilcapoma

---

## Arquitectura del Proyecto

```text
riesgo_financiero/
├── app.py                              # Aplicación interactiva Streamlit (5 pestañas)
├── run_pipeline.py                     # Orquestador CLI reproducible (--step extract|clean|features|train|evaluate|all)
├── requirements.txt                    # Dependencias del entorno virtual (.venv)
├── src/
│   ├── config.py                       # Rutas, constantes y normalización de periodos
│   ├── extract/                        # Extracción oficial SBS (resumen clasificaciones, anuales) y API BCRP
│   ├── clean/                          # Catálogo maestro (homologación societaria), limpieza YTD->LTM y target SBS
│   ├── features/                       # Panel temporal (h=6m), lags, tendencias, volatilidad y tensor 3D (N, 6, 22)
│   ├── validation/                     # Splits Expanding Window y Rolling Window + fit_transform estricto por fold
│   ├── models/                         # 4 familias: Lineal/Ordinal, RandomForest, GBDT (LGBM/XGB), NN (MLP/LSTM)
│   └── evaluation/                     # Métricas de desbalanceo, QWK, transiciones, Consenso 4 Familias y figuras PNG
├── notebooks/                          # 3 notebooks ejecutados (EDA, Ingeniería Anti-Leakage y Comparación Final)
├── reports/                            # Métricas CSV/JSON, matrices de confusión, OOF, figuras PNG e INFORME_FINAL.md
└── tests/                              # Suite automatizada pytest (extracción, limpieza, anti-leakage y artefactos)
```

---

## Fuentes Públicas Oficiales

1. **Target SBS (`Resumen de Clasificaciones`):** serie histórica semestral marzo/septiembre (`2012-03` a `2026-09`, `30` cortes oficiales, `4,215` registros de 6 clasificadoras), consolidada mediante regla conservadora (peor calificación vigente por entidad/corte) en `1,368` observaciones y `6` niveles ordinales (`0: A+/A`, `1: A-`, `2: B+`, `3: B`, `4: B-`, `5: C+/C/C-/D/E`).
2. **Estados Financieros Mensuales SBS (`ESF` y `ER`):** `2010-07` a `2025-12`, con desacumulación contable `YTD -> flujo mensual -> LTM 12m` para eliminar el diente de sierra en rentabilidad y eficiencia, alcanzando **`98.13%`** de cruce exacto dentro del rango cubierto por ESF (`97.74%` en el panel de modelado `2012-03` a `2026-03`, `1,296` filas × `56` entidades).
3. **Indicadores Anuales SBS (`2012–2025`, 56 archivos `.xls`):** Ratio de Capital Global (`rcg_oficial`) integrado con rezago anual estricto (`Y-1` aplicado al año `Y`).
4. **Macroeconomía BCRP (`API REST oficial`, `2010-01` a `2026-11`):** PBI real (sin clipping del shock 2020), inflación IPC 12m, tipo de cambio, tasa de referencia monetaria y riesgo país EMBIG Perú.

---

## Instalación y Ejecución

```bash
# 1. Crear entorno virtual e instalar dependencias
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Ejecutar el pipeline completo usando caché local (sin depender de bloqueos WAF)
.venv/bin/python run_pipeline.py --step all --solo-locales

# 3. Ejecutar la suite completa de pruebas automatizadas (anti-leakage e integración)
.venv/bin/pytest -v

# 4. Lanzar el monitor interactivo Streamlit
.venv/bin/streamlit run app.py
```

### Notebooks Técnicos Ejecutados
- [01_eda_fuentes_y_limpieza.ipynb](file:///home/iron/Documentos/riesgo_financiero/notebooks/01_eda_fuentes_y_limpieza.ipynb): fuentes oficiales, auditoría de homologación, corrección `YTD -> LTM` y desbalanceo de clases.
- [02_ingenieria_y_validacion_temporal.ipynb](file:///home/iron/Documentos/riesgo_financiero/notebooks/02_ingenieria_y_validacion_temporal.ipynb): horizonte `h = 6` meses, poda de colinealidad, verificación anti-leakage y esquema `Expanding` vs. `Rolling Window`.
- [03_comparacion_modelos_y_limitaciones.ipynb](file:///home/iron/Documentos/riesgo_financiero/notebooks/03_comparacion_modelos_y_limitaciones.ipynb): resultados de las 4 familias, matrices de confusión, desagregación por tipología, trampa de persistencia y limitaciones.

---

## Resultados Out-of-Time (`2022-09` → `2026-03`, 8 folds, `n = 345`)

### Régimen A (`fundamentales`, sin historial de rating) — Alerta Temprana Pura

| Modelo | Familia | Expanding `Macro-F1` | Expanding `QWK` | Expanding `MAE Ord.` | Rolling `Macro-F1` | Rolling `QWK` | Rolling `MAE Ord.` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Consenso_4Familias` | Ensamble 4 Familias | 0.7765 | **0.9680** | 0.3093 | **0.8171** | 0.9681 | 0.2826 |
| `RandomForest` | Random Forest | **0.8090** | 0.9670 | **0.2289** | 0.8072 | **0.9686** | **0.2023** |
| `LogReg_Ordinal_FH` | Lineal/Estadístico | 0.5789 | 0.9345 | 0.3231 | 0.7375 | 0.9459 | 0.2675 |
| `LogReg_Multinomial` | Lineal/Estadístico | 0.5928 | 0.9000 | 0.4362 | 0.7133 | 0.9228 | 0.4063 |
| `LightGBM` | Gradient Boosting | 0.6176 | 0.9366 | 0.3832 | 0.7047 | 0.9359 | 0.3693 |
| `XGBoost` | Gradient Boosting | 0.6310 | 0.9332 | 0.4194 | 0.6759 | 0.9298 | 0.4168 |
| `MLP_Tabular` | Red Neuronal | 0.5943 | 0.9130 | 0.4884 | 0.6837 | 0.9335 | 0.4056 |
| `LSTM_Secuencial` | Red Neuronal | 0.5418 | 0.8678 | 0.5872 | 0.5940 | 0.9140 | 0.5249 |

### Régimen B (`completo`, con historial de rating rezagado `t-6m`/`t-12m`)

| Modelo | Familia | Expanding `Macro-F1` | Expanding `Bal. Acc.` | Expanding `QWK` | Rolling `Macro-F1` | Rolling `QWK` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `RandomForest` | Random Forest | **0.9452** | **0.9572** | **0.9953** | **0.9126** | 0.9906 |
| `Consenso_4Familias` | Ensamble 4 Familias | 0.9306 | 0.9405 | 0.9935 | 0.9112 | **0.9931** |
| `LightGBM` | Gradient Boosting | 0.9269 | 0.9425 | 0.9935 | 0.9023 | 0.9927 |
| `XGBoost` | Gradient Boosting | 0.9229 | 0.9406 | 0.9931 | 0.9098 | 0.9931 |
| `LogReg_Ordinal_FH` | Lineal/Estadístico | 0.6558 | 0.6311 | 0.9563 | 0.8147 | 0.9761 |
| `MLP_Tabular` | Red Neuronal | 0.7684 | 0.7750 | 0.9624 | 0.7728 | 0.9647 |
| `LSTM_Secuencial` | Red Neuronal | 0.7179 | 0.7566 | 0.9710 | 0.6421 | 0.9432 |
