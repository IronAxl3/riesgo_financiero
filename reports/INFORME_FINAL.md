# Informe Técnico Final — Predicción de Riesgo Financiero en el Sistema Financiero Peruano (SBS)

**Integrantes:**
- Hiron Axl Ortega Yucra
- Cristian Josue Bernal Nuñez
- Dylan Lúcar
- Jefferson Vilcapoma

---

## 1. Resumen Ejecutivo

Este proyecto implementa un sistema reproducible de aprendizaje automático para anticipar la clasificación oficial de fortaleza financiera publicada por la **Superintendencia de Banca, Seguros y AFP (SBS)** en el Perú con un horizonte estricto de **6 meses (`h = 1 semestre`)**. Abarca exclusivamente las cuatro tipologías reguladas de intermediación financiera con cobertura de depósitos: **Bancos**, **Financieras**, **Cajas Municipales de Ahorro y Crédito (CMAC)** y **Cajas Rurales de Ahorro y Crédito (CRAC)**.

A diferencia de enfoques basados en reglas sintéticas o cortes aleatorios, el sistema se construyó sobre **clasificaciones históricas reales de la SBS** (`2012-03` a `2026-09`, 30 cortes semestrales), **estados financieros oficiales mensuales** (`2010-07` a `2025-12`), **reportes anuales de Ratio de Capital Global** (`2012–2025`) y **series macroeconómicas oficiales del BCRP** (`2010-01` a `2026-11`), garantizando cero fuga de datos mediante validación temporal hacia adelante (`Expanding Window` y `Rolling Window`).

---

## 2. Fuentes de Datos Oficiales y Homologación Societaria

| Fuente | Cobertura | Registros / Detalle | Uso en el Pipeline |
| :--- | :--- | :--- | :--- |
| SBS Resumen de Clasificaciones | `2012-03` → `2026-09` (`30` cortes) | `4,215` filas brutas (`6` clasificadoras) → `1,368` consolidadas (`57` entidades) | Variable objetivo real (`sbs_target_clean.parquet`) |
| SBS Estados Financieros (`ESF` / `ER`) | `2010-07` → `2025-12` (`186` meses) | `8,892` filas mensuales limpias (`62` entidades) | Ratios microeconómicos LTM (`sbs_financials_clean.parquet`) |
| SBS Indicadores Anuales (56 `.xls`) | `2012` → `2025` | `618` registros anuales (`0.00%` NaN en `rcg_pct`) | `rcg_oficial` con rezago estricto `Y-1 -> Y` |
| API REST BCRP | `2010-01` → `2026-11` (`203` meses) | `pbi_real` (sin clipping), `inflacion_ipc`, `tipo_cambio`, `tasa_referencia`, `embig_peru` | Variables macroeconómicas (`bcrp_macro.parquet`) |

### Homologación y Correcciones Contables Clave
- **Catálogo maestro (`src/clean/entity_catalog.py`):** se consolidaron `251` nombres crudos en `63` identificadores canónicos (`reports/auditoria_homologacion.csv`, `0` entidades no reconocidas), unificando continuidades societarias (`Banco HSBC -> Banco GNB`, `Banco Financiero -> Banco Pichincha`, `Banco Azteca -> Alfin Banco`, `Compartamos Financiera -> Compartamos Banco`, `Crediscotia -> Santander Consumer`, `Financiera Uno -> Financiera Oh!`, `CRAC Credinka -> Financiera Credinka`) y excluyendo EDPYMEs, empresas de seguros, factoring, leasing y entidades estatales fuera del alcance.
- **Tasa de cruce real:** `98.13%` dentro del rango cubierto por los EE.FF. (`2012-03..2025-09`) y `97.74%` en el panel modelado hasta `2026-03` (`1,296` de `1,326` observaciones; única entidad sin presencia en ESF/ER: `FINANCIERA_SURGIR`).
- **Corrección YTD → LTM (12 meses móviles):** las cuentas del Estado de Resultados de la SBS acumulan saldo dentro del año calendario. Se desacumuló primero el flujo mensual y se sumaron 12 meses móviles (`roe_ltm`, `roa_ltm`, `eficiencia_operativa_ltm`), eliminando el artefacto de diente de sierra entre enero y diciembre (verificado en BCP 2024: `20.54%` en enero, `19.92%` en junio y `22.23%` en diciembre).
- **Consolidación multi-clasificadora:** ante múltiples clasificadoras vigentes en un corte, se adoptó la **regla conservadora** (`rating_conservador`, peor calificación ordinal entre las agencias activas).

---

## 3. Ingeniería de Características, Target y Control Anti-Leakage

- **Horizonte explícito (`h = 6 meses`):** para predecir `periodo_target = t`, toda variable financiera SBS, macro BCRP o historial de rating proviene de `fecha <= t - 6 meses`. El `100%` de las `1,296` filas cumple `periodo_target - fecha_corte_features == 6` meses (`tests/test_no_leakage.py`).
- **Poda de colinealidad de escala:** se eliminaron los lags redundantes `tamano_log_activo_lag3m/6m/12m`, conservando `tamano_log_activo_lag0`, `tamano_log_creditos_lag0` y las tasas de crecimiento (`crec_activos_3m/6m/12m`, `crec_creditos_3m/6m/12m`). Con ello se obtuvieron **`100` variables fundamentales** (Régimen A) y **`104` variables completas** (Régimen B, sumando `rating_prev_1`, `rating_prev_2`, `delta_rating_prev`, `es_downgrade_prev`), además del tensor secuencial `X_seq_raw.npy` `(1296, 6, 22)`.
- **Agrupación ordinal del target (`6` clases, `target_model`):** dado el bajo soporte en las colas extremas (`E`: 5 obs.), se definieron 6 niveles ordinales monotónicos: `0: A+/A` (`353`, `27.24%`), `1: A-` (`159`, `12.27%`), `2: B+` (`175`, `13.50%`), `3: B` (`100`, `7.72%`), `4: B-` (`172`, `13.27%`) y `5: C+/C/C-/D/E` (`337`, `26.00%`).
- **Preprocesamiento por fold:** `SimpleImputer(median)`, `StandardScaler`, `PCA(n_components=0.95)` en `MLP_Tabular`, `TemperatureScaling` en `RandomForest` y `EarlyStopping` se ajustan exclusivamente sobre la partición pasada de cada fold temporal.

---

## 4. Resultados Empíricos (8 Folds Out-of-Time: `2022-09` → `2026-03`, `n = 345`)

### 4.1 Tabla Global Completa (Matriz 2×2: Esquema × Régimen)

| Esquema | Régimen | Modelo | Familia | `macro_f1` | `bal_acc` | `QWK` | `roc_auc` | `pr_auc` | `mae_ord` | `dg_rec` |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `expanding` | `completo` | `RandomForest` | Random Forest | **0.9452** | **0.9572** | **0.9953** | **0.9930** | **0.9399** | **0.0644** | 0.00 |
| `expanding` | `completo` | `Consenso_4Familias` | Ensamble 4 Familias | 0.9306 | 0.9405 | 0.9935 | 0.9926 | 0.9247 | 0.1145 | 0.00 |
| `expanding` | `completo` | `LightGBM` | Gradient Boosting | 0.9269 | 0.9425 | 0.9935 | 0.9887 | 0.9285 | 0.1046 | 0.00 |
| `expanding` | `completo` | `XGBoost` | Gradient Boosting | 0.9229 | 0.9406 | 0.9931 | 0.9909 | 0.9364 | 0.1209 | 0.00 |
| `expanding` | `completo` | `MLP_Tabular` | Red Neuronal | 0.7684 | 0.7750 | 0.9624 | 0.9685 | 0.8154 | 0.2608 | 0.50 |
| `expanding` | `completo` | `LSTM_Secuencial` | Red Neuronal | 0.7179 | 0.7566 | 0.9710 | 0.9662 | 0.7782 | 0.2138 | 0.50 |
| `expanding` | `completo` | `LogReg_Multinomial` | Lineal/Estadístico | 0.6591 | 0.6627 | 0.9605 | 0.9495 | 0.7383 | 0.3074 | 0.50 |
| `expanding` | `completo` | `LogReg_Ordinal_FH` | Lineal/Estadístico | 0.6558 | 0.6311 | 0.9563 | 0.8884 | 0.7501 | 0.2545 | 0.50 |
| `expanding` | `fundamentales` | `RandomForest` | Random Forest | **0.8090** | **0.8081** | 0.9670 | **0.9782** | **0.8736** | **0.2289** | **1.00** |
| `expanding` | `fundamentales` | `Consenso_4Familias` | Ensamble 4 Familias | 0.7765 | 0.7749 | **0.9680** | 0.9721 | 0.8366 | 0.3093 | **1.00** |
| `expanding` | `fundamentales` | `XGBoost` | Gradient Boosting | 0.6310 | 0.6441 | 0.9332 | 0.9338 | 0.6644 | 0.4194 | **1.00** |
| `expanding` | `fundamentales` | `LightGBM` | Gradient Boosting | 0.6176 | 0.6323 | 0.9366 | 0.9346 | 0.6635 | 0.3832 | **1.00** |
| `expanding` | `fundamentales` | `MLP_Tabular` | Red Neuronal | 0.5943 | 0.6047 | 0.9130 | 0.9225 | 0.6211 | 0.4884 | 0.50 |
| `expanding` | `fundamentales` | `LogReg_Multinomial` | Lineal/Estadístico | 0.5928 | 0.5933 | 0.9000 | 0.9172 | 0.6349 | 0.4362 | 0.50 |
| `expanding` | `fundamentales` | `LogReg_Ordinal_FH` | Lineal/Estadístico | 0.5789 | 0.5823 | 0.9345 | 0.9051 | 0.6616 | 0.3231 | 0.50 |
| `expanding` | `fundamentales` | `LSTM_Secuencial` | Red Neuronal | 0.5418 | 0.5900 | 0.8678 | 0.8996 | 0.5933 | 0.5872 | 0.50 |
| `rolling` | `completo` | `RandomForest` | Random Forest | **0.9126** | 0.9101 | 0.9906 | **0.9939** | **0.9528** | **0.0769** | 0.50 |
| `rolling` | `completo` | `Consenso_4Familias` | Ensamble 4 Familias | 0.9112 | 0.9191 | **0.9931** | 0.9921 | 0.9390 | 0.1248 | 0.50 |
| `rolling` | `completo` | `XGBoost` | Gradient Boosting | 0.9098 | **0.9365** | **0.9931** | 0.9922 | 0.9391 | 0.1495 | 0.00 |
| `rolling` | `completo` | `LightGBM` | Gradient Boosting | 0.9023 | 0.9222 | 0.9927 | 0.9925 | 0.9333 | 0.1032 | 0.50 |
| `rolling` | `completo` | `LogReg_Ordinal_FH` | Lineal/Estadístico | 0.8147 | 0.8176 | 0.9761 | 0.9723 | 0.8516 | 0.1603 | 0.50 |
| `rolling` | `completo` | `MLP_Tabular` | Red Neuronal | 0.7728 | 0.7777 | 0.9647 | 0.9744 | 0.8288 | 0.2364 | 0.00 |
| `rolling` | `completo` | `LogReg_Multinomial` | Lineal/Estadístico | 0.7349 | 0.7578 | 0.9528 | 0.9513 | 0.7408 | 0.3118 | 0.50 |
| `rolling` | `completo` | `LSTM_Secuencial` | Red Neuronal | 0.6421 | 0.6725 | 0.9432 | 0.9394 | 0.7175 | 0.3286 | 0.50 |
| `rolling` | `fundamentales` | `Consenso_4Familias` | Ensamble 4 Familias | **0.8171** | **0.8236** | 0.9681 | 0.9811 | 0.8624 | 0.2826 | **1.00** |
| `rolling` | `fundamentales` | `RandomForest` | Random Forest | 0.8072 | 0.8082 | **0.9686** | **0.9837** | **0.8916** | **0.2023** | **1.00** |
| `rolling` | `fundamentales` | `LogReg_Ordinal_FH` | Lineal/Estadístico | 0.7375 | 0.7486 | 0.9459 | 0.9416 | 0.7552 | 0.2675 | 0.50 |
| `rolling` | `fundamentales` | `LogReg_Multinomial` | Lineal/Estadístico | 0.7133 | 0.7572 | 0.9228 | 0.9408 | 0.7210 | 0.4063 | 0.50 |
| `rolling` | `fundamentales` | `LightGBM` | Gradient Boosting | 0.7047 | 0.7151 | 0.9359 | 0.9530 | 0.7448 | 0.3693 | **1.00** |
| `rolling` | `fundamentales` | `MLP_Tabular` | Red Neuronal | 0.6837 | 0.7083 | 0.9335 | 0.9496 | 0.7562 | 0.4056 | 0.50 |
| `rolling` | `fundamentales` | `XGBoost` | Gradient Boosting | 0.6759 | 0.6882 | 0.9298 | 0.9484 | 0.7186 | 0.4168 | **1.00** |
| `rolling` | `fundamentales` | `LSTM_Secuencial` | Red Neuronal | 0.5940 | 0.6395 | 0.9140 | 0.9084 | 0.6428 | 0.5249 | 0.50 |

### 4.2 Desagregación por Tipología (`Macro-F1`, `Fundamentales`)

| Tipología (`n` OOF) | Esquema | `RandomForest` | `Consenso_4Familias` | `LightGBM` | `LogReg_Ordinal_FH` | `MLP_Tabular` | `LSTM_Secuencial` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Banco** (`146`) | `expanding` | 0.5790 | **0.6882** | 0.4968 | 0.5221 | 0.5633 | 0.4592 |
| **Banco** (`146`) | `rolling` | 0.6459 | 0.6312 | **0.7182** | 0.5776 | 0.5528 | 0.4720 |
| **Financiera** (`64`) | `expanding` | **0.8040** | 0.7749 | 0.5742 | 0.7124 | 0.5152 | 0.2985 |
| **Financiera** (`64`) | `rolling` | 0.7576 | **0.7707** | 0.5155 | 0.6647 | 0.4896 | 0.3870 |
| **Caja Municipal** (`92`) | `expanding` | **0.6145** | 0.5826 | 0.4862 | 0.4022 | 0.5714 | 0.4733 |
| **Caja Municipal** (`92`) | `rolling` | **0.6905** | 0.6201 | 0.5604 | 0.5710 | 0.4978 | 0.4288 |
| **Caja Rural** (`43`) | `expanding` | 0.7569 | **0.7952** | 0.7152 | 0.5428 | 0.5185 | 0.5498 |
| **Caja Rural** (`43`) | `rolling` | 0.8413 | **0.8444** | **0.8444** | 0.6514 | 0.7603 | 0.7499 |

---

## 5. Hallazgos Metodológicos Clave

1. **La Trampa de Persistencia (Régimen B) vs. Alerta Temprana (Régimen A):** en el tramo OOF `2022-09..2026-03`, el `97.10%` de las observaciones conservó el nivel del semestre previo (solo `2` downgrades y `7` upgrades reales). Aunque el Régimen B (`completo`) alcanza `macro_f1 = 0.9452`, los árboles replican la inercia de `rating_prev_1` y obtienen `downgrade_recall = 0.00%`. Por contraste, en el **Régimen A (`fundamentales`)**, `RandomForest`, `LightGBM`, `XGBoost` y `Consenso_4Familias` detectan el **`100%` de los *downgrades*** únicamente con indicadores financieros y macroeconómicos.
2. **Cambio Estructural Post-COVID (`Rolling` vs. `Expanding`):** restringir la memoria de entrenamiento a los últimos 10 semestres (`Rolling Window`, ver [comparativa_expanding_vs_rolling.png](file:///home/iron/Documentos/riesgo_financiero/reports/figures/comparativa_expanding_vs_rolling.png)) mejora significativamente a `LogReg_Ordinal_FH` (`0.5789 -> 0.7375`), `MLP_Tabular` (`0.5943 -> 0.6837`), `LightGBM` (`0.6176 -> 0.7047`) y eleva al `Consenso_4Familias` a `0.8171` al evitar relaciones pre-2017 menos representativas del ciclo reciente.
3. **Impacto de las Mejoras Quirúrgicas:**
   - **Poda de colinealidad:** las 10 variables más importantes de `RandomForest` (`fundamentales`) pasaron a reflejar tamaño actual (`tamano_log_creditos_lag0`, `tamano_log_activo_lag0`), dolarización (`dolarizacion_creditos_lag0`, `dolarizacion_depositos_lag0`), eficiencia (`eficiencia_operativa_ltm_lag0`) y riesgo crediticio (`morosidad_lag0`, `morosidad_lag12m`, `cobertura_provisiones_lag0/lag3m`, `ratio_cobranza_judicial_lag0`).
   - **Calibración temporal en `RandomForest`:** `TemperatureScaling` sobre la validación interna temporal redujo el `mae_ordinal` de `0.4821` a `0.2289` (en `fundamentales`) y de `0.3367` a `0.0644` (en `completo`), mejorando también el `macro_f1`.
   - **Recuperación de `MLP_Tabular`:** `PCA(0.95)` dentro del fold + `LayerNormalization` + `AdamW/CosineDecay` elevó `macro_f1` en `expanding/fundamentales` de `0.4740` a `0.5943` (y a `0.6837` en `rolling/fundamentales`), multiplicando por `4x` el recall en Clase 4 (`B-`: `0.05 -> 0.20..0.25`) y duplicando Clase 3 (`B`: `0.23 -> 0.46..0.85`).

---

## 6. Limitaciones Prácticas

- **Desfase de cobertura en el último corte:** las clasificaciones SBS llegan hasta `2026-09`, mientras los estados financieros mensuales (`ESF`/`ER`) cierran en `2025-12`, limitando el horizonte predictivo efectivo del panel a `2026-03`.
- **Bajo soporte en clases intermedias OOF:** durante `2022-09..2026-03`, las clases `B` (`n = 13`) y `B-` (`n = 20`) concentran pocas observaciones de prueba, generando mayor varianza en recall por clase para modelos paramétricos.
- **Rezago del RCG oficial:** el Ratio de Capital Global proviene de los anexos anuales de diciembre (`Y-1 -> Y`) para evitar fuga de datos, por lo que choques intra-anuales de patrimonio regulatorio se capturan vía `patrimonio_activo` mensual.
- **Automatización web SBS:** el portal `MostrarResumenClasificaciones.aspx` emplea protección WAF Imperva Incapsula, por lo que la actualización futura de nuevos cortes semestrales requiere descarga local asistida en navegador hacia `data/raw/sbs_clasificaciones/`.
