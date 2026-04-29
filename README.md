# Customer Churn Analysis — Sector Telco

> **Caso de estudio profesional.** Diagnóstico estadístico + modelo predictivo + recomendaciones cuantificadas en ARR sobre el dataset público IBM Telco Customer Churn (7,043 clientes, 21 variables).

[![Python](https://img.shields.io/badge/Python-3.12-blue)]()
[![License](https://img.shields.io/badge/License-MIT-green)]()
[![Status](https://img.shields.io/badge/Status-Completado-success)]()

---

## Tabla de contenidos

1. [Resumen ejecutivo](#resumen-ejecutivo)
2. [Problema de negocio](#problema-de-negocio)
3. [Datos](#datos)
4. [Metodología](#metodología)
5. [Hallazgos clave](#hallazgos-clave)
6. [Modelo y resultados](#modelo-y-resultados)
7. [Recomendaciones cuantificadas](#recomendaciones-cuantificadas)
8. [Estructura del repositorio](#estructura-del-repositorio)
9. [Cómo reproducir el análisis](#cómo-reproducir-el-análisis)
10. [Stack técnico y decisiones de diseño](#stack-técnico-y-decisiones-de-diseño)
11. [Limitaciones y trabajo futuro](#limitaciones-y-trabajo-futuro)
12. [Autor](#autor)

---

## Resumen ejecutivo

Una empresa de telecomunicaciones pierde el **26.5 % de sus clientes anualmente**, lo que representa **$1.67 M en ARR en riesgo** (30.5 % de los ingresos recurrentes anuales totales de $5.47 M). El análisis identifica un **segmento prioritario de ~700 clientes** (10 % de la base) que concentra el **28 % de todos los churners** y propone un programa de retención dirigida con potencial de retener entre **$107 K y $322 K** anuales en ARR.

El modelo predictivo (regresión logística con regularización L2) logra **AUC = 0.84** sobre datos no vistos y, al threshold óptimo F2, captura el **91 % de los churners reales** del test set. Los odds ratios con IC 95 % bootstrap permiten interpretar cada factor en términos de negocio.

> 📄 **[Memo ejecutivo de 1 página](reports/executive_memo.md)** para lectura rápida por parte de un stakeholder no técnico.

---

## Problema de negocio

El área de retención de clientes necesita responder tres preguntas operativas:

1. **¿Quiénes son los clientes que cancelan y por qué?** Diagnóstico estadístico de los factores asociados al churn.
2. **¿Cómo identificarlos antes de la cancelación?** Modelo predictivo que ranquee a los clientes por riesgo.
3. **¿Cuánto se puede retener interviniendo?** Cuantificación del impacto en ARR (Annual Recurring Revenue) bajo distintos supuestos de efectividad de la intervención.

El proyecto entrega un repositorio completo —análisis exploratorio, modelo, código reusable, queries SQL y documentación ejecutiva— con todas las cifras reproducibles desde el dataset crudo.

---

## Datos

**Fuente:** [IBM Telco Customer Churn dataset](https://github.com/IBM/telco-customer-churn-on-icp4d) (espejo oficial de IBM en GitHub). Referencia adicional en [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn).

**Dimensiones:** 7,043 clientes × 21 variables.

**Variable objetivo:** `Churn` (binaria: Yes/No). **Tasa global: 26.54 %** (IC Wilson 95 %: 25.52 % – 27.58 %).

**Tipos de variables:**
- **Demográficas:** `gender`, `SeniorCitizen`, `Partner`, `Dependents`.
- **Cuenta y contrato:** `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`.
- **Servicios:** `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`.
- **Cargos:** `MonthlyCharges`, `TotalCharges`.

**Calidad de datos:** dataset sin duplicados, sin valores faltantes con la única excepción de 11 filas con `TotalCharges` en blanco —todas con `tenure = 0`, es decir, clientes nuevos sin facturación—. Se imputaron a 0 por consistencia semántica.

---

## Metodología

El análisis se estructura en cinco fases reproducibles, cada una documentada en su propio notebook:

| Notebook | Fase | Contenido |
|---|---|---|
| `00_setup.ipynb` | Setup | Descarga, carga y validación del dataset crudo. |
| `01_eda.ipynb` | EDA | Análisis univariado, pruebas de hipótesis bivariadas, drill-downs. |
| `02_preprocessing.ipynb` | Preprocesamiento | Limpieza, feature engineering, encoding, split estratificado. |
| `03_modeling.ipynb` | Modelado | Pipeline + CV + comparativos + odds ratios bootstrap + threshold óptimo. |
| `04_business_insights.ipynb` | Insights | Segmentación por decil, análisis what-if, 3 recomendaciones cuantificadas. |

**Decisiones metodológicas clave:**

- **Tamaños de efecto antes que p-valores.** Con n = 7,043, casi cualquier diferencia es estadísticamente significativa. Se reportan Cramér's V (categóricas) y Cohen's d (numéricas) para distinguir lo *grande* de lo *meramente significativo*.
- **Pruebas no paramétricas justificadas.** D'Agostino-Pearson rechaza normalidad en las tres variables numéricas → Mann-Whitney U en lugar de t-test.
- **Eliminación empírica de colinealidad estructural.** Se detectaron 7 columnas con correlación perfecta (\|r\| = 1.000) que se eliminaron del feature set para preservar la interpretabilidad de los odds ratios.
- **Regresión logística como modelo principal**, comparada con Random Forest y Gradient Boosting como sanity check. La diferencia en AUC entre los tres es < 0.005 → la logística es defendible por interpretabilidad.
- **IC bootstrap (1,000 resamples)** para los odds ratios, robusto a la correlación residual entre features.
- **F2-score** como métrica de optimización del threshold (recall pondera 2× precision), reflejando la asimetría costo-beneficio del problema de retención.

---

## Hallazgos clave

### 1. Tres factores estructurales explican la mayor parte del riesgo

El ranking de Cramér's V identifica los predictores más fuertes. Las dos primeras variables (`Contract` e `InternetService`) capturan el patrón central; `gender` y `PhoneService` no muestran asociación significativa.

![Ranking de Cramér's V](reports/figures/06_cramers_v_ranking.png)

### 2. La antigüedad del cliente predice el churn de forma monotónica

Cohen's d = 0.85 (efecto grande). La tasa de churn cae del 53 % en los primeros 6 meses al 9.5 % después de 4 años.

![Tasa de churn por bucket de tenure](reports/figures/05_churn_by_tenure_bucket.png)

### 3. El segmento más extremo es Month-to-month + Fiber optic

El cruce de los dos factores estructurales más relevantes identifica un segmento con **54.6 % de churn** (n = 2,128, el 30 % de la base). Los contratos largos prácticamente eliminan el churn (≤ 2.8 %).

![Heatmap Contract × InternetService](reports/figures/07_heatmap_contract_internet.png)

### 4. El modelo logístico discrimina con efectividad práctica

AUC ≈ 0.84 en CV y test. La curva de captura acumulada muestra que interviniendo sobre el top 30 % de clientes ranqueados por riesgo, se captura el 67 % de los churners reales.

![Lift chart](reports/figures/14_lift_chart.png)

### 5. Los odds ratios cuantifican efectos en términos interpretables

Forest plot con IC 95 % bootstrap (1,000 resamples). Los efectos más fuertes (Contract, tenure, InternetService, PaymentMethod) son consistentes con los hallazgos del EDA, dándole coherencia al análisis.

![Odds ratios](reports/figures/12_odds_ratios.png)

---

## Modelo y resultados

### Comparativo de modelos en CV (5-fold estratificada)

| Modelo | AUC-ROC | Precision | Recall | F1 | F2 |
|---|---|---|---|---|---|
| Baseline (DummyClassifier) | 0.500 | 0.000 | 0.000 | 0.000 | 0.000 |
| **Logistic Regression (principal)** | **0.844** | 0.521 | 0.794 | 0.629 | 0.719 |
| Random Forest | 0.843 | 0.564 | 0.732 | 0.637 | — |
| Gradient Boosting | 0.842 | 0.664 | 0.526 | 0.587 | — |

**La diferencia en AUC entre los tres modelos es < 0.005**, lo que justifica usar la regresión logística como modelo principal: igual performance + interpretabilidad mediante odds ratios.

### Performance final sobre el test set (n = 1,409)

| Métrica | CV @ 0.500 | Test @ 0.500 | Test @ **0.335 (óptimo F2)** |
|---|---|---|---|
| AUC-ROC | 0.844 | 0.839 | 0.839 |
| Recall | 0.794 | 0.775 | **0.912** |
| Precision | 0.521 | 0.508 | 0.442 |
| F2 | 0.719 | 0.702 | **0.752** |

Diferencia CV vs test < 0.02 → no hay overfitting significativo. Al threshold óptimo F2, el modelo captura **341 de 374 churners reales** del test (91.2 %), a costa de **431 falsas alarmas**.

![Matrices de confusión](reports/figures/11_confusion_matrices.png)

### Nota técnica documentada

El uso de `class_weight='balanced'` distorsiona la **calibración** de las probabilidades absolutas (proba media OOF ≈ 0.41 vs base rate 0.27). El **ranking** sí es robusto, que es lo que se usa en las recomendaciones (segmentación por decil).

---

## Recomendaciones cuantificadas

| # | Recomendación | Tamaño del target | ARR retenido (escenario base) | Riesgo del supuesto |
|---|---|---|---|---|
| **1** | **Retención dirigida sobre el segmento L3** (top decil ∩ Month-to-month + Fiber optic) | 692 clientes | **$215 K** (p = 40 %) | Bajo — modelo entrenado y validado |
| 2 | Migración Month-to-month (tenure 6–24m) → contrato anual con descuento | 1,413 clientes | $71 K (migración 20 %) | Medio — parte del efecto puede ser selección |
| 3 | Migración Electronic check → pago automático | 2,365 clientes | $127 K (migración 20 %) | Medio — posible confound demográfico |

**Las efectividades (p) son supuestos basados en benchmarks típicos de campañas de retención telco, no datos del análisis.**

### Análisis what-if — segmento prioritario L3

![ARR retenido bajo escenarios](reports/figures/15_what_if_scenarios.png)

| Escenario | Efectividad p | ARR retenido (USD anual) |
|---|---|---|
| Pesimista | 20 % | **$107,368** |
| Base | 40 % | **$214,736** |
| Optimista | 60 % | **$322,105** |

---

## Estructura del repositorio

```
customer-churn-telco/
├── README.md                       ← este archivo
├── LICENSE                         ← MIT
├── requirements.txt                ← versiones fijadas para reproducibilidad
├── .gitignore
│
├── data/
│   ├── raw/
│   │   └── telco_churn.csv         ← dataset original (970 KB)
│   └── processed/                  ← generados por 02_preprocessing.ipynb
│       ├── X_train.csv  X_test.csv
│       ├── y_train.csv  y_test.csv
│       ├── meta_train.csv  meta_test.csv
│       ├── test_predictions.csv    ← generado por 03_modeling.ipynb
│       └── odds_ratios.csv         ← generado por 03_modeling.ipynb
│
├── notebooks/
│   ├── 00_setup.ipynb              ← carga y validación del dataset
│   ├── 01_eda.ipynb                ← EDA con pruebas estadísticas
│   ├── 02_preprocessing.ipynb      ← limpieza y feature engineering
│   ├── 03_modeling.ipynb           ← modelado, evaluación, odds ratios
│   └── 04_business_insights.ipynb  ← segmentación + recomendaciones cuantificadas
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py              ← carga, validación, descarga
│   ├── preprocessing.py            ← cleaning, feature engineering, encoding
│   └── modeling.py                 ← pipelines, evaluación, bootstrap, threshold
│
├── reports/
│   ├── executive_memo.md           ← memo ejecutivo de 1 página
│   └── figures/                    ← 15 figuras exportadas (PNG, 150 dpi)
│
└── sql/
    └── exploratory_queries.sql     ← 7 queries idiomáticas (CTEs, window functions)
```

---

## Cómo reproducir el análisis

### Requisitos previos

- **Python 3.12 o superior**
- **Git** para clonar el repositorio
- ~50 MB de espacio en disco para datos derivados
- ~2 minutos de tiempo de cómputo total (5 notebooks)

### Paso a paso

```bash
# 1. Clonar el repositorio
git clone https://github.com/juangelduque/customer-churn-telco.git
cd customer-churn-telco

# 2. Crear entorno virtual e instalar dependencias
python3 -m venv venv
source venv/bin/activate            # En Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Lanzar Jupyter
jupyter notebook
```

### Ejecutar los notebooks en orden

1. `notebooks/00_setup.ipynb` — verifica el dataset (descarga si falta).
2. `notebooks/01_eda.ipynb` — análisis exploratorio y pruebas estadísticas.
3. `notebooks/02_preprocessing.ipynb` — genera `data/processed/{X,y,meta}_{train,test}.csv`.
4. `notebooks/03_modeling.ipynb` — entrena el modelo y genera `test_predictions.csv`, `odds_ratios.csv`. **(~60s por el bootstrap)**
5. `notebooks/04_business_insights.ipynb` — segmentación, what-if, recomendaciones.

Cada notebook se ejecuta de principio a fin sin intervención manual y reescribe sus propias salidas.

### Ejecutar las queries SQL

```bash
# Crear la base SQLite y cargar las dos tablas necesarias
python3 -c "
import sqlite3, pandas as pd
df = pd.read_csv('data/raw/telco_churn.csv')
df['TotalCharges'] = pd.to_numeric(
    df['TotalCharges'].str.strip(), errors='coerce'
).fillna(0)
conn = sqlite3.connect('telco.db')
df.to_sql('telco_churn', conn, index=False, if_exists='replace')
pd.read_csv('data/processed/test_predictions.csv').to_sql(
    'test_predictions', conn, index=False, if_exists='replace'
)
print('Base lista: telco.db')
"

# Ejecutar el archivo SQL
sqlite3 telco.db < sql/exploratory_queries.sql
```

---

## Stack técnico y decisiones de diseño

**Lenguajes:** Python 3.12, SQL (SQLite ≥ 3.25).

**Análisis y modelado:**
- `pandas`, `numpy`, `scipy`, `statsmodels` — análisis estadístico y pruebas de hipótesis.
- `scikit-learn` — pipeline (StandardScaler + LogisticRegression con L2), validación cruzada estratificada, comparativos.

**Visualización:** `matplotlib`, `seaborn`. 15 figuras exportadas a 150 dpi para uso en reportes.

**Entorno:** Jupyter Notebook (5 notebooks numerados, ejecutables en orden).

**Decisiones de diseño documentadas:**

| Decisión | Justificación |
|---|---|
| Regresión logística como modelo principal | Comparativos (RF, GBM) dan AUC < 0.005 superior. Interpretabilidad gana. |
| `class_weight='balanced'` sin SMOTE | Preserva calibración relativa; SMOTE distorsionaría el ranking. |
| Eliminación de 7 dummies perfectamente colineales | Verificado empíricamente \|r\| = 1.000. Preserva interpretabilidad de los OR. |
| Eliminación de `TotalCharges` del modelo | r = 0.83 con tenure (es producto matemático). Preservada en `meta` para análisis de negocio. |
| Mantener `gender`, `PhoneService` en el modelo | Son no significativas — el modelo lo confirma con CI que incluye 1.0. Más auditable que filtrar a priori. |
| F2-score para threshold | Refleja asimetría de retención: falso negativo > falso positivo en costo. |
| Bootstrap para CI de odds ratios | Robusto a colinealidad residual; más honesto que Wald bajo regularización. |
| StandardScaler dentro del Pipeline (no en preprocessing.py) | Evita data leakage: scaler ajustado solo dentro de cada fold. |

---

## Limitaciones y trabajo futuro

**Limitaciones del análisis:**

- Las cifras de ARR son sobre un **snapshot estático**, no sobre proyecciones futuras.
- Los **escenarios de efectividad (p = 20 %, 40 %, 60 %) son supuestos** basados en benchmarks típicos, no datos del análisis. Su rango refleja incertidumbre genuina.
- Las recomendaciones 2 y 3 asumen **causalidad parcial** entre Contract → Churn y PaymentMethod → Churn. Los datos son observacionales; parte del efecto puede ser selección. **Tests A/B son necesarios** para validar.
- El modelo se entrenó con `class_weight='balanced'`, que distorsiona la calibración de probabilidades absolutas. El ranking (que es lo que se usa) es robusto.

**Trabajo futuro recomendado:**

1. **Piloto A/B sobre el segmento L3** (3–6 meses) para reemplazar los supuestos de efectividad por mediciones reales.
2. **Diseño experimental** para validar el supuesto causal de las recomendaciones 2 y 3.
3. **Refresh trimestral del modelo** con monitoreo del lift del top decil como KPI operativo. Si el lift cae debajo de 2.0× → re-entrenamiento.
4. **Calibración de probabilidades** con `CalibratedClassifierCV` si en algún momento se requiere usar probabilidades absolutas (no solo ranking).

---

## Autor

**Juan Angel Duque Lara**
Estudiante de Física — Universidad Nacional de Colombia
Certificaciones: Google Data Analytics Professional · Power BI

🔗 [LinkedIn](https://linkedin.com/in/juangelduque) · [GitHub](https://github.com/juangelduque)

---

## Licencia

Distribuido bajo licencia MIT. Ver [`LICENSE`](LICENSE).
