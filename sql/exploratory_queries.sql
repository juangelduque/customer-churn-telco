-- =============================================================================
-- exploratory_queries.sql
-- Customer Churn Analysis — IBM Telco Dataset
--
-- Conjunto de 7 consultas SQL idiomáticas que replican y extienden los
-- hallazgos del análisis exploratorio (notebook 01_eda.ipynb), del modelado
-- (notebook 03_modeling.ipynb) y del análisis de negocio (notebook
-- 04_business_insights.ipynb), usando exclusivamente SQL sobre SQLite.
--
-- Dialecto: SQLite >= 3.25 (window functions, CTEs).
--
-- Tablas requeridas:
--   - telco_churn       : dataset crudo desde data/raw/telco_churn.csv
--   - test_predictions  : predicciones del modelo desde
--                         data/processed/test_predictions.csv
--
-- Carga rápida (Python, snippet de ejemplo):
--   import sqlite3, pandas as pd
--   conn = sqlite3.connect('telco.db')
--   df = pd.read_csv('data/raw/telco_churn.csv')
--   df['TotalCharges'] = pd.to_numeric(
--       df['TotalCharges'].str.strip(), errors='coerce'
--   ).fillna(0)
--   df.to_sql('telco_churn', conn, index=False, if_exists='replace')
--   pd.read_csv('data/processed/test_predictions.csv').to_sql(
--       'test_predictions', conn, index=False, if_exists='replace')
--
-- Cada query está documentada con su propósito y el resultado esperado
-- (verificado contra los notebooks de análisis).
-- =============================================================================


-- -----------------------------------------------------------------------------
-- QUERY 1 — Tasa de churn global con conteos absolutos
--
-- Replica el hallazgo central del EDA: la base completa tiene 7,043 clientes
-- y una tasa de churn del 26.54 %.
-- -----------------------------------------------------------------------------
SELECT
    COUNT(*)                                              AS total_customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)        AS churners,
    SUM(CASE WHEN Churn = 'No'  THEN 1 ELSE 0 END)        AS retained,
    ROUND(
        100.0 * AVG(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0.0 END), 2
    )                                                     AS churn_rate_pct
FROM telco_churn;
-- Resultado esperado:
--   total_customers=7043, churners=1869, retained=5174, churn_rate_pct=26.54


-- -----------------------------------------------------------------------------
-- QUERY 2 — Churn por tipo de contrato, con peso del segmento y lift vs base
--
-- Demuestra:
--   - Subconsulta correlacionada vía CTE (base_rate).
--   - Window function (SUM OVER ()) para calcular % del total sin segundo pase.
--
-- Confirma el hallazgo del EDA: contratos month-to-month tienen lift 1.61
-- (60 % por encima de la tasa base), mientras que los de dos años tienen
-- lift 0.11 (89 % por debajo).
-- -----------------------------------------------------------------------------
WITH base_rate AS (
    SELECT AVG(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0.0 END) AS p
    FROM telco_churn
)
SELECT
    Contract,
    COUNT(*)                                                       AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2)             AS pct_of_base,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)                 AS churners,
    ROUND(
        100.0 * AVG(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0.0 END), 2
    )                                                              AS churn_pct,
    ROUND(
        AVG(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0.0 END)
        / (SELECT p FROM base_rate), 2
    )                                                              AS lift_vs_base
FROM telco_churn
GROUP BY Contract
ORDER BY churn_pct DESC;


-- -----------------------------------------------------------------------------
-- QUERY 3 — Heatmap Contract × InternetService
--
-- Replica la figura 07 del EDA. El segmento más extremo identificado por el
-- análisis es Month-to-month + Fiber optic, con churn del 54.61 % y 2,128
-- clientes (el 30 % de la base).
-- -----------------------------------------------------------------------------
SELECT
    Contract,
    InternetService,
    COUNT(*)                                                AS n,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)          AS churners,
    ROUND(
        100.0 * AVG(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0.0 END), 2
    )                                                       AS churn_pct
FROM telco_churn
GROUP BY Contract, InternetService
ORDER BY churn_pct DESC;


-- -----------------------------------------------------------------------------
-- QUERY 4 — Tasa de churn por bucket de antigüedad, ordenada cronológicamente
--
-- Demuestra:
--   - CTE para clasificación condicional (CASE) con columna de orden auxiliar.
--   - GROUP BY sobre dos columnas para preservar el orden cronológico
--     (los buckets como string no se ordenan correctamente solo).
--
-- Confirma el patrón observado en el EDA: la tasa cae monotónicamente del
-- 52.94 % (0-6 meses) al 9.51 % (49-72 meses), una reducción de ~5.5x.
-- -----------------------------------------------------------------------------
WITH tenure_segments AS (
    SELECT
        customerID,
        Churn,
        MonthlyCharges,
        CASE
            WHEN tenure BETWEEN 0  AND 6  THEN '0-6 meses'
            WHEN tenure BETWEEN 7  AND 12 THEN '7-12 meses'
            WHEN tenure BETWEEN 13 AND 24 THEN '13-24 meses'
            WHEN tenure BETWEEN 25 AND 48 THEN '25-48 meses'
            WHEN tenure BETWEEN 49 AND 72 THEN '49-72 meses'
        END AS tenure_bucket,
        CASE
            WHEN tenure BETWEEN 0  AND 6  THEN 1
            WHEN tenure BETWEEN 7  AND 12 THEN 2
            WHEN tenure BETWEEN 13 AND 24 THEN 3
            WHEN tenure BETWEEN 25 AND 48 THEN 4
            WHEN tenure BETWEEN 49 AND 72 THEN 5
        END AS bucket_order
    FROM telco_churn
)
SELECT
    tenure_bucket,
    COUNT(*)                                            AS n,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)      AS churners,
    ROUND(
        100.0 * AVG(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0.0 END), 2
    )                                                   AS churn_pct,
    ROUND(AVG(MonthlyCharges), 2)                       AS avg_monthly_charges
FROM tenure_segments
GROUP BY tenure_bucket, bucket_order
ORDER BY bucket_order;


-- -----------------------------------------------------------------------------
-- QUERY 5 — Top 10 segmentos compuestos (Contract × Internet × Payment) por
--           tasa de churn, filtrados a un tamaño operativamente relevante
--
-- Demuestra:
--   - GROUP BY sobre tres dimensiones simultáneas.
--   - HAVING para filtrar segmentos pequeños (n < 100) que no son
--     accionables operativamente.
--   - Cálculo de ARR (anual) y ARR en riesgo en SQL.
--
-- El segmento líder es Month-to-month + Fiber optic + Electronic check
-- con 1,307 clientes y churn del 60 % — un único segmento que concentra
-- $819K en ARR en riesgo.
-- -----------------------------------------------------------------------------
SELECT
    Contract,
    InternetService,
    PaymentMethod,
    COUNT(*)                                                AS n,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)          AS churners,
    ROUND(
        100.0 * AVG(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0.0 END), 2
    )                                                       AS churn_pct,
    ROUND(SUM(MonthlyCharges) * 12, 0)                      AS arr_total,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges ELSE 0 END) * 12, 0
    )                                                       AS arr_at_risk
FROM telco_churn
GROUP BY Contract, InternetService, PaymentMethod
HAVING COUNT(*) >= 100
ORDER BY churn_pct DESC
LIMIT 10;


-- -----------------------------------------------------------------------------
-- QUERY 6 — Lift por decil de probabilidad predicha sobre el test set
--
-- Demuestra:
--   - Window function NTILE para crear deciles de probabilidad.
--   - CTE encadenadas (ranked → base_rate → SELECT final).
--   - Subconsulta escalar para normalizar el lift.
--
-- Replica la tabla central de Fase 4. El decil 10 (140 clientes) tiene
-- una tasa de churn del 75 % y captura 105 churners (el 28.1 % de los
-- churners totales del test interviniendo solo el 10 % de los clientes).
-- -----------------------------------------------------------------------------
WITH ranked AS (
    SELECT
        churn_actual,
        MonthlyCharges,
        churn_proba,
        NTILE(10) OVER (ORDER BY churn_proba) AS risk_decile
    FROM test_predictions
),
base_rate AS (
    SELECT AVG(CAST(churn_actual AS REAL)) AS p
    FROM test_predictions
)
SELECT
    risk_decile,
    COUNT(*)                                          AS n,
    SUM(churn_actual)                                 AS churners,
    ROUND(100.0 * AVG(CAST(churn_actual AS REAL)), 2) AS churn_pct,
    ROUND(
        AVG(CAST(churn_actual AS REAL)) / (SELECT p FROM base_rate), 2
    )                                                 AS lift_vs_base,
    ROUND(SUM(MonthlyCharges) * 12, 0)                AS arr_decile
FROM ranked
GROUP BY risk_decile
ORDER BY risk_decile DESC;


-- -----------------------------------------------------------------------------
-- QUERY 7 — Cuantificación del segmento prioritario L3
--           Top decil de riesgo predicho ∩ Month-to-month + Fiber optic
--
-- Demuestra:
--   - JOIN entre la tabla cruda y la tabla de predicciones del modelo.
--   - Combinación de criterios estadísticos (ranking del modelo) y de negocio
--     (filtros explícitos sobre Contract e InternetService).
--   - CTE encadenadas para mantener legibilidad.
--
-- El segmento L3 sobre el test contiene 138 clientes con tasa de churn del
-- 75 % y representa $105K en ARR en riesgo (~20 % del ARR en riesgo total
-- del segmento L3 sobre la base completa, que es de $537K).
-- -----------------------------------------------------------------------------
WITH test_decile AS (
    SELECT
        customerID,
        churn_actual,
        churn_proba,
        MonthlyCharges,
        NTILE(10) OVER (ORDER BY churn_proba) AS risk_decile
    FROM test_predictions
),
l3_segment AS (
    SELECT
        td.customerID,
        td.churn_actual,
        td.MonthlyCharges
    FROM test_decile td
    INNER JOIN telco_churn tc
        ON td.customerID = tc.customerID
    WHERE td.risk_decile = 10
      AND tc.Contract = 'Month-to-month'
      AND tc.InternetService = 'Fiber optic'
)
SELECT
    COUNT(*)                                            AS n_l3_test,
    SUM(churn_actual)                                   AS churners_l3,
    ROUND(100.0 * AVG(CAST(churn_actual AS REAL)), 2)   AS churn_pct_l3,
    ROUND(SUM(MonthlyCharges) * 12, 0)                  AS arr_l3_total,
    ROUND(
        SUM(CASE WHEN churn_actual = 1 THEN MonthlyCharges ELSE 0 END) * 12, 0
    )                                                   AS arr_l3_at_risk
FROM l3_segment;
-- Resultado esperado sobre el test:
--   n_l3_test=138, churners_l3=103, churn_pct_l3≈74.6,
--   arr_l3_total≈140,736, arr_l3_at_risk≈105,142
