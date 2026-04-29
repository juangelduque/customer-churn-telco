# Memo Ejecutivo — Análisis de Churn

**Para:** VP de Retención
**De:** Equipo de Analítica de Datos
**Asunto:** Diagnóstico de cancelación de clientes y recomendación cuantificada
**Páginas:** 1

---

## Problema

La empresa pierde el **26.5 % de sus clientes anualmente**, lo que representa **$1.67 M en ARR en riesgo** de un total de $5.47 M (30.5 % de los ingresos recurrentes). El área de retención necesita identificar a los clientes en riesgo antes de la cancelación y cuantificar el impacto de intervenir sobre ellos.

## Metodología

Se analizaron 7,043 clientes con 21 variables (datos demográficos, contrato, servicios, cargos). Se aplicó análisis estadístico bivariado (chi-cuadrado + Cramér's V para categóricas, Mann-Whitney + Cohen's d para numéricas) y se entrenó una regresión logística con regularización L2 y `class_weight='balanced'`, validada con 5-fold CV estratificada y evaluada sobre un test set independiente del 20 %. Los intervalos de confianza de los odds ratios se calcularon con bootstrap de 1,000 resamples.

## Hallazgos clave

1. **Tres factores estructurales explican la mayor parte del riesgo:** tipo de contrato (Cramér's V = 0.41), tipo de servicio de internet (V = 0.32) y método de pago (V = 0.30). La antigüedad (tenure) es el predictor numérico dominante con Cohen's d = 0.85.

2. **El segmento prioritario son ~692 clientes Month-to-month con Fiber optic** que concentran el **27.7 % de todos los churners** (518 de 1,869) y representan **$537 K en ARR en riesgo anual**. Este segmento tiene una tasa de churn del 75 %, frente al 26.5 % de la base global.

3. **El modelo predictivo logra AUC = 0.84 sobre datos no vistos** y, al threshold óptimo F2 (0.335), captura el **91 % de los churners reales** del test set. Interviniendo sobre el top 10 % de clientes ranqueados por riesgo, el modelo identifica al 28 % de los churners totales (lift 2.83×).

## Recomendación

**Implementar un programa mensual de retención dirigida sobre el segmento prioritario** (top decil de riesgo predicho ∩ Month-to-month + Fiber optic). Acción concreta: oferta de migración a contrato anual con descuento del 5–10 %, refuerzo de servicios de soporte, o crédito por cambio a pago automático.

**Impacto estimado en ARR retenido (USD anuales):**

| Escenario de efectividad de la intervención | ARR retenido |
|---|---|
| Pesimista (p = 20 %) | $107 K |
| Base (p = 40 %) | $215 K |
| Optimista (p = 60 %) | $322 K |

Las efectividades son **supuestos basados en benchmarks típicos de campañas de retención telco**, no datos del análisis. El valor real debe medirse con piloto.

## Próximos pasos

1. **Piloto A/B** sobre una muestra del segmento prioritario (3–6 meses) para reemplazar los supuestos de efectividad por mediciones reales.
2. **Refresh trimestral del modelo** y monitoreo del lift del top decil como KPI operativo.
3. **Evaluación de dos intervenciones estructurales complementarias:** migración M2M → contrato anual (target 1,413 clientes) y migración Electronic check → pago automático (target 2,365 clientes).

---

*Cifras verificadas en los notebooks del repositorio. Análisis completo, código y reproducción en* `customer-churn-telco/`.
