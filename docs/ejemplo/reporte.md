# Modelo de mortalidad a 12 meses · laboratorio Python

> **EXPERIMENTAL.** En pacientes nuevos el modelo NO supera al estrato ESC/ERS: usar el estrato de la guía.

- Datos: cohorte SINTÉTICA de 800 pacientes (semilla 42)
- Fecha: 14/12/2026 17:19 UTC · features V5
- Pacientes: 800 en el dataset, 126 censurados antes de 12 meses (excluidos), **674 elegibles con 64 fallecidos** dentro del plazo.
- Validación: **validación temporal**: entrenamiento con los que empezaron antes de 03/2022, prueba con 206 pacientes nuevos (24 fallecidos).

## Modelos

| Modelo | AUC VC (todos) | AUC VC (entrenamiento) | AUC pacientes nuevos [IC 95 %] | Brier (ref.) | Conclusión |
|---|---|---|---|---|---|
| **logistica_l2** ✔ | 0,662 ± 0,086 | 0,668 | 0,661 [0,520–0,800] | 0,091 (0,103) | En pacientes nuevos el modelo NO supera al estrato ESC/ERS: usar el estrato de la guía. |
| gradient_boosting | 0,636 ± 0,120 | 0,610 | 0,652 [0,507–0,809] | 0,096 (0,103) | En pacientes nuevos el modelo NO supera al estrato ESC/ERS: usar el estrato de la guía. |

**Elegido: logistica_l2.** Se queda la logística (más simple e interpretable): ningún otro la supera por más de 0.01 de AUC en validación cruzada dentro del período de entrenamiento.

- *logistica_l2*: Regresión logística con L2 (réplica del modelo ML.NET de la API): promedio para rellenar, indicador de dato faltante por variable y estandarización.
- *gradient_boosting*: Gradient boosting de histogramas, poco profundo y regularizado: trata los faltantes de forma nativa y puede captar umbrales y no linealidades.

## Guías en los mismos pacientes nuevos

| Puntaje | AUC | Pacientes |
|---|---|---|
| Estrato ESC/ERS 2022 | 0,667 | 200 |
| COMPERA | 0,714 | 200 |
| REVEAL Lite 2 | 0,746 | 196 |
| COMPERA 2.0 | 0,673 | 138 |

## Calibración (logistica_l2, pacientes nuevos)

| Tramo | N | Probabilidad media | Mortalidad observada |
|---|---|---|---|
| Tercio más bajo | 68 | 0,020 | 0,103 |
| Tercio medio | 69 | 0,052 | 0,058 |
| Tercio más alto | 69 | 0,197 | 0,188 |

## Qué pesó en el modelo (SHAP, logistica_l2)

Media del valor SHAP absoluto: cuántos puntos de probabilidad mueve cada variable en promedio.

| # | Variable | Media \|SHAP\| | Valor alto → |
|---|---|---|---|
| 1 | PAD × RVP | 0,0215 | ↑ más riesgo |
| 2 | Distancia TC6M | 0,0204 | ↓ menos riesgo |
| 3 | TAPSE | 0,0153 | ↓ menos riesgo |
| 4 | Edad | 0,0142 | ↑ más riesgo |
| 5 | NT-proBNP | 0,0112 | ↑ más riesgo |
| 6 | Presión AD | 0,0109 | ↑ más riesgo |
| 7 | Sexo | 0,0096 | ↑ más riesgo |
| 8 | Índice cardíaco | 0,0075 | ↑ más riesgo |
| 9 | log(NT-proBNP) | 0,0071 | ↓ menos riesgo |
| 10 | IC / RVP | 0,0060 | ↑ más riesgo |
| 11 | Área AD | 0,0052 | ↓ menos riesgo |
| 12 | RVP | 0,0039 | ↑ más riesgo |
| 13 | Clase funcional OMS | 0,0019 | ↑ más riesgo |
| 14 | TAPSE/PSAP | 0,0018 | ↓ menos riesgo |

## ONNX

`HPRiskModelV5.onnx`: entrada `X` float32 [N, 14] con NaN para el dato faltante, salida `probabilities` [N, 2]. Diferencia máxima con scikit-learn: 2.1e-07.
Se sirve desde cualquier lenguaje con ONNX Runtime. Ver el README.

## Gráficos

![roc_validacion_temporal.png](roc_validacion_temporal.png)
![calibracion.png](calibracion.png)
![shap_beeswarm.png](shap_beeswarm.png)
