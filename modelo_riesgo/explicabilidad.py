"""Explicabilidad con SHAP: cuánto movió cada variable la probabilidad de cada paciente.

Se usa el explicador por permutaciones sobre la probabilidad (no sobre el logit): funciona igual para los dos
candidatos, respeta los NaN (el modelo recibe la fila tal cual) y los valores se leen en puntos de probabilidad.
A diferencia de los «factores» de la API (reglas clínicas escritas a mano), esto SÍ es lo que
pesó el modelo.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap

from .esquema import FEATURES, NOMBRES_LEGIBLES


@dataclass
class ResultadoShap:
    valores: shap.Explanation
    importancia: pd.DataFrame          # variable, nombre, media |SHAP| (en puntos de probabilidad), dirección


def explicar(modelo, X: np.ndarray, maximo_filas: int = 200, fondo: int = 100, semilla: int = 42) -> ResultadoShap:
    rng = np.random.default_rng(semilla)
    filas = X if len(X) <= maximo_filas else X[rng.choice(len(X), maximo_filas, replace=False)]
    base = X if len(X) <= fondo else X[rng.choice(len(X), fondo, replace=False)]

    def probabilidad(x):
        return modelo.predict_proba(np.asarray(x, dtype=np.float32))[:, 1]

    explicador = shap.explainers.Permutation(
        probabilidad, shap.maskers.Independent(base, max_samples=fondo), feature_names=FEATURES, seed=semilla)
    # 500 evaluaciones por paciente ≈ 17 permutaciones completas de las 14 variables
    valores = explicador(filas, max_evals=500, silent=True)

    v = valores.values
    datos = np.asarray(valores.data, dtype=float)
    direccion = []
    for j in range(len(FEATURES)):
        ok = ~np.isnan(datos[:, j])
        if ok.sum() < 5 or np.std(datos[ok, j]) == 0:
            direccion.append("")
            continue
        r = np.corrcoef(datos[ok, j], v[ok, j])[0, 1]
        direccion.append("↑ más riesgo" if r > 0.1 else "↓ menos riesgo" if r < -0.1 else "mixta")
    importancia = pd.DataFrame({
        "variable": FEATURES,
        "nombre": [NOMBRES_LEGIBLES[f] for f in FEATURES],
        "media_abs_shap": np.abs(v).mean(axis=0),
        "valor_alto": direccion,
    }).sort_values("media_abs_shap", ascending=False, ignore_index=True)
    return ResultadoShap(valores, importancia)
