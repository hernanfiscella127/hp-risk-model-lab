"""Modelos candidatos. Todos reciben las 14 variables crudas con NaN (la misma entrada que el ONNX)."""

from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

DESCRIPCIONES = {
    "logistica_l2": (
        "Regresión logística con L2 (réplica del modelo ML.NET de la API): promedio para rellenar, indicador de "
        "dato faltante por variable y estandarización."),
    "gradient_boosting": (
        "Gradient boosting de histogramas, poco profundo y regularizado: trata los faltantes de forma nativa y "
        "puede captar umbrales y no linealidades."),
}


def logistica_l2() -> Pipeline:
    """ML.NET: IndicateMissingValues + ReplaceMissingValues(Mean) + NormalizeMeanVariance + LBFGS con L2 = 1.
    Acá los indicadores van para las 14 variables (en ML.NET, para 9): el de una variable que nunca falta es
    constante y no aporta. alpha = 1 es la misma penalización L2 sobre la suma de pérdidas."""
    preparacion = FeatureUnion([
        ("relleno", SimpleImputer(strategy="mean", keep_empty_features=True)),
        ("faltante", MissingIndicator(features="all")),
    ])
    return Pipeline([
        ("preparacion", preparacion),
        ("escala", StandardScaler()),
        ("modelo", LogisticRegression(alpha=1.0, max_iter=5000)),
    ])


def gradient_boosting(semilla: int = 42) -> HistGradientBoostingClassifier:
    """Árboles de profundidad 2 y hojas de al menos 20 pacientes: con cientos de pacientes y pocos eventos, un
    modelo más grande memoriza la cohorte."""
    return HistGradientBoostingClassifier(
        max_depth=2, max_iter=150, learning_rate=0.05, min_samples_leaf=20,
        l2_regularization=1.0, early_stopping=False, random_state=semilla)


def candidatos(semilla: int = 42) -> dict:
    return {"logistica_l2": logistica_l2(), "gradient_boosting": gradient_boosting(semilla)}
