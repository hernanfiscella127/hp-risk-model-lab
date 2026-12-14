"""Métricas del modelo: réplica de las reglas de la API .NET (puro y testeado en los dos lenguajes).

Mismas definiciones y mismos textos de conclusión que la API, para que un modelo entrenado acá se lea igual que
uno de ML.NET. Única diferencia: el bootstrap del IC usa el generador de numpy y no System.Random, así que los
extremos del IC no son idénticos dígito a dígito (sí el AUC, el Brier y la calibración).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .esquema import HORIZONTE_MESES

FRACCION_PRUEBA = 0.3
MINIMO_EVENTOS = 5


def etiqueta(meses: float, evento: bool, horizonte: int = HORIZONTE_MESES) -> bool | None:
    """True = falleció dentro del horizonte; False = vivo al horizonte; None = censurado antes (se excluye)."""
    if meses is None or math.isnan(meses) or meses <= 0:
        return None
    if evento and meses <= horizonte:
        return True
    if meses >= horizonte:
        return False
    return None


def corte_temporal(inicios: Iterable[pd.Timestamp], fraccion_prueba: float = FRACCION_PRUEBA) -> pd.Timestamp | None:
    """Fecha desde la que empiezan los pacientes de prueba (el 30 % más reciente). None con menos de 20 fechas."""
    orden = sorted(pd.Timestamp(f) for f in inicios if not pd.isna(f))
    if len(orden) < 20:
        return None
    i = math.floor(len(orden) * (1 - fraccion_prueba))
    return orden[min(max(i, 1), len(orden) - 1)]


def auc(puntajes: Sequence[float], eventos: Sequence[bool]) -> float | None:
    """AUC de Mann-Whitney (empates = 0,5). None si falta alguna de las dos clases."""
    s = np.asarray(puntajes, dtype=float)
    e = np.asarray(eventos, dtype=bool)
    pos, neg = s[e], s[~e]
    if len(pos) == 0 or len(neg) == 0:
        return None
    dif = pos[:, None] - neg[None, :]
    gana = dif > 0                                  # igual que la API: p > n gana aunque la diferencia sea ínfima
    empata = ~gana & (np.abs(dif) < 1e-12)
    return float((gana.sum() + 0.5 * empata.sum()) / (len(pos) * len(neg)))


def auc_con_ic(puntajes: Sequence[float], eventos: Sequence[bool], remuestreos: int = 200,
               semilla: int = 42) -> tuple[float | None, float | None, float | None]:
    """AUC con IC 95 % por bootstrap percentil (mismos parámetros que la API: 200 remuestreos, semilla 42)."""
    a = auc(puntajes, eventos)
    if a is None:
        return None, None, None
    s = np.asarray(puntajes, dtype=float)
    e = np.asarray(eventos, dtype=bool)
    rng = np.random.default_rng(semilla)
    muestras = []
    for _ in range(remuestreos):
        idx = rng.integers(0, len(s), len(s))
        b = auc(s[idx], e[idx])
        if b is not None:
            muestras.append(b)
    if len(muestras) < 50:
        return a, None, None
    muestras.sort()
    return a, muestras[int(len(muestras) * 0.025)], muestras[int(len(muestras) * 0.975)]


def brier(probabilidades: Sequence[float], eventos: Sequence[bool]) -> tuple[float, float]:
    """Brier (0 = perfecto) y su referencia: predecir siempre la tasa observada."""
    p = np.asarray(probabilidades, dtype=float)
    e = np.asarray(eventos, dtype=float)
    if len(p) == 0:
        return math.nan, math.nan
    tasa = e.mean()
    return float(np.mean((p - e) ** 2)), float(tasa * (1 - tasa))


@dataclass(frozen=True)
class TramoCalibracion:
    Tramo: str
    N: int
    ProbabilidadMedia: float
    Observada: float


def calibracion(probabilidades: Sequence[float], eventos: Sequence[bool], grupos: int = 3) -> list[TramoCalibracion]:
    """Pacientes ordenados por probabilidad en grupos iguales (misma partición entera que la API)."""
    pares = sorted(zip((float(p) for p in probabilidades), (bool(e) for e in eventos)), key=lambda x: x[0])
    n = len(pares)
    if n < grupos:
        return []
    nombres = (["Tercio más bajo", "Tercio medio", "Tercio más alto"] if grupos == 3
               else [f"Grupo {i}" for i in range(1, grupos + 1)])
    tramos = []
    for g in range(grupos):
        desde, hasta = n * g // grupos, n * (g + 1) // grupos
        tramo = pares[desde:hasta]
        if not tramo:
            continue
        tramos.append(TramoCalibracion(
            nombres[g], len(tramo),
            round(sum(p for p, _ in tramo) / len(tramo), 4),
            round(sum(1 for _, e in tramo if e) / len(tramo), 4)))
    return tramos


def conclusion(auc_modelo: float | None, auc_modelo_inf: float | None, auc_estrato: float | None,
               eventos_prueba: int) -> str:
    """Mismo texto que ModeloRiesgoHorizonte.Conclusion: «aporta» sólo si el IC entero supera al estrato ESC/ERS."""
    if auc_modelo is None:
        return "Sin validación temporal: no hay suficientes fallecimientos recientes para medir el modelo en pacientes nuevos."
    if eventos_prueba < MINIMO_EVENTOS:
        return "Validación con muy pocos fallecimientos: el resultado no es confiable."
    if auc_estrato is None:
        return "No se pudo comparar con el estrato ESC/ERS en los mismos pacientes."
    if auc_modelo_inf is not None and auc_modelo_inf > auc_estrato:
        return "En pacientes nuevos el modelo discrimina mejor que el estrato ESC/ERS."
    if auc_modelo < auc_estrato:
        return "En pacientes nuevos el modelo NO supera al estrato ESC/ERS: usar el estrato de la guía."
    return "En pacientes nuevos el modelo es comparable al estrato ESC/ERS: no aporta información adicional demostrada."
