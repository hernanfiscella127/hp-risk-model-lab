"""Mismos casos que los tests C# de la API: las métricas tienen que dar igual en los dos lenguajes."""

import math

import numpy as np
import pandas as pd
import pytest

from modelo_riesgo import evaluacion as ev


@pytest.mark.parametrize("meses, evento, esperado", [
    (6, True, True),      # falleció a los 6 meses
    (12, True, True),     # justo en el horizonte
    (30, True, False),    # falleció después: al año estaba vivo
    (24, False, False),   # vivo y seguido 2 años
])
def test_etiqueta_a_doce_meses(meses, evento, esperado):
    assert ev.etiqueta(meses, evento) is esperado


def test_censurado_antes_del_horizonte_se_excluye():
    assert ev.etiqueta(8, False) is None
    assert ev.etiqueta(0, True) is None
    assert ev.etiqueta(math.nan, True) is None


def test_el_corte_temporal_deja_el_tercio_mas_reciente():
    fechas = [pd.Timestamp(2015, 1, 1) + pd.DateOffset(months=4 * i) for i in range(30)]
    corte = ev.corte_temporal(fechas)
    assert sum(f >= corte for f in fechas) == 9
    assert ev.corte_temporal(fechas[:10]) is None


def test_auc_brier_y_calibracion():
    assert ev.auc([0.9, 0.2, 0.1], [True, False, False]) == 1.0
    assert ev.auc([0.5, 0.5], [True, False]) == 0.5
    assert ev.auc([0.5], [True]) is None
    brier, referencia = ev.brier([1.0, 0.0], [True, False])
    assert brier == 0 and referencia == 0.25
    cal = ev.calibracion([i / 10 for i in range(9)], [i >= 6 for i in range(9)])
    assert len(cal) == 3
    assert cal[0].Observada == 0 and cal[2].Observada == 1


def test_calibracion_parte_como_el_back_con_n_no_divisible():
    # n = 10, 3 grupos: C# usa n*g/grupos con división entera → 3, 3, 4
    cal = ev.calibracion([i / 10 for i in range(10)], [False] * 10)
    assert [t.N for t in cal] == [3, 3, 4]


def test_auc_coincide_con_scikit_learn():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(3)
    y = rng.random(200) < 0.3
    s = np.round(rng.random(200) + y * 0.3, 2)          # con empates
    assert ev.auc(s, y) == pytest.approx(roc_auc_score(y, s), abs=1e-12)


def test_ic_bootstrap_contiene_al_auc_y_es_reproducible():
    rng = np.random.default_rng(5)
    y = rng.random(150) < 0.3
    s = rng.random(150) + y * 0.4
    a, inf, sup = ev.auc_con_ic(s, y)
    assert inf <= a <= sup
    assert ev.auc_con_ic(s, y) == (a, inf, sup)


def test_conclusion_contra_el_estrato():
    assert ev.conclusion(0.85, 0.80, 0.70, 20).startswith("En pacientes nuevos el modelo discrimina mejor")
    assert ev.conclusion(0.65, 0.55, 0.72, 20).startswith("En pacientes nuevos el modelo NO supera")
    assert ev.conclusion(0.74, 0.62, 0.72, 20).startswith("En pacientes nuevos el modelo es comparable")
    assert ev.conclusion(None, None, 0.7, 0).startswith("Sin validación temporal")
    assert ev.conclusion(0.8, 0.7, 0.7, 3).startswith("Validación con muy pocos")
