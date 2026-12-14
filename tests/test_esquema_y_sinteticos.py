import io

import numpy as np
import pandas as pd
import pytest

from modelo_riesgo import esquema, sinteticos


def test_la_cohorte_sintetica_respeta_el_contrato_y_es_reproducible():
    a = sinteticos.generar_cohorte(300, semilla=11)
    b = sinteticos.generar_cohorte(300, semilla=11)
    assert list(a.columns) == esquema.COLUMNAS
    pd.testing.assert_frame_equal(a, b)
    assert a["Evento12m"].isna().any(), "tiene que haber censurados antes del año"
    assert a[esquema.FEATURES].isna().any().any(), "tiene que haber datos faltantes"
    assert 0.03 < a["Evento12m"].mean() < 0.3


def test_ida_y_vuelta_por_csv(tmp_path):
    df = sinteticos.generar_cohorte(120, semilla=2)
    ruta = tmp_path / "d.csv"
    sinteticos.guardar_csv(df, ruta)
    leido = esquema.cargar(ruta)
    assert len(leido) == len(df)
    np.testing.assert_allclose(esquema.matriz(leido), esquema.matriz(df), rtol=1e-5, equal_nan=True)
    assert (leido["InicioMes"] == df["InicioMes"]).all()


def test_lee_el_formato_del_endpoint():
    """Como lo escribe la exportación de la API: punto decimal, vacío = sin dato, sin PacienteId."""
    csv = (",".join(esquema.COLUMNAS) + "\n"
           "2019-03,1,61,0,3,320,2450.5,12,1.9,11.2,,24.1,,134.4,0.1696,7.8045,Alto,2.67,9,3\n"
           ",0,45,1,2,,,,,,,,,,,,,,,\n")
    df = esquema.cargar(io.StringIO(csv))
    assert df.loc[0, "InicioMes"] == pd.Timestamp(2019, 3, 1)
    assert df.loc[0, "Evento12m"] == 1
    assert np.isnan(df.loc[0, "TAPSE"])
    assert pd.isna(df.loc[1, "InicioMes"]) and pd.isna(df.loc[1, "EstratoEscErs"])


@pytest.mark.parametrize("cambio, mensaje", [
    (lambda d: d.drop(columns=["TAPSE"]), "Faltan"),
    (lambda d: d.assign(PacienteId=1), "sobran"),
    (lambda d: d.assign(Evento12m=2), "Evento12m"),
    (lambda d: d.assign(InicioMes="03/2019"), "AAAA-MM"),
    (lambda d: d.assign(EstratoEscErs="Medio"), "EstratoEscErs"),
    (lambda d: d.assign(Edad="sesenta"), "Edad"),
])
def test_rechaza_lo_que_no_es_el_contrato(cambio, mensaje):
    base = pd.DataFrame([{c: None for c in esquema.COLUMNAS}])
    base["InicioMes"] = "2020-01"
    base["Evento12m"] = 0
    with pytest.raises(esquema.DatasetInvalido, match=mensaje):
        esquema.validar(cambio(base))
