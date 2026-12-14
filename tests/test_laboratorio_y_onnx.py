import json
import warnings

import numpy as np
import onnxruntime as ort
import pytest

import entrenar
from modelo_riesgo import esquema, onnx_export, sinteticos
from modelo_riesgo.laboratorio import DatosInsuficientes, evaluar

warnings.filterwarnings("ignore", category=FutureWarning)


@pytest.fixture(scope="module")
def resultado():
    return evaluar(sinteticos.generar_cohorte(500, semilla=3), shap_filas=40)


def test_valida_en_pacientes_nuevos_y_compara_con_las_guias(resultado):
    r = resultado
    assert r.corte is not None and r.n_prueba > 0 and r.eventos_prueba >= 5
    assert set(r.modelos) == {"logistica_l2", "gradient_boosting"}
    for m in r.modelos.values():
        t = m.temporal
        assert t.inf <= t.auc <= t.sup
        assert len(t.calibracion) == 3
        assert 0 <= t.brier <= 1 and 0 < t.brier_referencia <= 0.25   # que sea peor que la referencia se informa, no falla
    assert set(r.comparadores) == {"EstratoEscErs", "Compera", "RevealLite2", "Compera20"}
    assert r.comparadores["Compera20"][1] < r.n_prueba          # sólo los que lo tienen


def test_la_confianza_tiene_la_forma_de_ModelConfianzaDto(resultado):
    c = resultado.confianza()
    for clave in ("AUC", "AucInf", "AucSup", "TipoValidacion", "HorizonteMeses", "Calibracion", "AucEstratoEscErs",
                  "AucCompera", "AucReveal", "AucCompera20", "PacientesCompera20", "Conclusion", "Experimental"):
        assert clave in c
    assert c["TipoValidacion"] == "validación temporal" and c["HorizonteMeses"] == 12
    json.dumps(c)                                                  # serializable tal cual


def test_shap_ordena_las_variables(resultado):
    imp = resultado.shap.importancia
    assert list(imp["media_abs_shap"]) == sorted(imp["media_abs_shap"], reverse=True)
    assert len(imp) == len(esquema.FEATURES)


def test_el_onnx_reproduce_al_modelo_con_faltantes(resultado, tmp_path):
    df = sinteticos.generar_cohorte(500, semilla=3)
    X = esquema.matriz(df)
    for nombre, m in resultado.modelos.items():
        from modelo_riesgo.modelos import candidatos
        modelo = candidatos()[nombre].fit(X[df["Evento12m"].notna()], df["Evento12m"].dropna().astype(int))
        ruta = tmp_path / f"{nombre}.onnx"
        diferencia = onnx_export.exportar(modelo, nombre, resultado.confianza(nombre), X, ruta)
        assert diferencia < onnx_export.TOLERANCIA
        meta = onnx_export.leer_metadatos(ruta)
        assert meta[onnx_export.META_FEATURES].split(",") == esquema.FEATURES
        assert meta[onnx_export.META_VERSION] == esquema.VERSION_FEATURES
        assert json.loads(meta[onnx_export.META_CONFIANZA])["HorizonteMeses"] == 12


def test_datos_insuficientes():
    df = sinteticos.generar_cohorte(200, semilla=1)
    df["Evento12m"] = 0.0
    df.loc[:2, "Evento12m"] = 1.0
    with pytest.raises(DatosInsuficientes, match="al menos 5"):
        evaluar(df, shap_filas=0)


def test_la_linea_de_comandos_deja_onnx_y_reporte(tmp_path):
    salida = tmp_path / "corrida"
    assert entrenar.main(["--sinteticos", "400", "--salida", str(salida), "--shap-filas", "30"]) == 0
    for archivo in ("HPRiskModelV5.onnx", "reporte.md", "metricas.json", "shap_beeswarm.png"):
        assert (salida / archivo).exists(), archivo
    assert "EXPERIMENTAL" in (salida / "reporte.md").read_text(encoding="utf-8")


def test_la_linea_de_comandos_rechaza_un_csv_fuera_de_contrato(tmp_path):
    malo = tmp_path / "malo.csv"
    malo.write_text("PacienteId,Edad\n1,50\n", encoding="utf-8")
    assert entrenar.main(["--datos", str(malo), "--salida", str(tmp_path / "x")]) == 2

