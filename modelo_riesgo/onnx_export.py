"""Exportación a ONNX con los metadatos que la API exige para cargar el modelo (el cargador ONNX de la API .NET).

Entrada: tensor float32 `X` de forma [N, 14] en el orden de esquema.FEATURES, con NaN para el dato faltante.
Salidas: `label` y `probabilities` ([N, 2]; la columna 1 es la probabilidad de fallecer a 12 meses).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from skl2onnx import to_onnx, update_registered_converter
from skl2onnx.algebra.onnx_ops import OnnxCast, OnnxIsNaN
from skl2onnx.common.data_types import FloatTensorType
from sklearn.impute import MissingIndicator

from .esquema import FEATURES, HORIZONTE_MESES, VERSION_FEATURES

#: Claves de metadatos. Son contrato con el cargador ONNX de la API.
META_VERSION = "basehp.version_features"
META_FEATURES = "basehp.features"
META_HORIZONTE = "basehp.horizonte_meses"
META_MODELO = "basehp.modelo"
META_CONFIANZA = "basehp.confianza"
#: Tolerancia entre scikit-learn y onnxruntime (float32).
TOLERANCIA = 1e-5


class ExportacionInvalida(RuntimeError):
    pass


# ── Conversor de MissingIndicator: skl2onnx no trae uno. features="all" → IsNaN(X) como float ──

def _forma_indicador(operator):
    n = operator.inputs[0].get_first_dimension()
    operator.outputs[0].type = FloatTensorType([n, operator.inputs[0].type.shape[1]])


def _convertir_indicador(scope, operator, container):
    if operator.raw_operator.features != "all":
        raise NotImplementedError("Sólo MissingIndicator(features='all'): con 'missing-only' las columnas dependen del entrenamiento.")
    opv = container.target_opset
    nan = OnnxIsNaN(operator.inputs[0], op_version=opv)
    OnnxCast(nan, to=onnx.TensorProto.FLOAT, op_version=opv, output_names=operator.outputs[:1]).add_to(scope, container)


update_registered_converter(MissingIndicator, "BaseHpMissingIndicator", _forma_indicador, _convertir_indicador)


def a_onnx(modelo, nombre: str, confianza: dict) -> onnx.ModelProto:
    muestra = np.full((1, len(FEATURES)), np.nan, dtype=np.float32)
    onx = to_onnx(modelo, muestra, options={"zipmap": False}, target_opset={"": 17, "ai.onnx.ml": 3})
    # IR 8 = la del opset 17: así lo abre también un onnxruntime más viejo que el de este entorno.
    onx.ir_version = 8
    onx.doc_string = f"Modelo HP - mortalidad a {HORIZONTE_MESES} meses ({nombre}). EXPERIMENTAL."
    for clave, valor in {
        META_VERSION: VERSION_FEATURES,
        META_FEATURES: ",".join(FEATURES),
        META_HORIZONTE: str(HORIZONTE_MESES),
        META_MODELO: nombre,
        META_CONFIANZA: json.dumps(confianza, ensure_ascii=False),
    }.items():
        onx.metadata_props.add(key=clave, value=valor)
    return onx


def verificar_paridad(modelo, onx: onnx.ModelProto, X: np.ndarray) -> float:
    """Diferencia máxima entre scikit-learn y onnxruntime, incluida una fila sin ningún dato."""
    X = np.vstack([X, np.full((1, X.shape[1]), np.nan, dtype=np.float32)]).astype(np.float32)
    sesion = ort.InferenceSession(onx.SerializeToString(), providers=["CPUExecutionProvider"])
    nombres = [o.name for o in sesion.get_outputs()]
    if [i.name for i in sesion.get_inputs()] != ["X"] or "probabilities" not in nombres:
        raise ExportacionInvalida(f"Entradas/salidas inesperadas: {[i.name for i in sesion.get_inputs()]} → {nombres}")
    p_onnx = sesion.run(["probabilities"], {"X": X})[0][:, 1]
    p_sk = modelo.predict_proba(X)[:, 1]
    diferencia = float(np.max(np.abs(p_onnx - p_sk)))
    if not np.isfinite(p_onnx).all() or diferencia > TOLERANCIA:
        raise ExportacionInvalida(f"El ONNX no reproduce al modelo: diferencia máxima {diferencia:.2e} (> {TOLERANCIA}).")
    return diferencia


def exportar(modelo, nombre: str, confianza: dict, X_control: np.ndarray, ruta: Path) -> float:
    """Convierte, verifica la paridad y recién entonces escribe el archivo. Devuelve la diferencia máxima."""
    onx = a_onnx(modelo, nombre, confianza)
    onnx.checker.check_model(onx)
    diferencia = verificar_paridad(modelo, onx, X_control)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_bytes(onx.SerializeToString())
    return diferencia


def leer_metadatos(ruta: Path) -> dict[str, str]:
    return {p.key: p.value for p in onnx.load(str(ruta)).metadata_props}
