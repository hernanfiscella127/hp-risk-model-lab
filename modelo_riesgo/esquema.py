"""Contrato del dataset y del modelo con la API .NET.

El CSV lo exporta la API (seudonimizado). Las columnas y su orden son un contrato con ella: si cambian allá,
cambian acá, y el ONNX lleva la lista en sus metadatos para que la API rechace un modelo armado con otras variables.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

#: Versión de las features que usa la API. Un modelo de otra versión no se carga.
VERSION_FEATURES = "V5"
#: Horizonte de la etiqueta (ModeloRiesgoHorizonte.HorizonteMeses).
HORIZONTE_MESES = 12

#: Mismo orden que RiskPredictionService.FeaturesBasales: es el orden de la entrada del ONNX.
FEATURES: list[str] = [
    "Edad", "Sexo", "ClaseFuncional", "DistanciaCaminata", "ProBNP",
    "PAD", "IndiceCardiaco", "RVP", "TAPSE", "AreaAD",
    "RatioTapsePsap", "ProductoPadRvp", "RatioIcRvp", "LogProBNP",
]

NOMBRES_LEGIBLES: dict[str, str] = {
    "Edad": "Edad", "Sexo": "Sexo", "ClaseFuncional": "Clase funcional OMS",
    "DistanciaCaminata": "Distancia TC6M", "ProBNP": "NT-proBNP", "PAD": "Presión AD",
    "IndiceCardiaco": "Índice cardíaco", "RVP": "RVP", "TAPSE": "TAPSE", "AreaAD": "Área AD",
    "RatioTapsePsap": "TAPSE/PSAP", "ProductoPadRvp": "PAD × RVP", "RatioIcRvp": "IC / RVP",
    "LogProBNP": "log(NT-proBNP)",
}

#: Columnas que no son variables del modelo: fecha de inicio (mes), etiqueta y puntajes de la guía para comparar.
COLUMNA_INICIO = "InicioMes"
COLUMNA_EVENTO = "Evento12m"
COMPARADORES = ["EstratoEscErs", "Compera", "RevealLite2", "Compera20"]
COLUMNAS: list[str] = [COLUMNA_INICIO, COLUMNA_EVENTO, *FEATURES, *COMPARADORES]

ESTRATOS = {"Bajo": 1.0, "Intermedio": 2.0, "Alto": 3.0}


class DatasetInvalido(ValueError):
    """El CSV no respeta el contrato con la API."""


def validar(df: pd.DataFrame) -> pd.DataFrame:
    """Controla columnas, tipos y valores; devuelve una copia normalizada (InicioMes como fecha del día 1)."""
    if list(df.columns) != COLUMNAS:
        faltan = [c for c in COLUMNAS if c not in df.columns]
        sobran = [c for c in df.columns if c not in COLUMNAS]
        raise DatasetInvalido(
            f"Las columnas no son las del contrato. Faltan: {faltan or '-'}; sobran: {sobran or '-'}; "
            f"el orden esperado es {COLUMNAS}.")
    df = df.copy()

    evento = pd.to_numeric(df[COLUMNA_EVENTO], errors="coerce")
    malos = df[COLUMNA_EVENTO].notna() & ~evento.isin([0, 1])
    if malos.any():
        raise DatasetInvalido(f"{COLUMNA_EVENTO} sólo admite 0, 1 o vacío (censurado). Filas: {list(df.index[malos][:5])}")
    df[COLUMNA_EVENTO] = evento.astype("Float64")

    inicio = pd.to_datetime(df[COLUMNA_INICIO].astype("string"), format="%Y-%m", errors="coerce")
    malos = df[COLUMNA_INICIO].notna() & inicio.isna()
    if malos.any():
        raise DatasetInvalido(f"{COLUMNA_INICIO} tiene que ser AAAA-MM. Filas: {list(df.index[malos][:5])}")
    df[COLUMNA_INICIO] = inicio

    for c in [*FEATURES, "Compera", "RevealLite2", "Compera20"]:
        convertido = pd.to_numeric(df[c], errors="coerce")
        if (df[c].notna() & convertido.isna()).any():
            raise DatasetInvalido(f"La columna {c} tiene valores no numéricos.")
        df[c] = convertido.astype(float)

    estratos = df["EstratoEscErs"].fillna("").astype(str)
    if not estratos.isin(["", *ESTRATOS]).all():
        raise DatasetInvalido("EstratoEscErs sólo admite Bajo, Intermedio, Alto o vacío.")
    df["EstratoEscErs"] = estratos.replace("", np.nan)
    return df


def cargar(ruta: str | Path) -> pd.DataFrame:
    """Lee el CSV del endpoint (UTF-8, punto decimal, vacío = sin dato) y lo valida."""
    df = pd.read_csv(ruta, dtype={COLUMNA_INICIO: "string", "EstratoEscErs": "string"}, keep_default_na=True)
    return validar(df)


def matriz(df: pd.DataFrame) -> np.ndarray:
    """Las variables del modelo como float32 en el orden del contrato (NaN = sin dato), igual que la entrada ONNX."""
    return df[FEATURES].to_numpy(dtype=np.float32)
