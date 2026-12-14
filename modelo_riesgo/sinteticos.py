"""Cohorte SINTÉTICA de hipertensión pulmonar con el mismo formato que el CSV de la API.

Sirve para los tests, para probar el laboratorio sin datos reales y para la versión pública (portfolio). No es una
cohorte clínica: las relaciones entre variables son plausibles pero inventadas. Una gravedad latente mueve todas las
variables a la vez (como en la enfermedad real), hay datos faltantes por bloques (sin cateterismo, sin eco…), un
efecto no lineal para que los árboles tengan algo que encontrar y pacientes censurados antes del año.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .esquema import COLUMNAS, validar


def _estrato(cf: float, tc6m: float, bnp: float) -> tuple[str | float, float]:
    """Estrato ESC/ERS simplificado (3 variables, promedio redondeado) y su puntaje numérico."""
    grados = []
    if not np.isnan(cf):
        grados.append(1 if cf <= 2 else 2 if cf == 3 else 3)
    if not np.isnan(tc6m):
        grados.append(1 if tc6m > 440 else 2 if tc6m >= 165 else 3)
    if not np.isnan(bnp):
        grados.append(1 if bnp < 300 else 2 if bnp <= 1100 else 3)
    if len(grados) < 2:
        return np.nan, np.nan
    puntaje = round(sum(grados) / len(grados), 2)
    return {1: "Bajo", 2: "Intermedio", 3: "Alto"}[int(round(puntaje))], puntaje


def generar_cohorte(n: int = 800, semilla: int = 7, fraccion_censurados: float = 0.15) -> pd.DataFrame:
    """DataFrame con las columnas del contrato (validado), listo para el laboratorio."""
    rng = np.random.default_rng(semilla)
    z = rng.normal(0, 1, n)                                          # gravedad latente

    edad = np.clip(rng.normal(52, 15, n), 18, 85).round()
    sexo = (rng.random(n) < 0.3).astype(float)
    cf = np.digitize(z + rng.normal(0, 0.6, n), [-1.3, -0.1, 1.2]) + 1.0
    tc6m = np.clip(450 - 65 * z + rng.normal(0, 60, n), 40, 700).round()
    bnp = np.exp(6.3 + 0.9 * z + rng.normal(0, 0.7, n)).round()
    pad = np.clip(8 + 3 * z + rng.normal(0, 3, n), 1, 30).round(1)
    ic = np.clip(2.6 - 0.45 * z + rng.normal(0, 0.4, n), 1.0, 5.0).round(2)
    rvp = np.clip(8 + 3.5 * z + rng.normal(0, 2.5, n), 2, 30).round(1)
    tapse = np.clip(18 - 3 * z + rng.normal(0, 3, n), 6, 30).round(1)
    psap = np.clip(70 + 15 * z + rng.normal(0, 12, n), 25, 140).round()
    area_ad = np.clip(20 + 5 * z + rng.normal(0, 4, n), 8, 45).round(1)

    # Faltantes por bloque: sin cateterismo, sin eco, sin laboratorio, sin caminata
    sin_ccd = rng.random(n) < 0.20
    sin_eco = rng.random(n) < 0.30
    for arr, mascara in ((pad, sin_ccd), (ic, sin_ccd), (rvp, sin_ccd), (tapse, sin_eco), (psap, sin_eco),
                         (area_ad, sin_eco), (bnp, rng.random(n) < 0.25), (tc6m, rng.random(n) < 0.15),
                         (cf, rng.random(n) < 0.05), (edad, rng.random(n) < 0.02)):
        arr[mascara] = np.nan

    with np.errstate(invalid="ignore", divide="ignore"):
        ratio_tapse_psap = np.round(tapse / psap, 3)
        producto_pad_rvp = np.round(pad * rvp, 1)
        ratio_ic_rvp = np.round(ic / rvp, 3)
        log_bnp = np.round(np.log(bnp + 1), 4)

    # Mortalidad a 12 meses: gravedad + edad + un umbral (no lineal) en la gravedad
    logit = -2.7 + 0.95 * z + 0.025 * (np.nan_to_num(edad, nan=52) - 52) + 0.8 * (z > 1.3)
    evento = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
    evento[rng.random(n) < fraccion_censurados] = np.nan            # censurados antes del año: sin etiqueta

    # Inicio del seguimiento entre 2012 y mediados de 2026, por mes
    meses = rng.integers(0, 14 * 12 + 6, n)
    inicio = [f"{2012 + m // 12}-{m % 12 + 1:02d}" for m in meses]

    estratos = [_estrato(*v) for v in zip(cf, tc6m, bnp)]
    estrato_esc = [e for e, _ in estratos]
    compera = [p for _, p in estratos]
    reveal = np.where(np.isnan(cf), np.nan, np.clip(np.round(6 + 1.5 * z + rng.normal(0, 1.2, n)), 1, 14))
    compera20 = np.where(rng.random(n) < 0.35, np.nan, np.clip(np.round(2.4 + 0.8 * z + rng.normal(0, 0.5, n)), 1, 4))

    df = pd.DataFrame({
        "InicioMes": inicio, "Evento12m": evento,
        "Edad": edad, "Sexo": sexo, "ClaseFuncional": cf, "DistanciaCaminata": tc6m, "ProBNP": bnp,
        "PAD": pad, "IndiceCardiaco": ic, "RVP": rvp, "TAPSE": tapse, "AreaAD": area_ad,
        "RatioTapsePsap": ratio_tapse_psap, "ProductoPadRvp": producto_pad_rvp, "RatioIcRvp": ratio_ic_rvp,
        "LogProBNP": log_bnp,
        "EstratoEscErs": estrato_esc, "Compera": compera, "RevealLite2": reveal, "Compera20": compera20,
    })[COLUMNAS]
    df = df.sort_values("InicioMes", kind="stable").reset_index(drop=True)
    return validar(df)


def guardar_csv(df: pd.DataFrame, ruta) -> None:
    """Mismo formato que el endpoint: punto decimal, vacío = sin dato, InicioMes AAAA-MM."""
    salida = df.copy()
    salida["InicioMes"] = salida["InicioMes"].dt.strftime("%Y-%m")
    salida["Evento12m"] = salida["Evento12m"].astype("Int64")
    salida.to_csv(ruta, index=False, float_format="%.6g", lineterminator="\n")
