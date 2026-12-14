"""Validación y selección de modelos con la metodología de la API .NET.

1. Se excluyen los censurados antes de los 12 meses (Evento12m vacío).
2. Validación cruzada estratificada de 5 particiones sobre todos (referencia, como ML.NET).
3. Validación TEMPORAL: se entrena con los que empezaron antes del corte (70 % más antiguo) y se mide en los
   nuevos: AUC con IC por bootstrap, Brier y calibración por tercios. En esos MISMOS pacientes se mide el AUC del
   estrato ESC/ERS, COMPERA, REVEAL Lite 2 y COMPERA 2.0, y la conclusión dice si el modelo aporta algo.
4. Selección SIN mirar a los pacientes de prueba: validación cruzada dentro del período de entrenamiento. Gana el
   más simple (la logística) salvo que el otro lo supere por más de MARGEN_SELECCION.
5. El modelo elegido se reentrena con todos y se explica con SHAP.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

from . import evaluacion as ev
from .esquema import COLUMNA_EVENTO, COLUMNA_INICIO, ESTRATOS, HORIZONTE_MESES, VERSION_FEATURES, matriz
from .explicabilidad import ResultadoShap, explicar
from .modelos import DESCRIPCIONES, candidatos

#: Lo que tiene que ganar un modelo más complejo para preferirlo a la logística.
MARGEN_SELECCION = 0.01


class DatosInsuficientes(ValueError):
    pass


@dataclass
class ValidacionTemporal:
    auc: float | None
    inf: float | None
    sup: float | None
    brier: float
    brier_referencia: float
    calibracion: list[ev.TramoCalibracion]
    auc_mismos: float | None          # AUC del modelo en los pacientes de prueba que tienen estrato ESC/ERS
    conclusion: str
    probabilidades: np.ndarray


@dataclass
class EvaluacionModelo:
    nombre: str
    descripcion: str
    auc_cv: float
    auc_cv_desvio: float
    auc_cv_entrenamiento: float | None
    accuracy: float
    sensibilidad: float
    especificidad: float
    temporal: ValidacionTemporal | None = None


@dataclass
class ResultadoLaboratorio:
    n_total: int
    excluidos: int
    n_elegibles: int
    eventos: int
    corte: pd.Timestamp | None
    n_prueba: int
    eventos_prueba: int
    y_prueba: np.ndarray
    estrato_prueba: np.ndarray
    comparadores: dict[str, tuple[float | None, int]]
    pacientes_comparacion: int
    modelos: dict[str, EvaluacionModelo]
    elegido: str
    motivo_eleccion: str
    modelo_final: object
    shap: ResultadoShap | None
    fecha: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @property
    def tipo_validacion(self) -> str:
        return "validación temporal" if self.corte is not None else "validación cruzada"

    def confianza(self, nombre: str | None = None) -> dict:
        """Las métricas con los nombres de ModelConfianzaDto: viajan en los metadatos del ONNX y la API las muestra
        tal cual, como si el modelo lo hubiera entrenado ML.NET."""
        nombre = nombre or self.elegido
        m = self.modelos[nombre]
        t = m.temporal

        def r(x):
            return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)

        conclusion = t.conclusion if t else ev.conclusion(None, None, None, 0)
        auc_comp = {k: v for k, v in self.comparadores.items()}
        return {
            "AUC": r(t.auc if t and t.auc is not None else m.auc_cv),
            "Accuracy": r(m.accuracy), "Sensitivity": r(m.sensibilidad), "Specificity": r(m.especificidad),
            "PacientesEntrenamiento": self.n_elegibles,
            "FechaEntrenamiento": self.fecha.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "Version": f"{VERSION_FEATURES}-{HORIZONTE_MESES}m-python-{nombre}-{self.fecha:%Y%m%d%H%M%S}",
            "Advertencia": f"Modelo experimental (Python/ONNX, {nombre}): {conclusion}",
            "Experimental": True,
            "HorizonteMeses": HORIZONTE_MESES,
            "TipoValidacion": self.tipo_validacion,
            "AucInf": r(t.inf) if t else None,
            "AucSup": r(t.sup) if t else None,
            "AucValidacionCruzada": r(m.auc_cv),
            "ExcluidosSinSeguimiento": self.excluidos,
            "EventosEntrenamiento": self.eventos,
            "CorteTemporal": self.corte.strftime("%Y-%m-%dT00:00:00") if self.corte is not None else None,
            "PacientesPrueba": self.n_prueba,
            "EventosPrueba": self.eventos_prueba,
            "Brier": r(t.brier) if t else None,
            "BrierReferencia": r(t.brier_referencia) if t else None,
            "Calibracion": [vars(c) for c in t.calibracion] if t else [],
            "AucEstratoEscErs": r(auc_comp.get("EstratoEscErs", (None, 0))[0]),
            "AucCompera": r(auc_comp.get("Compera", (None, 0))[0]),
            "PacientesComparacion": self.pacientes_comparacion,
            "AucReveal": r(auc_comp.get("RevealLite2", (None, 0))[0]),
            "PacientesReveal": auc_comp.get("RevealLite2", (None, 0))[1],
            "AucCompera20": r(auc_comp.get("Compera20", (None, 0))[0]),
            "PacientesCompera20": auc_comp.get("Compera20", (None, 0))[1],
            "Conclusion": conclusion,
        }


def _auc_cv(modelo, X, y, semilla) -> tuple[float, float]:
    cv = StratifiedKFold(5, shuffle=True, random_state=semilla)
    aucs = cross_validate(clone(modelo), X, y, cv=cv, scoring="roc_auc")["test_score"]
    return float(np.mean(aucs)), float(np.std(aucs))


def _puede_validar(y_ent: np.ndarray, y_pru: np.ndarray) -> bool:
    return all(c >= ev.MINIMO_EVENTOS for c in
               (y_ent.sum(), (1 - y_ent).sum(), y_pru.sum(), (1 - y_pru).sum()))


def evaluar(df: pd.DataFrame, semilla: int = 42, shap_filas: int = 200) -> ResultadoLaboratorio:
    elegibles = df[df[COLUMNA_EVENTO].notna()].reset_index(drop=True)
    excluidos = len(df) - len(elegibles)
    y = elegibles[COLUMNA_EVENTO].astype(int).to_numpy()
    X = matriz(elegibles)
    positivos, negativos = int(y.sum()), int(len(y) - y.sum())
    if len(y) < 10 or positivos < 5 or negativos < 5:
        raise DatosInsuficientes(
            f"Datos insuficientes para el modelo a {HORIZONTE_MESES} meses: {positivos} fallecidos dentro del plazo y "
            f"{negativos} vivos al plazo (se necesitan al menos 5 de cada uno). {excluidos} censurados quedan fuera.")

    # ── Corte temporal ──
    inicios = elegibles[COLUMNA_INICIO]
    corte = ev.corte_temporal(inicios.dropna())
    prueba = (inicios.notna() & (inicios >= corte)).to_numpy() if corte is not None else np.zeros(len(y), bool)
    entrenamiento = ~prueba
    if corte is not None and not _puede_validar(y[entrenamiento], y[prueba]):
        corte, prueba, entrenamiento = None, np.zeros(len(y), bool), np.ones(len(y), bool)

    y_pru = y[prueba]
    estrato = elegibles["EstratoEscErs"].map(ESTRATOS).to_numpy(dtype=float)
    estrato_pru = estrato[prueba]
    con_estrato = ~np.isnan(estrato_pru)

    # ── Comparadores de la guía en los mismos pacientes de prueba ──
    comparadores: dict[str, tuple[float | None, int]] = {}
    if corte is not None:
        for col in ("EstratoEscErs", "Compera", "RevealLite2", "Compera20"):
            valores = estrato if col == "EstratoEscErs" else elegibles[col].to_numpy(dtype=float)
            v = valores[prueba]
            ok = ~np.isnan(v)
            comparadores[col] = (ev.auc(v[ok], y_pru[ok]), int(ok.sum()))
    auc_estrato = comparadores.get("EstratoEscErs", (None, 0))[0]

    # ── Cada candidato ──
    modelos: dict[str, EvaluacionModelo] = {}
    for nombre, modelo in candidatos(semilla).items():
        auc_cv, desvio = _auc_cv(modelo, X, y, semilla)
        probs_cv = cross_val_predict(clone(modelo), X, y, method="predict_proba",
                                     cv=StratifiedKFold(5, shuffle=True, random_state=semilla))[:, 1]
        pred = probs_cv >= 0.5
        m = EvaluacionModelo(
            nombre=nombre, descripcion=DESCRIPCIONES[nombre], auc_cv=auc_cv, auc_cv_desvio=desvio,
            auc_cv_entrenamiento=None,
            accuracy=float((pred == y).mean()),
            sensibilidad=float(pred[y == 1].mean()),
            especificidad=float((~pred[y == 0]).mean()))
        if corte is not None:
            X_ent, y_ent = X[entrenamiento], y[entrenamiento]
            m.auc_cv_entrenamiento = _auc_cv(modelo, X_ent, y_ent, semilla)[0]
            ajustado = clone(modelo).fit(X_ent, y_ent)
            p = ajustado.predict_proba(X[prueba])[:, 1]
            a, inf, sup = ev.auc_con_ic(p, y_pru)
            b, ref = ev.brier(p, y_pru)
            mismos = ev.auc_con_ic(p[con_estrato], y_pru[con_estrato])
            m.temporal = ValidacionTemporal(
                auc=a, inf=inf, sup=sup, brier=b, brier_referencia=ref, calibracion=ev.calibracion(p, y_pru),
                auc_mismos=mismos[0],
                conclusion=ev.conclusion(mismos[0], mismos[1], auc_estrato, int(y_pru.sum())),
                probabilidades=p)
        modelos[nombre] = m

    # ── Selección sin mirar la prueba ──
    clave = (lambda m: m.auc_cv_entrenamiento) if corte is not None else (lambda m: m.auc_cv)
    donde = "dentro del período de entrenamiento" if corte is not None else "sobre todos"
    base = modelos["logistica_l2"]
    mejor = max(modelos.values(), key=clave)
    if mejor.nombre != base.nombre and clave(mejor) - clave(base) > MARGEN_SELECCION:
        elegido = mejor.nombre
        motivo = (f"{mejor.nombre} supera a la logística por {clave(mejor) - clave(base):.3f} de AUC en validación "
                  f"cruzada {donde} (margen exigido {MARGEN_SELECCION}).")
    else:
        elegido = base.nombre
        motivo = (f"Se queda la logística (más simple e interpretable): ningún otro la supera por más de "
                  f"{MARGEN_SELECCION} de AUC en validación cruzada {donde}.")

    final = clone(candidatos(semilla)[elegido]).fit(X, y)
    shap_resultado = explicar(final, X, maximo_filas=shap_filas, semilla=semilla) if shap_filas > 0 else None

    return ResultadoLaboratorio(
        n_total=len(df), excluidos=excluidos, n_elegibles=len(y), eventos=positivos,
        corte=corte, n_prueba=int(prueba.sum()), eventos_prueba=int(y_pru.sum()),
        y_prueba=y_pru, estrato_prueba=estrato_pru, comparadores=comparadores,
        pacientes_comparacion=int(con_estrato.sum()),
        modelos=modelos, elegido=elegido, motivo_eleccion=motivo, modelo_final=final, shap=shap_resultado)
