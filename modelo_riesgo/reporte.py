"""Reporte de una corrida: markdown legible, JSON con todo y gráficos (ROC, calibración, SHAP)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import shap  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

from .esquema import HORIZONTE_MESES, VERSION_FEATURES  # noqa: E402
from .laboratorio import ResultadoLaboratorio  # noqa: E402


def _n(x, d=3) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}".replace(".", ",")


def graficos(r: ResultadoLaboratorio, carpeta: Path) -> list[str]:
    carpeta.mkdir(parents=True, exist_ok=True)
    hechos = []
    if r.corte is not None and r.y_prueba.sum() and (1 - r.y_prueba).sum():
        fig, ax = plt.subplots(figsize=(5.5, 5))
        for m in r.modelos.values():
            fpr, tpr, _ = roc_curve(r.y_prueba, m.temporal.probabilidades)
            ax.plot(fpr, tpr, label=f"{m.nombre} (AUC {_n(m.temporal.auc)})")
        ok = ~np.isnan(r.estrato_prueba)
        if ok.sum() and r.y_prueba[ok].sum() and (1 - r.y_prueba[ok]).sum():
            fpr, tpr, _ = roc_curve(r.y_prueba[ok], r.estrato_prueba[ok])
            ax.plot(fpr, tpr, "k--", label=f"Estrato ESC/ERS (AUC {_n(r.comparadores['EstratoEscErs'][0])})")
        ax.plot([0, 1], [0, 1], color="0.8", lw=1)
        ax.set(xlabel="1 − especificidad", ylabel="Sensibilidad",
               title=f"ROC en pacientes nuevos (desde {r.corte:%m/%Y})")
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(carpeta / "roc_validacion_temporal.png", dpi=130)
        plt.close(fig)
        hechos.append("roc_validacion_temporal.png")

        fig, ax = plt.subplots(figsize=(5.5, 5))
        for m in r.modelos.values():
            cal = m.temporal.calibracion
            ax.plot([c.ProbabilidadMedia for c in cal], [c.Observada for c in cal], "o-", label=m.nombre)
        ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--", label="calibración perfecta")
        ax.set(xlabel="Probabilidad predicha (media del tercio)", ylabel="Mortalidad observada",
               title="Calibración por tercios", xlim=(0, 1), ylim=(0, 1))
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(carpeta / "calibracion.png", dpi=130)
        plt.close(fig)
        hechos.append("calibracion.png")

    if r.shap is not None:
        plt.figure()
        shap.plots.beeswarm(r.shap.valores, max_display=14, show=False)
        plt.title(f"SHAP · {r.elegido} (puntos de probabilidad)")
        plt.tight_layout()
        plt.savefig(carpeta / "shap_beeswarm.png", dpi=130)
        plt.close("all")
        hechos.append("shap_beeswarm.png")
    return hechos


def markdown(r: ResultadoLaboratorio, archivo_onnx: str | None, diferencia_onnx: float | None,
             imagenes: list[str], origen: str) -> str:
    c = r.confianza()
    lineas = [
        f"# Modelo de mortalidad a {HORIZONTE_MESES} meses · laboratorio Python",
        "",
        f"> **EXPERIMENTAL.** {c['Conclusion']}",
        "",
        f"- Datos: {origen}",
        f"- Fecha: {r.fecha:%d/%m/%Y %H:%M} UTC · features {VERSION_FEATURES}",
        f"- Pacientes: {r.n_total} en el dataset, {r.excluidos} censurados antes de {HORIZONTE_MESES} meses (excluidos), "
        f"**{r.n_elegibles} elegibles con {r.eventos} fallecidos** dentro del plazo.",
        f"- Validación: **{r.tipo_validacion}**"
        + (f": entrenamiento con los que empezaron antes de {r.corte:%m/%Y}, prueba con {r.n_prueba} pacientes "
           f"nuevos ({r.eventos_prueba} fallecidos)." if r.corte is not None else
           " (no hay suficientes fallecimientos recientes para una validación temporal)."),
        "",
        "## Modelos",
        "",
        "| Modelo | AUC VC (todos) | AUC VC (entrenamiento) | AUC pacientes nuevos [IC 95 %] | Brier (ref.) | Conclusión |",
        "|---|---|---|---|---|---|",
    ]
    for m in r.modelos.values():
        t = m.temporal
        lineas.append(
            f"| {'**' + m.nombre + '** ✔' if m.nombre == r.elegido else m.nombre} "
            f"| {_n(m.auc_cv)} ± {_n(m.auc_cv_desvio)} | {_n(m.auc_cv_entrenamiento)} "
            f"| {_n(t.auc) if t else '—'} [{_n(t.inf) if t else '—'}–{_n(t.sup) if t else '—'}] "
            f"| {_n(t.brier) if t else '—'} ({_n(t.brier_referencia) if t else '—'}) "
            f"| {t.conclusion if t else '—'} |")
    lineas += ["", f"**Elegido: {r.elegido}.** {r.motivo_eleccion}", ""]
    for m in r.modelos.values():
        lineas.append(f"- *{m.nombre}*: {m.descripcion}")

    if r.comparadores:
        lineas += ["", "## Guías en los mismos pacientes nuevos", "", "| Puntaje | AUC | Pacientes |", "|---|---|---|"]
        etiquetas = {"EstratoEscErs": "Estrato ESC/ERS 2022", "Compera": "COMPERA", "RevealLite2": "REVEAL Lite 2",
                     "Compera20": "COMPERA 2.0"}
        for k, (a, n) in r.comparadores.items():
            lineas.append(f"| {etiquetas[k]} | {_n(a)} | {n} |")

    elegido = r.modelos[r.elegido].temporal
    if elegido:
        lineas += ["", f"## Calibración ({r.elegido}, pacientes nuevos)", "",
                   "| Tramo | N | Probabilidad media | Mortalidad observada |", "|---|---|---|---|"]
        for t in elegido.calibracion:
            lineas.append(f"| {t.Tramo} | {t.N} | {_n(t.ProbabilidadMedia)} | {_n(t.Observada)} |")

    if r.shap is not None:
        lineas += ["", f"## Qué pesó en el modelo (SHAP, {r.elegido})", "",
                   "Media del valor SHAP absoluto: cuántos puntos de probabilidad mueve cada variable en promedio.", "",
                   "| # | Variable | Media \\|SHAP\\| | Valor alto → |", "|---|---|---|---|"]
        for i, fila in r.shap.importancia.iterrows():
            lineas.append(f"| {i + 1} | {fila['nombre']} | {_n(fila['media_abs_shap'], 4)} | {fila['valor_alto']} |")

    if archivo_onnx:
        lineas += ["", "## ONNX", "",
                   f"`{archivo_onnx}`: entrada `X` float32 [N, 14] con NaN para el dato faltante, salida "
                   f"`probabilities` [N, 2]. Diferencia máxima con scikit-learn: {diferencia_onnx:.1e}.",
                   "Se sirve desde cualquier lenguaje con ONNX Runtime. Ver el README."]
    if imagenes:
        lineas += ["", "## Gráficos", ""] + [f"![{i}]({i})" for i in imagenes]
    return "\n".join(lineas) + "\n"


def guardar(r: ResultadoLaboratorio, carpeta: Path, archivo_onnx: str | None, diferencia_onnx: float | None,
            origen: str) -> Path:
    carpeta.mkdir(parents=True, exist_ok=True)
    imagenes = graficos(r, carpeta)
    (carpeta / "reporte.md").write_text(markdown(r, archivo_onnx, diferencia_onnx, imagenes, origen), encoding="utf-8")
    metricas = {
        "elegido": r.elegido,
        "motivo": r.motivo_eleccion,
        "confianza_por_modelo": {n: r.confianza(n) for n in r.modelos},
        "shap": r.shap.importancia.to_dict(orient="records") if r.shap is not None else [],
    }
    (carpeta / "metricas.json").write_text(json.dumps(metricas, ensure_ascii=False, indent=2), encoding="utf-8")
    return carpeta / "reporte.md"
