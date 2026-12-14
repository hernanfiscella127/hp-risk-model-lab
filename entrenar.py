"""Entrena, valida, explica y exporta a ONNX el modelo de mortalidad a 12 meses.

Ejemplos:
    python entrenar.py --sinteticos 800                 # cohorte inventada (no necesita datos reales)
    python entrenar.py --datos dataset-riesgo-V5.csv    # CSV con las columnas de esquema.COLUMNAS

Deja en --salida (por defecto salidas/AAAAMMDD-HHMMSS/): HPRiskModelV5.onnx, reporte.md, metricas.json y gráficos.
⚠️ Con datos reales, la carpeta de salida contiene información derivada de pacientes: no se commitea (está en
.gitignore) ni se comparte fuera del servicio.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from datetime import datetime
from pathlib import Path

from modelo_riesgo import esquema, onnx_export, reporte, sinteticos
from modelo_riesgo.laboratorio import DatosInsuficientes, evaluar


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Laboratorio del modelo de riesgo (Python → ONNX).")
    origen = p.add_mutually_exclusive_group(required=True)
    origen.add_argument("--datos", type=Path, help="CSV exportado por la API.")
    origen.add_argument("--sinteticos", type=int, metavar="N", help="Generar N pacientes sintéticos.")
    p.add_argument("--salida", type=Path, default=None)
    p.add_argument("--semilla", type=int, default=42)
    p.add_argument("--shap-filas", type=int, default=200, help="Pacientes a explicar con SHAP (0 = no explicar).")
    p.add_argument("--sin-onnx", action="store_true", help="No exportar el modelo.")
    args = p.parse_args(argv)

    warnings.filterwarnings("ignore", category=FutureWarning)
    salida = args.salida or Path("salidas") / datetime.now().strftime("%Y%m%d-%H%M%S")

    try:
        if args.datos:
            df = esquema.cargar(args.datos)
            descripcion = f"{args.datos.name} (exportado de la API)"
        else:
            df = sinteticos.generar_cohorte(args.sinteticos, semilla=args.semilla)
            descripcion = f"cohorte SINTÉTICA de {args.sinteticos} pacientes (semilla {args.semilla})"
        r = evaluar(df, semilla=args.semilla, shap_filas=args.shap_filas)
    except (esquema.DatasetInvalido, DatosInsuficientes) as e:
        print(f"✖ {e}", file=sys.stderr)
        return 2

    archivo = diferencia = None
    if not args.sin_onnx:
        archivo = f"HPRiskModel{esquema.VERSION_FEATURES}.onnx"
        diferencia = onnx_export.exportar(r.modelo_final, r.elegido, r.confianza(), esquema.matriz(df), salida / archivo)

    ruta = reporte.guardar(r, salida, archivo, diferencia, descripcion)
    c = r.confianza()
    print(f"✔ {r.n_elegibles} pacientes elegibles, {r.eventos} fallecidos a {esquema.HORIZONTE_MESES} meses.")
    for m in r.modelos.values():
        t = m.temporal
        print(f"  {m.nombre:<18} AUC VC {m.auc_cv:.3f}" + (f" · pacientes nuevos {t.auc:.3f} [{t.inf:.3f}–{t.sup:.3f}]" if t and t.inf else ""))
    print(f"  Elegido: {r.elegido}. {c['Conclusion']}")
    if archivo:
        print(f"  ONNX: {salida / archivo} (diferencia con scikit-learn {diferencia:.1e})")
    print(f"  Reporte: {ruta}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
