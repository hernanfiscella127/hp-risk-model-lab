# HP risk model lab: 12-month mortality, temporal validation, SHAP and ONNX

> 🇦🇷 *Laboratorio de un modelo experimental de mortalidad a 12 meses en hipertensión pulmonar. El código y los mensajes están en español; este README, en inglés.*

This lab trains and validates an **experimental** model that predicts 12-month mortality in pulmonary hypertension (PH). It compares the model against the risk scores clinicians already use, explains it with SHAP, and exports it to **ONNX** so a .NET API can serve it.

It is the Python side of a real clinical registry application that I develop (ASP.NET Core 8 + ML.NET). The lab reproduces that API's validation rules exactly, so a model trained here reads the same as one trained in production.

**Data: this repository contains synthetic data only.** `modelo_riesgo/sinteticos.py` generates a plausible PH cohort:

- a latent severity drives all the variables;
- values are missing in blocks (no right-heart catheterisation, no echo…);
- there are threshold effects and censoring.

No patient data is used here or included.

## What it does

| Step | How |
|---|---|
| Label | Death within 12 months of baseline. Patients censored before 12 months are excluded, not counted as survivors. |
| Validation | **Temporal split**: train on the oldest 70 %, test on the newest patients. A 5-fold stratified CV is kept as reference only. |
| Metrics | AUC with a 95 % bootstrap CI (200 resamples, fixed seed), Brier score against the base-rate reference, calibration by tertiles. |
| Clinical benchmark | AUC of the **ESC/ERS 2022 risk stratum, COMPERA, REVEAL Lite 2 and COMPERA 2.0** on the *same* test patients. The model "adds value" only if its whole CI lies above the guideline stratum. |
| Models | L2 logistic regression (mean imputation + missing-value indicators, replicating the ML.NET pipeline) vs. a shallow, regularised histogram gradient boosting with native NaN handling. |
| Model selection | Cross-validation **inside the training period** only, so the test patients never influence the choice. The simpler model wins unless the other beats it by more than 0.01 AUC. |
| Explainability | SHAP permutation explainer on the predicted probability, so effects read as percentage points. |
| Deployment | `skl2onnx` export with NaN-aware input. MissingIndicator has no skl2onnx converter, so the lab registers its own (`IsNaN` → `Cast`). Parity with scikit-learn is checked before writing (max diff ≈ 2e-7). Metadata (feature list and order, horizon, metrics) lets the consuming API reject an incompatible model. |

An example run on the synthetic cohort is in [`docs/ejemplo/reporte.md`](docs/ejemplo/reporte.md). It includes the ROC, calibration and SHAP plots.

The honest result: on this cohort **neither model beats the guideline stratum**, and the report says so. Showing that a model does *not* add value is part of the job.

![SHAP](docs/ejemplo/shap_beeswarm.png)

## Run it

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python entrenar.py --sinteticos 800              # → salidas/<timestamp>/{HPRiskModelV5.onnx, reporte.md, …}
python -m pytest tests                           # 27 tests
```

`entrenar.py --datos file.csv` accepts any CSV with the columns of `modelo_riesgo/esquema.py`. The file is validated first: unknown or missing columns, bad labels or bad dates are rejected with a clear message.

## Layout

```
modelo_riesgo/
  esquema.py         data contract (columns, order, validation)
  sinteticos.py      synthetic PH cohort
  evaluacion.py      label, temporal cut, AUC + bootstrap CI, Brier, calibration, conclusion
  modelos.py         candidate pipelines
  laboratorio.py     validation, guideline comparison, model selection
  explicabilidad.py  SHAP
  onnx_export.py     ONNX export, custom converter, parity check, metadata
  reporte.py         markdown report + plots
entrenar.py          CLI
tests/               pytest: metrics match the C# test cases, schema, ONNX parity, CLI
```

## Stack

Python 3.14 · pandas · NumPy · scikit-learn · SHAP · skl2onnx / ONNX Runtime · matplotlib · pytest. On the .NET side, the model is served with `Microsoft.ML.OnnxRuntime` behind a configuration flag (off by default, ML.NET remains the default engine).

*Not a medical device. The model is experimental and is not meant to guide clinical decisions.*

## License

[MIT](LICENSE)
