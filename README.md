# 🩺 MediPredict AI

A unified multi-disease clinical risk screening platform built with
Streamlit. One login-protected dashboard, four AI prediction modules:

| Module | Status | Model source |
|---|---|---|
| ❤️ Heart Disease | ✅ Ready | `models/heart/` (`model.pkl`, `scaler.pkl`, `columns.pkl`) |
| 🩸 Diabetes | ✅ Ready | `models/diabetes/` (`model.pkl`, `scaler.pkl`, `feature_columns.pkl`) |
| 🫘 Kidney Disease (CKD) | 🚧 Pending | `models/kidney/` — needs `ckd_final_model.pkl` + `model_metadata.json` (pipeline scripts + logo included, raw `kidney_disease.csv` still needed) |
| 🧬 Liver Disease | ✅ Ready | `models/liver/` (`model.pkl`, `scaler.pkl`, `meta.pkl`, trained on the ILPD dataset — test accuracy ~74%, AUC ~0.80) |

## Project structure

```
MediPredict_AI/
├── app.py                        # Home page: login + dashboard
├── common.py                     # Shared styling, navbar, auth helpers
├── pages/
│   ├── 1_❤️_Heart_Disease.py
│   ├── 2_🩸_Diabetes.py
│   ├── 3_🫘_Kidney_Disease.py     # auto-activates once model files are added
│   └── 4_🧬_Liver_Disease.py      # auto-activates once model files are added
├── models/
│   ├── heart/     (model.pkl, scaler.pkl, columns.pkl)
│   ├── diabetes/  (model.pkl, scaler.pkl, feature_columns.pkl)
│   ├── kidney/    (empty — drop ckd_final_model.pkl + model_metadata.json here)
│   └── liver/     (model.pkl, scaler.pkl, meta.pkl — trained on ILPD)
├── assets/
│   └── kidney_logo.png           # CKD logo, shown on the kidney page
├── kidney_pipeline_reference/    # EDA / feature-selection / training scripts for CKD
├── liver_pipeline_reference/     # train_model.py + liver_data.csv used to train the liver model
├── .streamlit/config.toml        # theme
└── requirements.txt
```

## Running it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Streamlit will automatically detect the `pages/` folder and build the
sidebar navigation for you — no extra wiring needed.

## Logging in

This demo ships with a simple in-memory login (see `DEMO_USERS` in
`common.py`) so the whole site is access-gated:

```
username: admin     password: admin123
username: doctor    password: doctor123
username: patient   password: patient123
```

⚠️ **This is a demo login only** — credentials live in plain text in the
code and there's no session persistence across restarts. Before deploying
publicly, swap `common.py`'s `do_login`/`DEMO_USERS` for a real
authentication backend (e.g. `streamlit-authenticator` with hashed
passwords, or an external identity provider).

## Activating the Kidney Disease module

1. Provide `data/kidney_disease.csv` (the raw CKD dataset).
2. Run, in order:
   ```bash
   python kidney_pipeline_reference/01_eda_and_cleaning.py
   python kidney_pipeline_reference/02_feature_selection.py
   python kidney_pipeline_reference/03_model_training.py
   ```
3. This produces `models/ckd_final_model.pkl` and
   `models/model_metadata.json` — move both into `models/kidney/`.
4. Reload the app; the Kidney Disease page activates automatically.

## Liver Disease module

Live and working. Trained on the Indian Liver Patient Dataset (ILPD) with a
`RandomForestClassifier` (test accuracy ≈ 74%, AUC ≈ 0.80). The page shows:
- Age, gender, and 8 liver function test inputs (bilirubin, proteins,
  albumin, A/G ratio, SGPT, SGOT, alkaline phosphotase)
- Risk prediction with probability breakdown and a progress bar
- A feature-importance chart pulled from `meta.pkl`
- A downloadable CSV report of the submitted values + result

To retrain on new data, edit `liver_pipeline_reference/train_model.py` and
its `liver_data.csv`, then re-run it and copy the three resulting `.pkl`
files into `models/liver/`.

## Disclaimer

MediPredict AI provides AI-generated risk estimates for educational and
screening-support purposes only. It is not a diagnostic tool and does not
replace professional medical advice.
