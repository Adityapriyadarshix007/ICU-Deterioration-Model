# ICU Deterioration Prediction

Reproducibility repository for:

> **Systematic Evaluation of Conventional Imputation Strategies and Missingness
> Indicators for Recall-Constrained Prediction of SOFA-Defined Organ
> Dysfunction Progression**

MIMIC-IV v3.1 — adult first ICU stays (n = 39,130) — outcome ΔSOFA ≥ 2 at hours 6–18
(prevalence 18.91%).

---

## Environment

Tested on **Python 3.9.6**. Install pinned dependencies:

    pip install -r backend/requirements.txt

A full transitive lock is provided in `backend/requirements.lock.txt`.

---

## Data

MIMIC-IV v3.1 is a credentialed dataset available through PhysioNet.
**Raw clinical data are not redistributed.** To run the pipeline:

1. Obtain credentialed access to MIMIC-IV v3.1 from PhysioNet.
2. Place the compressed files under `backend/data/`:
   - `backend/data/icu/*.csv.gz` — required: `icustays`, `chartevents`,
     `inputevents`, `d_items` (remaining ICU tables are used only to build views)
   - `backend/data/hosp/*.csv.gz` — required: `admissions`, `patients`,
     `labevents`, `d_labitems` (remaining hosp tables are used only to build views)
3. From `backend/app/`, run Phase 1 to create DuckDB views and validate data:

       cd backend/app
       python3 main.py     # DuckDB views + data validation

---

## Pipeline (run in order)

    cd backend/app
    source ../venv/bin/activate
    export PYTHONPATH=..
    python3 main.py                              # Phase 1 — data setup
    python3 phase2.py                            # cohort construction
    python3 phase3.py --all                      # feature extraction (tabular)
    python3 phase3b_sequences.py                 # sequence extraction (CNN-LSTM)
    python3 phase4.py                            # preprocessing (whitelist / split / scale)
    python3 phase5_missingness_analysis.py       # Cramér's V + MCAR + missingness
    python3 phase6.py --tier all                 # 24-config grid + final refit
    python3 phase6_generate_oof.py               # tree OOF predictions
    python3 phase6b_cnn_lstm.py                  # CNN-LSTM + attention
    python3 phase6b_experiments.py               # 3 variants (baseline/no-masks/simplified)
    python3 phase7.py                            # SHAP, threshold, DCA, calibration
    python3 phase7b_cnn_lstm_interpretability.py # CNN-LSTM permutation + mask ablation
    python3 phase7c_statistical_comparison.py    # DeLong / bootstrap / McNemar + Figs 8–9
    python3 phase7c_plot_discrimination_bars.py  # Fig. 7

Fixed `RANDOM_STATE = 42` is defined in `backend/app/config.py`.

---

## Reproducing the figures

All figure files are under `output/figures/`.

| Fig. | Script | Output file |
|---|---|---|
| 1 | schematic — see `figures_schematic/` | `fig1_cnn_arch.png` |
| 2 | `phase5_missingness_analysis.py` | `phase5_cramers_v_bar.png` |
| 3 | `phase6.py` | `phase6_heatmap_auprc_with_masks.png` |
| 4 | `phase6.py` | `phase6_heatmap_auprc_without_masks.png` |
| 4 | `phase7.py` | `phase7_calibration.png` |
| 5 | `phase7.py` | `phase7_dca.png` |
| 6 | `phase7.py` | `phase7_shap_bar.png` |
| 7 | `phase7c_statistical_comparison.py` | `phase7c_test_discrimination_bars.png` |
| 8 | `phase7c_statistical_comparison.py` | `phase7c_roc_comparison.png` |
| 9 | `phase7c_statistical_comparison.py` | `phase7c_pr_comparison.png` |

## Reproducing the tables

All files are under `output/tables/`.

| Table | File(s) |
|---|---|
| 7 | `cohort_summary.txt` |
| 8 | `phase5_missingness_vs_outcome.csv` |
| 9 | `phase7_test_metrics_at_0.5.csv`, `phase6b_test_metrics_single.csv`, `phase6b_test_metrics_ensemble.csv`; AUPRC CIs from `phase7_bootstrap_cis.csv`, `phase7b_bootstrap_cis.csv`, `phase6b_test_predictions.csv` |
| 10, 11 | `interaction_results_all.csv` |
| 12 | `phase6b_cv_summary.csv`, `phase6b_test_metrics_single.csv`, `phase6b_test_metrics_ensemble.csv` |
| 13 | `phase7_test_predictions.csv`, `phase7_bootstrap_cis.csv` |
| 14 | `phase7_test_predictions.csv`, `phase7_threshold_tuning.csv` |
| 15 | `phase7_feature_importance.csv` |
| 16 | `phase7c_report.txt` |

---

## Selected model & threshold

- **Configuration:** Zero imputation + LightGBM + 40 missingness masks
  (120 numeric + 40 masks = 160 features)
- **Model:** `outputs/models/phase6_final_model.pkl`
- **Config:** `outputs/models/phase6_final_config.pkl`
- **Serving manifest (JSON):** `outputs/models/serving_pipeline.json`
- **Feature list:** `outputs/tables/feature_cols.txt`
- **Operating threshold:** 0.38 (OOF-selected; `outputs/tables/phase7_threshold_source.csv`
  reports `oof_train`)
- **OOF predictions:** `outputs/tables/phase6_oof_train_predictions.csv`


Key test-set metrics:

- AUROC 0.801, AUPRC 0.571 (threshold 0.50; Table 9)
- At threshold 0.38 (Table 13): recall 0.825, precision 0.322, specificity 0.594,
  NPV 0.936, F1 0.463, Brier 0.167, ~49 alerts per 100 patients

---

## Repository structure

    ICU-Deterioration-Prediction/
    ├── LICENSE
    ├── README.md
    ├── requirements.txt                # optional root copy of backend/requirements.txt
    ├── figures_schematic/              # Fig. 1 schematic + editable source
    └── backend/
        ├── requirements.txt            # pinned
        ├── requirements.lock.txt       # full lock
        └── app/
            ├── config.py
            ├── database.py
            ├── data_loader.py
            ├── preprocess/cohort.py
            ├── main.py … phase7c_plot_discrimination_bars.py
            └── output/
                ├── environment_info.json
                ├── tables/
                ├── figures/
                ├── models/
                └── sequences/

---

## Licence

MIT — see `LICENSE`.

---

## Contact

Corresponding author: **E. Nirmala** — nirmalalochan@gmail.com
Department of Computer Science and Engineering,
VIT Bhopal University, Bhopal, Madhya Pradesh, India

Co-authors: Aditya Priyadarshi, Anusha Gupta, Harshika Sharma, Vidhi Shukla,
Sweta Kumari.
