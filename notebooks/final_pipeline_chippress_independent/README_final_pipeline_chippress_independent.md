# Independent Final Pipeline — ChipPress Demonstration

**Dissertation:** Explainable Identification of Operational Drivers of High-Energy Consumption in Production Systems  
**MSc Applied Artificial Intelligence | University of Warwick WMG | 2026**

---

## What This Folder Is

This is the **independent supervisor-facing pipeline**. It can reproduce all core results
from raw SPARK ZIP files through to final model performance, SHAP explanations, and
ChipPress machine-level association analysis — without relying on pre-existing processed files.

The `final_pipeline_chippress/` folder (sibling of this one) starts from pre-computed
Parquet files. This folder starts from the raw compressed ZIPs.

---

## Run Order

```
01 → 02 → 03 → 04 → 05 → 06
```

| # | Notebook | Inputs | Outputs |
|---|----------|--------|---------|
| 01 | `01_raw_zip_to_1min_preprocessing_totalload_and_chippress.ipynb` | Raw SPARK ZIPs (EPI_TotalLoad, EPI_ChipPress) | `totalload_2022_multichannel_1min.parquet`, `chippress_2022_multichannel_1min.parquet` |
| 02 | `02_state_transition_and_temporal_feature_engineering_totalload.ipynb` | `totalload_2022_multichannel_1min.parquet` | `totalload_2022_state_temporal_features.parquet` |
| 03 | `03_high_energy_classification_model_totalload.ipynb` | `totalload_2022_state_temporal_features.parquet` | RF + LR model performance |
| 04 | `04_shap_explainability_and_feature_driver_analysis.ipynb` | Same Parquet (re-trains RF) | SHAP importance, beeswarm, RF vs SHAP comparison |
| 05 | `05_machine_level_chippress_driver_analysis.ipynb` | Both 1-min Parquets | ChipPress contribution analysis |
| 06 | `06_results_summary_and_engineer_facing_interpretation.ipynb` | CSVs from `data/outputs/` | Consolidated findings |

---

## Default Mode: Safe Validation (FORCE_REBUILD = False)

Both Notebook 01 and Notebook 02 include a `FORCE_REBUILD` flag.

**Default (`FORCE_REBUILD = False`):**
- If the output Parquet already exists, the notebook validates and summarises it.
- Nothing is overwritten.
- Safe to run repeatedly.

**Rebuild mode (`FORCE_REBUILD = True`):**
- The notebook reads the raw SPARK ZIP files and rebuilds the Parquet from scratch.
- Existing Parquets are overwritten.
- This is the reproducible rebuild path.

---

## Raw ZIP Safety Rules

- Raw SPARK ZIP files (`EPI_TotalLoad.zip`, `EPI_ChipPress.zip`, etc.) are **never extracted to disk**.
- All reading uses Python `zipfile` + `io.BytesIO` in-memory streaming.
- No raw ZIP file is created, renamed, moved, modified, or deleted.

---

## Raw Data Location

```
C:\Users\ayush\Downloads\Dissertation_Dataset\10.35097-bjdg3m3rg5jv3skk\data\dataset\
```

Notebook 01 will raise a clear error if this path is not found when `FORCE_REBUILD = True`.

---

## Preprocessing Decisions (Notebooks 01 → 02)

| Decision | Setting |
|----------|---------|
| Timezone | Europe/Berlin (ambiguous→NaT, nonexistent→shift_forward) → UTC |
| 5-second grid | Full-year UTC grid from local 01-Jan 00:00:00 to 31-Dec 23:59:55 |
| Gap interpolation | Linear, limit=12 steps (1 minute); longer gaps remain NaN |
| 1-min aggregation | resample('1min').agg() — mean, std, max, min per channel |
| HE label | 95th percentile of P_total_mean; computed independently per machine |
| K-means k selection | Smallest k within 0.01 of peak silhouette score |
| State duration | Gap-reset cumsum segments — resets at data gaps and state changes |
| Prediction-safe features | All lag/rolling features shifted so no future leakage |
| Gap-safe target | next-minute label invalidated where time gap ≠ 1 minute |

---

## Current Scope

This pipeline covers:

1. **TotalLoad next-minute high-energy prediction** (Random Forest + Logistic Regression)
2. **SHAP-based explanation** of TotalLoad RF predictions
3. **ChipPress machine-level association analysis** (one machine at 1-minute resolution)

**Not yet covered:**
- EPI_SolderOven and EPI_WashingMachine at 1-minute resolution
- Multi-year validation (2018–2024)
- Full 22-machine attribution

---

## Key Results Reference

| Metric | Value |
|--------|-------|
| TotalLoad RF test F1 | 0.783 |
| TotalLoad RF test PR-AUC | 0.806 |
| TotalLoad RF test ROC-AUC | 0.969 |
| Top SHAP feature | P_total_lag_1 (mean \|SHAP\| = 0.053) |
| RF vs SHAP Spearman | 0.860 |
| RF vs SHAP top-5 overlap | 5/5 |
| ChipPress overall HE share | 1.91% |
| ChipPress active-only HE share | ~51.6% (when running) |
| ChipPress active rate during HE | 2.96% vs 0.98% normal |

---

## Relationship to Development Notebooks

This independent pipeline consolidates logic from these development notebooks:

| Development NB | What it contributes to this folder |
|---|---|
| `notebooks/03b_load_chippress_multichannel.ipynb` | ChipPress preprocessing logic → NB01 |
| `notebooks/15_totalload_multichannel_features.ipynb` | TotalLoad preprocessing logic → NB01 |
| `notebooks/16_totalload_state_temporal_features.ipynb` | K-means + feature engineering → NB02 |
| `notebooks/17_totalload_predict_next_high_energy.ipynb` | Model training → NB03 |
| `notebooks/18_totalload_shap_explanations.ipynb` | SHAP analysis → NB04 |
| `notebooks/19_machine_level_driver_analysis.ipynb` | ChipPress association → NB05 |
| `notebooks/20_results_summary_for_dissertation.ipynb` | Consolidated findings → NB06 |

The development notebooks remain unchanged and are the authoritative reference.
