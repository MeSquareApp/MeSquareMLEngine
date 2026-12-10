# Testing Guide

This document explains how the MeSquareMLEngine test suite works, the commands
to run it, and the expected output or behavior of every test.

## Overview

The tests are **fast, dependency-free unit and API tests**. Nothing outside the
repo is needed: the database, the R/AHAprevent package, and trained model
artifacts are all mocked or synthesized.

- **Training data** is synthetic (`synthetic_frame` in `conftest.py`): an
  NHANES-shaped Polars frame with a simple planted signal, so LightGBM learns
  something without a database.
- **Models** are tiny (20 trees, one config) and trained on demand into
  pytest's `tmp_path` — no `artifacts/` directory is read or written.
- **The prior** in twin tests is a `StubPrior` that returns fixed log-normal
  quantiles, so twin behavior is asserted against known numbers instead of a
  trained model's output.
- **The R call** (`AHAprevent`) is replaced by `fake_prevent_base`, a stand-in
  whose risk rises with SBP and total cholesterol.
- The only real-dependency tests are in `test_prevent_official.py`, which
  **skip automatically** when R or the AHAprevent package is not installed.

Expected result on a machine without R: `144 passed, 3 skipped in ~30s`.
With R + AHAprevent installed: `147 passed`.

## Test files

| File | Tests | What it covers |
|---|---|---|
| `conftest.py` | — | Shared fixtures: synthetic data, tiny trained bundles, stubs, record builders |
| `test_activation.py` | 6 | Activation registry round-trip, validation rules, committed registry |
| `test_calibration.py` | 7 | Age bands, calibration groups, Mondrian conformal widening, subgroup coverage gaps |
| `test_distributions.py` | 3 | Log-normal band math: `log_sigma`, drift over time, quantile round-trip |
| `test_egfr.py` | 6 | CKD-EPI 2021 eGFR equation vs published reference values |
| `test_evaluation_pipeline.py` | 3 | Lab-stage evaluation and activation registry writing |
| `test_feature_engineering.py` | 5 | Category level inference, record-to-frame conversion, encoding |
| `test_lab_anchor.py` | 5 | Lab-anchored bands, reference change values, anchor reset on treatment/pregnancy |
| `test_model_artifact.py` | 7 | Bundle save/load, metadata, version selection, legacy widening format |
| `test_model_evaluation.py` | 12 | Survey-weighted pinball loss, coverage, skill score, conformal widening |
| `test_model_trainer.py` | 8 | LightGBM quantile training, grouped CV, survey weights |
| `test_predict_api.py` | 5 | `GET /health` and `POST /v1/predict` with a tiny trained model |
| `test_prediction_pipeline.py` | 4 | Online `QuantilePredictor`: labels, batch/single parity, widening, version |
| `test_prevent.py` | 8 | PREVENT wrapper with the R call mocked |
| `test_prevent_official.py` | 3 | Real R/AHAprevent package against published references (skips if missing) |
| `test_record_ingestion.py` | 23 | Record parsing, alias mapping, unit conversion, validation, derived values |
| `test_residual_model.py` | 5 | Wearable residual model training, activation gate, save/load |
| `test_risk.py` | 8 | PREVENT risk assembly, risk-basis classification, categories, out-of-range |
| `test_shadow_store.py` | 3 | Shadow prediction writes to the database (fake engine) |
| `test_simulation.py` | 1 | Simulated repeat-lab evaluation metrics |
| `test_training_pipeline.py` | 4 | End-to-end offline training with synthetic data |
| `test_twin_api.py` | 4 | `POST /v1/twin/state` with stubbed prior and PREVENT |
| `test_twin_pipeline.py` | 14 | Digital twin state assembly: staging, anchor resets, shadow mode, hashing |
| `test_wearable_windows.py` | 3 | Wearable feature windows: coverage, Theil-Sen slope, feature vector |

Total: **147 collected** (144 pass, 3 skip without R).

## How the infrastructure works (`conftest.py`)

### 1. Synthetic training data

`synthetic_frame(n_rows=120, seed=0)` builds a Polars frame with every feature
column the models read (`sex`, `age`, `race_eth`, `weight_kg`, `waist_cm`,
`smoking`, diabetes flags, survey weights, design clusters) plus the five
targets (`non_hdl`, `hdl`, `hba1c`, `egfr`, `sbp`) generated with a simple
planted signal (e.g. `non_hdl = 100 + 0.4*age + 0.3*waist + noise`). Fixed
seed, so results are reproducible.

### 2. Tiny trained bundle

The `tiny_bundle` fixture trains 5 targets x 3 quantiles x 20 trees on
`synthetic_frame()`, saves the bundle to `tmp_path` with `build_bundle`, and
loads it back with `QuantileModelBundle.load` — exercising the full artifact
round-trip in every test that needs a model. The `predictor` fixture wraps it
in a `QuantilePredictor`.

### 3. Stub prior and fake PREVENT

Twin tests never touch a trained model or R:

- `StubPrior.predict_quantiles()` returns fixed log-normal quantiles per
  target (medians 150/50/5.5/90/125), so assertions use known numbers.
- The `mock_prevent` fixture monkeypatches
  `src.components.prevent._call_prevent_base` with `fake_prevent_base`
  (risk = `sbp/20 + tc/100 + sex`, scaled per outcome and horizon) and forces
  `prevent_available()` to `True`.
- `make_registry(lab=True, wearable=False)` builds an `ActivationRegistry`
  with the lab stage active for every biomarker and wearables off by default.
- The `engine` fixture is a `TwinEngine(prior=stub_prior, registry,
  prevent_version="test")`.

### 4. Record builders

`lab_record(abbr, value, unit, day)` builds one record in the API input shape;
`full_panel()` builds a complete panel (TC, HDL, HBA1C, creatinine, home BP);
`wearable_records(metric, values, unit, start)` builds daily wearable
summaries (NaN skips a day). All anchored to `START = 2026-01-01` so date math
is deterministic.

## Running the tests

All commands are run from the project root (`MeSquareMLEngine/`).
Prerequisites:

1. `uv sync` (creates `.venv` with all dependencies).
2. On macOS, LightGBM needs `libomp` — if it is missing you get
   `OSError: ... lib_lightgbm.dylib ... Library not loaded: @rpath/libomp.dylib`
   at collection time. Fix: `brew install libomp`.
3. R + AHAprevent is **optional**; without it the 3
   `test_prevent_official.py` tests skip.

### Basic commands

```bash
uv run pytest                     # run the whole suite
uv run pytest -v                  # verbose: one line per test
uv run pytest -q                  # quiet: dots only
uv run pytest tests/test_risk.py                        # one file
uv run pytest tests/test_risk.py::test_risk_basis       # one test
uv run pytest -k twin             # keyword match on test names
uv run pytest tests/test_egfr.py tests/test_risk.py     # multiple files
```

If another virtualenv is active in your shell, `uv run` may pick up the wrong
interpreter; use the project's own interpreter instead:

```bash
.venv/bin/python -m pytest
```

### Expected output

Full suite (no R installed):

```
................................
144 passed, 3 skipped in ~30s
```

- The 3 skipped tests are `test_prevent_official.py` (reason: "R or the
  AHAprevent package is not installed").
- With `R CMD INSTALL PREVENT/AHAprevent_1.1.0.tar.gz`, they run instead of
  skipping and the line reads `147 passed`.
- Most of the ~30s is the `tiny_bundle` fixtures training small LightGBM
  models.

### Debugging failures

```bash
uv run pytest -x                 # stop at the first failure
uv run pytest --lf               # re-run only what failed last time
uv run pytest -s                 # show print() output (disable capture)
uv run pytest -v -s tests/test_twin_pipeline.py::test_stage1_lab_band_is_centred_on_the_lab
```

## Test catalog: execution steps and expected behavior

Each test below can be run with
`uv run pytest tests/<file>.py::<test_name>` from the project root. What
follows is the expected behavior of every test when it passes.

### `tests/test_activation.py` (6 tests)

Run: `uv run pytest tests/test_activation.py`

| Test | Expected behavior |
|---|---|
| `test_round_trip` | `save_registry` then `load_registry` restores an equal registry; `lab_active("hdl")` and `wearable_active("hba1c")` are True, `wearable_active("egfr")` is False |
| `test_rules_are_enforced[egfr-lab-only]` | A registry with eGFR wearable active fails `validate()` with `ActivationError` (eGFR stays lab-only) |
| `test_rules_are_enforced[hdl-before-hba1c]` | A registry with HDL wearable active fails `validate()` (HbA1c must activate first) |
| `test_rules_are_enforced[sbp-not-in-order]` | A registry with SBP wearable active fails `validate()` (SBP is not in the activation order) |
| `test_missing_registry_raises` | `load_registry` on a nonexistent file raises `ActivationError` |
| `test_committed_registry_is_valid` | The committed `config/activation.json` loads and has no active wearable stages |

### `tests/test_calibration.py` (7 tests)

Run: `uv run pytest tests/test_calibration.py`

| Test | Expected behavior |
|---|---|
| `test_age_band[25.0-20-39]` | `age_band(25.0)` returns `"20-39"` |
| `test_age_band[59.5-40-59]` | `age_band(59.5)` returns `"40-59"` |
| `test_age_band[72.0-60+]` | `age_band(72.0)` returns `"60+"` |
| `test_age_band[10.0-unknown]` | `age_band(10.0)` returns `"unknown"` (outside modelled ages) |
| `test_calibration_groups_from_feature_matrix` | Three records get groups `["female:40-59", "male:60+", "unknown:20-39"]` |
| `test_mondrian_widening_differs_by_group_and_falls_back` | The noisier group gets a larger widening than the quiet group; a 10-row group is excluded and falls back to the pooled widening |
| `test_subgroup_coverage_reports_gap_in_points` | Coverage per sex is 1.0 (male) and 0.5 (female) with a 50-point gap; age-band gap is 100 * (1 - 2/3) |

### `tests/test_distributions.py` (3 tests)

Run: `uv run pytest tests/test_distributions.py`

| Test | Expected behavior |
|---|---|
| `test_log_sigma` | `log_sigma(0.07)` equals `sqrt(ln(1 + cv^2))` |
| `test_drift_grows_with_square_root_of_time` | 4 years of drift is 2x 1 year of drift; negative (past) days give 0.0 |
| `test_normal_from_quantiles_round_trips_through_band` | From quantiles {0.10: 40, 0.50: 50, 0.90: 62.5}: the median round-trips to 50, `low * high == 40 * 62.5`, and the SD matches the spread formula |

### `tests/test_egfr.py` (6 tests)

Run: `uv run pytest tests/test_egfr.py`

| Test | Expected behavior |
|---|---|
| `test_egfr_2021_reference_values[1-91.7]` | CKD-EPI 2021 for male (sex code 1), age 50, creatinine 1.0 gives 91.7 (published value) |
| `test_egfr_2021_reference_values[2-68.6]` | Same inputs for female (sex code 2) give 68.6 (published value) |
| `test_egfr_2021_rejects_unknown_sex` | `sex=3` raises `ValueError` |
| `test_array_returns_nan_for_unknown_sex_or_missing_input` | Array form returns a number for valid input and NaN for unknown sex or missing creatinine |
| `test_with_egfr_adds_nullable_column` | Polars `with_egfr` computes 91.7 for the filled row and `None` (null) for the missing-creatinine row |
| `test_add_egfr_matches_polars_version` | The pandas `add_egfr` matches the Polars `with_egfr` on the same data |

### `tests/test_evaluation_pipeline.py` (3 tests)

Run: `uv run pytest tests/test_evaluation_pipeline.py`

| Test | Expected behavior |
|---|---|
| `test_held_out_rows_are_a_cluster_split` | The held-out set is non-empty, less than half the frame, and every weight is positive |
| `test_evaluate_lab_stage_writes_a_valid_registry` | With synthetic data and the tiny bundle, `evaluate_lab_stage` writes a registry that reloads equal; all five lab targets active, no wearables active, and the evidence method is `"simulation"` |
| `test_holdout_predictions_are_calibrated_bands` | `holdout_predictions` returns one band per test row, shape `(n, 3)`, with p10 <= p50 <= p90 |

### `tests/test_feature_engineering.py` (5 tests)

Run: `uv run pytest tests/test_feature_engineering.py`

| Test | Expected behavior |
|---|---|
| `test_infer_category_levels_appends_unseen_levels_after_defaults` | Unseen levels (race 9.0, smoking "unknown") are appended after the defaults; known ones stay identical |
| `test_infer_category_levels_uses_defaults_for_missing_columns` | A frame with no categorical columns gets the default levels |
| `test_records_to_frame_ignores_unknown_keys_and_fills_missing` | Unknown keys are dropped, missing features become null, and the column order matches `FEATURES` |
| `test_prepare_features_encodes_categories_and_diabetes` | Sex/race/smoking categories encode to their level index; unseen levels become NaN; diabetes `" Yes "` encodes to 1.0 and `"borderline"` to 0.5 |
| `test_prepare_features_treats_absent_columns_as_missing` | A frame with only `age` yields a full-width feature matrix with NaN for absent columns |

### `tests/test_lab_anchor.py` (5 tests)

Run: `uv run pytest tests/test_lab_anchor.py`

| Test | Expected behavior |
|---|---|
| `test_lab_band_is_centred_on_the_lab_and_widens_with_time` | A band for an HDL lab of 50 is centred on 50 (roughly 44.4/50/56.3 the same day) and is wider one year later |
| `test_reference_change_is_asymmetric_on_the_log_scale` | The fall threshold is negative, the rise positive, and the rise is larger than the fall (log-scale asymmetry) |
| `test_change_flag[52.0-False]` | A repeat HDL of 52 vs a previous 50 is **not** a significant change; percent change and `previous_lab_id` are reported |
| `test_change_flag[65.0-True]` | A repeat HDL of 65 vs a previous 50 **is** a significant change |
| `test_anchoring_labs_resets_on_treatment_and_pregnancy` | Pre-statin labs are dropped for lipids, pre-BP-med labs for SBP, pregnancy drops everything, while SBP is unaffected by a statin start |

### `tests/test_model_artifact.py` (7 tests)

Run: `uv run pytest tests/test_model_artifact.py`

| Test | Expected behavior |
|---|---|
| `test_save_and_load_round_trip` | A saved bundle reloads with the same version, targets, quantiles, feature list, per-quantile models and interval widening |
| `test_save_writes_readable_metadata` | `metadata.json` contains version/targets but no `models` key (models stay in `model.joblib`) |
| `test_load_latest_picks_newest_version` | With three saved versions, `load_latest` returns `20260301T0000Z` |
| `test_load_latest_raises_without_bundles[False]` | `load_latest` on a nonexistent directory raises `ArtifactError` |
| `test_load_latest_raises_without_bundles[True]` | `load_latest` on an empty directory raises `ArtifactError` |
| `test_new_version_id_format` | A new version id looks like `20261103T1542Z` (length, `T` at position 8, `Z` suffix) |
| `test_load_reads_single_number_widening_from_older_bundles` | A legacy single-number widening (`{"hdl": 1.5}`) loads as `{"hdl": {"all": 1.5}}` |

### `tests/test_model_evaluation.py` (12 tests)

Run: `uv run pytest tests/test_model_evaluation.py`

| Test | Expected behavior |
|---|---|
| `test_pinball_loss_matches_definition` | Pinball loss for observed [1, 3] vs predicted [2, 2] at tau 0.9 equals `((1-tau)*1 + tau*1)/2` |
| `test_pinball_loss_uses_weights` | Weights [3, 1] rescale the same losses to `(3*0.1 + 1*0.9)/4` |
| `test_weighted_quantile_follows_the_weights` | Unweighted median of [1, 2, 3] is 2; upweighting 3 pulls it to 3 |
| `test_fix_crossing_sorts_each_row` | A crossed row [3, 1, 2] is sorted to [1, 2, 3] |
| `test_skill_score[1.0-2.0-0.5]` | Skill score of model loss 1 vs baseline 2 is 0.5 |
| `test_skill_score[2.0-2.0-0.0]` | Skill score of equal losses is 0.0 |
| `test_skill_score_is_nan_without_positive_baseline` | A zero baseline loss gives NaN |
| `test_weighted_coverage_and_interval_metrics` | Weighted coverage of [1..4] against an upper bound of 2.5 is 4/6; interval metrics report the same coverage and mean width 2.5 |
| `test_evaluate_target_returns_one_row_per_quantile_and_interval` | `evaluate_target` emits one row per tau with skill 0 (baseline vs itself) and an `"80%"` interval row |
| `test_weighted_quantile_handles_level_one` | The tau=1.0 weighted quantile is the maximum |
| `test_conformal_widening_restores_target_coverage` | A model at +-0.5 on N(0,1) data gets widening ~1.28-0.5, restoring ~80% coverage |
| `test_widen_interval_moves_only_the_bounds_and_keeps_order` | Widening 0.5 moves only p10/p90; extreme narrowing still leaves p10 <= p50 <= p90 |

### `tests/test_model_trainer.py` (8 tests)

Run: `uv run pytest tests/test_model_trainer.py`

| Test | Expected behavior |
|---|---|
| `test_config_name` | `{"num_leaves": 15, "min_child_samples": 50}` names as `leaves15_mcs50` |
| `test_make_lgbm_sets_quantile_objective` | The estimator uses objective `quantile`, `alpha=tau`, subsampling with `subsample_freq >= 1` |
| `test_labeled_rows_drops_missing_targets_and_unusable_weights` | Rows with NaN targets or non-positive/NaN weights are dropped from all arrays |
| `test_select_rows_subsets_every_array` | Row subsetting applies to features, values, weights and clusters |
| `test_cross_validate_picks_a_grid_config` | CV picks a config from the grid, one n_estimators per quantile (>= minimum), positive pinball, and monotone out-of-fold predictions |
| `test_cross_validate_never_splits_a_cluster` | A spy on fitting confirms train/validation cluster sets never overlap in any fold |
| `test_fit_final_and_predict_quantiles_are_ordered` | `fit_final` trains one model per quantile and predictions are non-decreasing across quantiles |
| `test_survey_weights_move_the_fitted_median` | Upweighting a high-outcome group pulls the fitted median from ~10 toward ~20 |

### `tests/test_predict_api.py` (5 tests)

Run: `uv run pytest tests/test_predict_api.py`

These hit the real FastAPI app through `TestClient`, with `_load_engine`
monkeypatched to a `TwinEngine` built on the tiny trained bundle and mocked
PREVENT.

| Test | Expected behavior |
|---|---|
| `test_health_reports_model_version` | `GET /health` returns `{"status": "healthy", "model_version": <bundle version>, "prevent": "test"}` |
| `test_predict_returns_population_bands_and_estimated_risk` | `POST /v1/predict` (200) returns predictions for all 5 targets with `basis: "population"`, ordered p10 <= p50 <= p90, a generated risk block with `risk_basis: "estimated"` and `risk_low <= risk_pct <= risk_high`, plus `model_versions.prior == "testbundle"` and an `input_hash` starting with `sha256:` |
| `test_predict_without_height_still_returns_bands` | Without `height_cm`, bands are still returned; `risk.status` is `not_generated` with `missing_inputs: ["height_cm"]` |
| `test_predict_rejects_unknown_ethnicity` | `race_eth: "Martian"` is rejected with 422 |
| `test_predict_returns_503_without_model` | With no engine loaded, `POST /v1/predict` returns 503 |

### `tests/test_prediction_pipeline.py` (4 tests)

Run: `uv run pytest tests/test_prediction_pipeline.py`

| Test | Expected behavior |
|---|---|
| `test_predict_returns_labelled_quantiles_per_target` | Two records give two results; every target appears with its canonical unit and ordered p10 <= p50 <= p90 |
| `test_predict_quantiles_matches_batch_prediction` | The single-record `predict_quantiles` returns the same p50 as the batch `predict` path, keyed by the configured quantiles |
| `test_predict_applies_conformal_widening` | Setting `interval_widening["hdl"] = {"all": 5.0}` widens p10/p90 by exactly 5.0 and leaves p50 unchanged |
| `test_version_comes_from_bundle` | `predictor.version` equals the bundle's version |

### `tests/test_prevent.py` (8 tests)

Run: `uv run pytest tests/test_prevent.py`

The R call is mocked (`mock_prevent`).

| Test | Expected behavior |
|---|---|
| `test_prevent_risk_converts_percent_to_fraction` | The fake R call's percent output comes back as a fraction; all 6 (outcome, horizon) keys are present (3 outcomes x 10/30 years) |
| `test_prevent_risk_maps_sex_to_official_codes` | `SEX_MALE` is sent to R as 0 and `SEX_FEMALE` as 1 (official coding) |
| `test_prevent_risk_broadcasts_scalars_to_sample_length` | An SBP array of 3 values yields 3 risks, monotonically increasing with SBP |
| `test_prevent_risk_rejects_invalid_inputs[overrides0]` | Age 25 (below 30) raises `ValueError` |
| `test_prevent_risk_rejects_invalid_inputs[overrides1]` | Age 80 (above 79) raises `ValueError` |
| `test_prevent_risk_rejects_invalid_inputs[overrides2]` | `sex=3` raises `ValueError` |
| `test_clip_to_validated` | HDL values [10, 50, 150] clip to AHA's validated range [20, 100] |
| `test_thirty_year_risk_only_up_to_age_59` | Age 50 gets a 30-year risk; age 65 gets NaN for 30-year but still a 10-year risk |

### `tests/test_prevent_official.py` (3 tests)

Run: `uv run pytest tests/test_prevent_official.py`

These run against the **installed official AHAprevent R package** and **skip**
when R or the package is missing (the usual case on dev laptops). The second
test additionally needs the `PREVENT/` checkout with its `.dta` reference
tables (set `PREVENT_REPO_DIR` to override the path).

| Test | Expected behavior |
|---|---|
| `test_official_package_matches_published_reference[1]` (male) | 10-year risks for the published preventr reference case (age 50, TC 200, HDL 45, SBP 160 treated, diabetic, BMI 35): total CVD 0.163, ASCVD 0.102, heart failure 0.106 |
| `test_official_package_matches_published_reference[2]` (female) | Same case for a woman: total CVD 0.147, ASCVD 0.092, heart failure 0.081 |
| `test_official_package_matches_beta_table_on_its_test_data` | For every valid case in the official `prevent_test.dta`, our risk matches a term-by-term recomputation from `prevent_beta10_2024.dta` to 1e-6 |

### `tests/test_record_ingestion.py` (23 tests)

Run: `uv run pytest tests/test_record_ingestion.py`

| Test | Expected behavior |
|---|---|
| `test_aliases_map_to_canonical_biomarkers[ HDL-C -hdl]` | `" HDL-C "` maps to `hdl` |
| `test_aliases_map_to_canonical_biomarkers[TC-total_chol]` | `"TC"` maps to `total_chol` |
| `test_aliases_map_to_canonical_biomarkers[Hemoglobin A1c-hba1c]` | `"Hemoglobin A1c"` maps to `hba1c` |
| `test_aliases_map_to_canonical_biomarkers[CREAT-creatinine]` | `"CREAT"` maps to `creatinine` |
| `test_aliases_map_to_canonical_biomarkers[resting_heart_rate-resting_heart_rate]` | `"resting_heart_rate"` maps through unchanged |
| `test_is_plausible` | HDL 50 is plausible; HDL 900 is not |
| `test_convert_unit[hdl-1.3-mmol/L-50.27]` | HDL 1.3 mmol/L converts to ~50.27 mg/dL |
| `test_convert_unit[hba1c-42.0-mmol/mol-5.99]` | HbA1c 42 mmol/mol converts to ~5.99 % |
| `test_convert_unit[creatinine-88.42-µmol/L-1.0]` | Creatinine 88.42 µmol/L converts to ~1.0 mg/dL |
| `test_convert_unit[weight-200.0-lbs-90.72]` | Weight 200 lbs converts to ~90.72 kg |
| `test_convert_unit[egfr-80.0-mL/min/1.73m²-80.0]` | eGFR in `mL/min/1.73m²` passes through unchanged |
| `test_parse_timestamp_accepts_trailing_z` | `"2026-11-03T20:50:55.898Z"` parses to an aware UTC datetime |
| `test_bad_records_are_rejected_with_a_reason[change0-unknown biomarker_abbr]` | `XYZ` is rejected with "unknown biomarker_abbr" |
| `test_bad_records_are_rejected_with_a_reason[change1-not used by the engine]` | LDL is recognized but rejected ("not used by the engine") |
| `test_bad_records_are_rejected_with_a_reason[change2-is not supported]` | A `g/L` unit is rejected ("is not supported") |
| `test_bad_records_are_rejected_with_a_reason[change3-is outside]` | HDL 900 is rejected ("is outside" the plausible range) |
| `test_bad_records_are_rejected_with_a_reason[change4-is not a measured source]` | `self_reported` labs are rejected ("is not a measured source") |
| `test_bad_records_are_rejected_with_a_reason[change5-missing fields]` | A missing `measured_at` is rejected ("missing fields") |
| `test_bad_records_are_rejected_with_a_reason[change6-value is not a number]` | A string value is rejected ("value is not a number") |
| `test_wearable_needs_a_wearable_method` | A wearable biomarker with a lab method is rejected ("not a wearable source") |
| `test_complete_panel_derives_non_hdl_and_egfr` | A full panel derives non-HDL (230 - 38 = 192, with `derived_from` ids) and eGFR from creatinine; nothing is rejected |
| `test_direct_value_wins_over_derived_and_partial_panel_is_kept` | A directly reported non-HDL (185) wins over the derived one, and only that day's value is served |
| `test_bad_unit_record_is_rejected_and_the_rest_accepted` | One bad-unit record is rejected by id; the good HDL is still ingested |

### `tests/test_residual_model.py` (5 tests)

Run: `uv run pytest tests/test_residual_model.py`

| Test | Expected behavior |
|---|---|
| `test_planted_signal_passes_the_gate` | Synthetic pairs with a planted signal pass `gate_residual_model`: >= 10% improvement vs last lab and a positive bootstrap CI lower bound |
| `test_null_signal_fails_the_gate` | Signal-free pairs fail with a reason containing "better than last_lab" |
| `test_gate_refuses_too_few_users` | 20 users (below `GATE_MIN_USERS`) fail with a reason starting "the gate needs" |
| `test_mean_pinball_and_bootstrap` | `mean_pinball` matches the hand-computed average; a constant difference of 1 gives a bootstrap lower bound of 1.0 |
| `test_save_and_load` | A trained residual model saves and reloads keyed by `(biomarker, mode)`; `predict_band` returns an ordered (n, 3) band |

### `tests/test_risk.py` (8 tests)

Run: `uv run pytest tests/test_risk.py`

| Test | Expected behavior |
|---|---|
| `test_risk_category[4.9-low]` | A 4.9% risk is category `low` |
| `test_risk_category[5.0-borderline]` | 5.0% is `borderline` |
| `test_risk_category[10.0-intermediate]` | 10.0% is `intermediate` |
| `test_risk_category[20.0-high]` | 20.0% is `high` |
| `test_risk_basis` | All-measured inputs give `"measured"`, all-predicted `"estimated"`, a mix `"mixed"` |
| `test_measured_inputs_give_a_point_risk` | With all inputs measured, `risk_low == risk_pct == risk_high` (a point), 6 results (3 outcomes x 2 horizons), each with a category |
| `test_predicted_inputs_give_a_range_around_the_point` | With predicted inputs, `risk_low < risk_pct < risk_high` and the basis is `estimated` |
| `test_out_of_range_inputs_are_listed` | non-HDL 330 and BMI 45 are listed in `out_of_range` as `total_chol` and `bmi` |

### `tests/test_shadow_store.py` (3 tests)

Run: `uv run pytest tests/test_shadow_store.py`

Uses a fake SQLAlchemy engine that records executed statements.

| Test | Expected behavior |
|---|---|
| `test_write_sends_one_row_per_shadow_prediction` | One batch with one prediction executes one INSERT into `ml.shadow_predictions` with `ON CONFLICT` upsert, writing `served_band` and `mode` per row; returns 1 |
| `test_empty_batch_does_not_touch_the_database` | An empty batch returns 0 and executes nothing |
| `test_no_store_without_database_url` | `ShadowStore.from_settings` returns `None` when no database URL is configured |

### `tests/test_simulation.py` (1 test)

Run: `uv run pytest tests/test_simulation.py`

| Test | Expected behavior |
|---|---|
| `test_lab_stage_simulation_on_a_wide_population` | On 4000 simulated people: error reduction > 0.4, 80% band coverage between 0.75 and 0.85, false alert rate ~5%, the lab stage beats the population prior, and the width ratio is near the minimum possible |

### `tests/test_training_pipeline.py` (4 tests)

Run: `uv run pytest tests/test_training_pipeline.py`

| Test | Expected behavior |
|---|---|
| `test_load_training_frame_requires_database_url` | Loading training data without a `database_url` raises `TrainingError` |
| `test_train_target_rejects_too_few_labeled_rows` | A target with only 5 labeled rows (of 145) raises `TrainingError` |
| `test_train_quantile_models_saves_a_loadable_bundle` | With synthetic data (DB call mocked, 1-config 2-fold CV), training saves a bundle that `load_latest` returns: same version, all 5 targets, 160 training rows each, per-target widening with an `"all"` entry, subgroup metrics for `cross_conformal` and `holdout` by `sex`/`age_band`, per-target exclusions, and an intervals row per target |
| `test_plausible_values_drops_out_of_range` | HDL values [45, 2, NaN, 500] keep 45 and turn the rest into NaN |

### `tests/test_twin_api.py` (4 tests)

Run: `uv run pytest tests/test_twin_api.py`

Hits `POST /v1/twin/state` through `TestClient` with the stub prior, mocked
PREVENT, and a `RecordingStore` capturing shadow writes.

| Test | Expected behavior |
|---|---|
| `test_state_response_has_every_required_field` | With one HDL lab: every prediction carries the required fields; hdl has `basis: "lab"`, `source_lab_id: "HDL-2026-01-01"`, `p50: 52.0`; non_hdl is `population`; risk is generated with `risk_basis: "mixed"` and `inputs_used` showing hdl measured and non_hdl predicted; `model_versions` includes prior/prevent/activation; `input_hash` starts with `sha256:` |
| `test_state_reports_rejected_records` | A bad-unit HDL and a nameless record are both listed in `rejected_records` with reasons ("unit" for the bad unit) |
| `test_shadow_predictions_are_stored_not_returned` | With `user_id` and wearable data (residual model inactive), one shadow batch for hba1c is written to the store, the served hba1c band stays `lab`, and no `shadow` key appears in the response |
| `test_state_returns_503_without_model` | With no engine loaded, `POST /v1/twin/state` returns 503 |

### `tests/test_twin_pipeline.py` (14 tests)

Run: `uv run pytest tests/test_twin_pipeline.py`

All use the `engine` fixture (stub prior + lab stage active) and mocked
PREVENT.

| Test | Expected behavior |
|---|---|
| `test_stage0_population_for_every_biomarker` | Profile only: every biomarker is `population` with the stub median, basis label "Typical for your profile", risk is `estimated`, and `lab_prompt.due` is True |
| `test_stage1_lab_band_is_centred_on_the_lab` | With a full panel: hdl is `lab` with p50 = the lab value (38.0) and its `source_lab_id`; non_hdl = 192 (derived); risk is `measured`; the next lab is due in 90 days |
| `test_lab_band_is_narrower_than_population` | The lab band's width is less than half the population band's width |
| `test_stage2_change_flag_from_repeat_labs` | A second HDL lab (40 -> 55 after 120 days) becomes the new p50, and `change` is flagged significant with the previous lab id |
| `test_statin_start_resets_lipids_to_population` | After a statin start, lipids fall back to `population` while hba1c stays `lab` |
| `test_pregnancy_returns_population_and_no_risk` | Pregnancy resets every biomarker to `population` and risk is `not_generated` with "pregnancy" in the reason |
| `test_inactive_lab_stage_serves_population_but_risk_uses_the_lab` | With the lab stage off in the registry, the served band is `population` but the risk inputs still use the measured lab value |
| `test_missing_height_lists_missing_inputs` | Without `height_cm`: risk `not_generated` with `missing_inputs: ["height_cm"]`; all 5 predictions still returned |
| `test_rejected_records_are_reported` | A bad-unit record appears in `state.rejected` by id |
| `test_wearable_adjustment_stays_in_shadow_until_activated` | With wearables inactive, the residual adjustment is only in `shadow` (p50 x 1.1) with the model version recorded; when activated, hba1c is served as `lab_wearable` with "wearable" in its label |
| `test_change_mode_needs_60_days_after_the_lab` | Only 30 days of wearable data after the lab produces no shadow prediction |
| `test_same_inputs_give_identical_output_and_hash` | Identical and reordered record lists give identical states and the same `input_hash`; a different `as_of` changes the hash |
| `test_bands_do_not_jump_without_new_data` | One day apart with the same lab: p50 is identical and p90 moves by less than 0.05 |
| `test_profile_age_outside_prevent_range` | Age 25 gives `risk.status: "not_generated"` with "30-79" in the reason |

### `tests/test_wearable_windows.py` (3 tests)

Run: `uv run pytest tests/test_wearable_windows.py`

| Test | Expected behavior |
|---|---|
| `test_window_statistics_and_theil_sen_slope` | 30 days rising 0.1/day with one outlier: the window is sufficient, coverage 1.0, and the Theil-Sen slope recovers 0.1 despite the outlier |
| `test_window_below_coverage_is_insufficient` | With half the days missing: coverage 0.5, the window is insufficient, and `mean` is None |
| `test_feature_vector_has_every_feature_with_nan_for_insufficient` | The feature vector has exactly `FEATURE_NAMES`; a 30-day mean is computed while the 90-day mean and HRV features are NaN |

## Troubleshooting

- **`OSError: ... lib_lightgbm.dylib ... Library not loaded: @rpath/libomp.dylib`**
  (macOS) — LightGBM's native library needs OpenMP. Fix: `brew install libomp`,
  then re-run pytest.
- **3 skipped tests** — those are the `test_prevent_official.py` integration
  tests; they need R with the AHAprevent package
  (`R CMD INSTALL PREVENT/AHAprevent_1.1.0.tar.gz`). Skipping them is expected
  on machines without R.
- **`test_official_package_matches_beta_table_on_its_test_data` skipped while
  the other two run** — the PREVENT checkout with its `.dta` reference tables
  was not found; set `PREVENT_REPO_DIR` or keep a `PREVENT/` folder in the
  repo root.
- **`ModuleNotFoundError: No module named 'src'`** — run pytest from the
  project root (`pythonpath = ["."]` is configured in `pyproject.toml`), or
  use `.venv/bin/python -m pytest`.
- **Wrong interpreter / import errors under `uv run`** — another virtualenv
  may be active in your shell. Use `.venv/bin/python -m pytest` from the
  project root.

## Writing new tests

1. **Reuse `conftest.py`.** For anything needing a model, use `tiny_bundle` /
   `predictor`; for twin logic, use `engine`, `stub_prior`, `mock_prevent` and
   the record builders (`lab_record`, `full_panel`, `wearable_records`) so
   assertions run against known numbers.
2. **Keep tests Arrange / Act / Assert** with a comment per section, matching
   the existing style.
3. **Mock at the boundary**: monkeypatch `_call_prevent_base` (R),
   `load_training_frame` (database), or `app._load_engine` (API) — never the
   code under test itself.
4. **Real-dependency tests must skip gracefully**, like
   `test_prevent_official.py` does with `prevent_available()`.
5. **No network, no database, no `artifacts/` reads.** Everything a test needs
   is synthesized or written to `tmp_path`.
