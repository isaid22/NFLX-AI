# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A daily cash-flow forecasting project for a bank's cash-handling fleet (ATMs, teller
cash recyclers/dispensers, manual drawers). The main model is a **Temporal Fusion
Transformer (TFT)** trained on fully synthetic data to predict `bill_count` per
`(device, denomination, direction)` series over a 35-day horizon. A separate HMM
approach lives under `github/TFT2/HMM/` as a comparison study.

All data is synthetic and generated locally — there is no real data source and no
network dependency for training.

## Folder & file structure

Repo root is the **working copy** for TFT development; `github/TFT2/` is a git-tracked
snapshot that also holds the HMM study.

```
TFT2/
├── config.py                        # TrainingConfig: all paths + hyperparameters (single source of truth)
├── dataset.py                       # prepare_data_loaders(): joins data, builds TimeSeriesDataSet + dataloaders
├── train.py                         # Lightning training entrypoint (TFT + QuantileLoss, GPU/bf16)
├── generate_asset_registry.py       # step 1 — synthetic device fleet  -> asset_registry.csv
├── generate_operational_calendar.py # step 2 — calendar/holiday drivers -> operational_calendar.csv
├── generate_transaction_history.py  # step 3 — synthetic targets        -> transaction_history.parquet
├── asset_registry.csv               # generated: ~22k devices across 500 branches
├── operational_calendar.csv         # generated: daily calendar 2023–2030
├── transaction_history.parquet      # generated: ~240MB, per-(device,denom,direction) daily bill_count
├── tb_logs/                         # TensorBoard logs (ATM_TFT_Forecaster/version_*)
├── checkpoints/                     # model checkpoints (created on first train run)
├── .venv/                           # Python 3.12 virtualenv
└── github/TFT2/                     # git-tracked snapshot
    ├── README.md                    # (minimal) top-level readme
    ├── *.py                         # copies of the root scripts
    ├── data_assets/                 # the data files the HMM study reads from
    └── HMM/                         # standalone HMM comparison study
        ├── hmm_bill_forecast.py     # hybrid calendar-baseline + GaussianHMM forecaster
        ├── README.md                # detailed writeup — read before editing HMM code
        └── outputs/                 # triage_report / backtest_metrics / forecast_horizon CSVs
```

## Environment & commands

Use the in-repo virtualenv (Python 3.12): `source .venv/bin/activate`.

There is **no test suite, linter, or build step** — this is a set of runnable scripts.

Data must be generated **in this exact order** before training (each step reads the
previous step's CSV/parquet output, written to the repo root):

```bash
python generate_asset_registry.py        # -> asset_registry.csv  (~22k devices)
python generate_operational_calendar.py  # -> operational_calendar.csv (2023–2030)
python generate_transaction_history.py   # -> transaction_history.parquet (~240MB, streamed)
python train.py                          # trains the TFT, checkpoints + TB logs
```

Note: `generate_operational_calendar.py`'s `__main__` writes a calendar with only 3
mock branches. The transaction generator expects a calendar covering **every**
`branch_id` in the asset registry — regenerate the calendar with the real branch list
(pass `branch_list=assets['branch_id'].unique()`) if you rebuild the data from scratch.

Monitor training: `tensorboard --logdir tb_logs` (logs under
`tb_logs/ATM_TFT_Forecaster/`). Checkpoints go to `checkpoints/` (top-2 by `val_loss`).

## Architecture

The TFT pipeline is three files, all driven by one config object:

- **`config.py`** — `TrainingConfig` is the single source of truth for paths,
  hyperparameters, and hardware knobs. Everything else imports from it. Key levers:
  - `SUBSET_BRANCH_COUNT` (default `2`) — trains on only the first N branches to avoid
    local OOM. Set to `None` for the full ~132k-series dataset. **This is the main
    switch between a laptop smoke-test and a full run.**
  - `MAX_ENCODER_LENGTH` (90-day lookback) / `MAX_PREDICTION_LENGTH` (35-day horizon).
  - `VALIDATION_CUTOFF` — date-based train/val split (data ends 2026-05-25).

- **`dataset.py`** (`prepare_data_loaders`) — the data-shaping core. It:
  1. joins `transaction_history` ← `asset_registry` (on `device_id`) ← `operational_calendar` (on `date`), using **parquet predicate pushdown** on `device_id` to honor `SUBSET_BRANCH_COUNT` without loading the full file;
  2. builds `series_id = device_id + "_" + denomination + "_" + direction` as the group key;
  3. constructs a `pytorch_forecasting.TimeSeriesDataSet` with the feature roles below;
  4. splits by date (the val set starts `MAX_ENCODER_LENGTH` days *before* the cutoff so it has encoder history) and returns train/val dataloaders + the training dataset.

  Feature roles in the `TimeSeriesDataSet` (change these here, not in `train.py`):
  - static categoricals: device/branch identity, type, recycling flag, location, denomination, direction; static real: `max_capacity_notes`
  - time-varying **known** (future is deterministic): calendar flags (`day_of_week`, `is_branch_open`, holiday/payday) + `day_of_month`, `days_until_holiday`
  - time-varying **unknown** (the target): `bill_count`
  - `GroupNormalizer(groups=["series_id"], transformation="softplus")` — per-series scaling for count data.

  Type discipline matters here: booleans and denominations are cast to **strings** so
  TFT treats them as categorical embeddings, and `bill_count` is forced to `float32`
  to avoid a pytorch-forecasting normalizer finfo error. Preserve these casts.

- **`train.py`** — Lightning wiring only: `TemporalFusionTransformer.from_dataset(...)`
  with `QuantileLoss` (0.1/0.5/0.9 bands), GPU + `bf16-mixed` precision, early stopping
  on `val_loss` (patience 2), and TensorBoard logging. Hyperparameters come from
  `TrainingConfig`, not hardcoded here.

### Synthetic data model (what the numbers mean)

`generate_transaction_history.py` encodes the ground-truth generating process:
`bill_count ~ Poisson(λ)` where λ is a base rate scaled **multiplicatively** by device
type, denomination mix, direction, weekend, payday (×1.8), holiday (×0.1),
holiday run-up, branch-open status, plus an i.i.d. ~1% daily downtime mask. Non-ATM
devices go to zero when the branch is closed; ATMs keep running. Understanding this
is the key to interpreting model behavior — the signal is almost entirely the
**known** calendar features, which is a deliberate design point (see the HMM README).

## The HMM comparison study (`github/TFT2/HMM/`)

A self-contained alternative: a hybrid **calendar-baseline + GaussianHMM-on-residuals**
forecaster, with per-series triage deciding whether the HMM beats a plain calendar
baseline. Its detailed README (`github/TFT2/HMM/README.md`) is thorough — read it
before touching that code. Its worked conclusion on the shipped data: because the
synthetic process has **no persistent latent regime** (residual lag-1 autocorrelation
≈ 0 after the calendar baseline), the HMM adds nothing over the calendar baseline.
Depends on `hmmlearn` (CPU-only); degrades to baseline-only if it's missing.

Important path difference: the HMM script reads inputs from a `data_assets/` directory
(a sibling of `HMM/`), **not** the repo root where the TFT scripts read/write. The
`github/TFT2/` tree is a git-tracked snapshot (README + `data_assets/` + HMM); the
repo root is the working copy for TFT development.
