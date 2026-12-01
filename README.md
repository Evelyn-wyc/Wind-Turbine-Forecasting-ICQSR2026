# Distilling Internal Operating Information for Wind Power Forecasting

Reference implementation for **"Distilling Internal Operating Information for Wind Power Forecasting"** (ICQSR 2026 Wind Turbine Forecasting Challenge).

## Repository Structure

```text
.
├── configs/                  # Experiment and model configuration JSON files
├── data/
│   └── manifest.json         # File list, byte sizes, and SHA-256 checksums (data not included)
├── paper/tools/              # Figure plotting and table formatting utilities
├── scripts/                  # Training, evaluation, and benchmark entry scripts
├── src/                      # Core TCN, distillation, feature engineering, and baseline modules
├── requirements.txt
└── README.md
```

### Main Entry Scripts

- `scripts/run_transfer_mechanisms.py`: Trains and scores the Direct baseline and Distill models with shared, three-variable (`core3`), and all-variable teachers (Table 2).
- `scripts/run_paper_controls.py`: Runs the `Direct+range` auxiliary-supervision control experiments (Table 2).
- `scripts/run_soft_components.py`: Runs the `Distill: power only` and `Distill: range only` loss-ablation experiments reusing fitted `core3` teachers (Table 2).
- `scripts/run_external_trees.py`: Trains and evaluates the four tree-based benchmarks (`Random Forest`, `Extra Trees`, `HGB`, and `LightGBM`, Table 3).
- `scripts/run_external_neural.py`: Trains and evaluates the external neural benchmarks (`MLP` and `GRU`, Table 3).
- `scripts/import_external_benchmarks.py`: Aggregates and verifies metrics across all external benchmarks.
- `paper/tools/problem_setting.py` & `paper/tools/forecast_examples.py`: Generates the wind–power density plot (Figure 1) and turbine-level forecast comparisons (Figure 3).

## Data Availability & Setup

The SCADA datasets (`WF1_train.csv`, `WF1_test.csv`, `WF2_train.csv`, `WF2_test.csv`) and test-period power labels (`ICQSR2026_WF1_test.xlsx`, `ICQSR2026_WF2_test.xlsx`) originate from the [2026 INFORMS ICQSR Data Challenge](https://www.ds.cityu.edu.hk/icqsr2026/data-challenge.html). External redistribution is prohibited by the data providers, so raw data files are excluded from this repository.

If you have authorized access to the competition files, place them in `data/raw/competition/`:

```text
data/raw/competition/
├── WF1_train.csv
├── WF1_test.csv
├── WF2_train.csv
├── WF2_test.csv
├── ICQSR2026_WF1_test.xlsx
└── ICQSR2026_WF2_test.xlsx
```

Expected file sizes and SHA-256 digests are recorded in `data/manifest.json`.

## Environment Installation

Tested with Python 3.12, PyTorch 2.6 (CUDA 12.4 for GPU runs; CPU also supported), NumPy 2.4, pandas 3.0, scikit-learn 1.8, LightGBM 4.6, and Matplotlib 3.10.

```bash
pip install -r requirements.txt
```

## Reproducing Experiments

Run commands from the repository root.

### 1. Within-Framework Distillation and Controls (Table 2)

```bash
# Main teacher-source comparison (Direct, shared, three-variable, all-variable teachers)
python scripts/run_transfer_mechanisms.py --stage check
python scripts/run_transfer_mechanisms.py --stage train --suite all --device cuda --output-dir outputs/transfer_mechanisms_gpu
python scripts/run_transfer_mechanisms.py --stage score --suite all --output-dir outputs/transfer_mechanisms_gpu

# Loss-component ablations (power-only and range-only distillation)
python scripts/run_soft_components.py --stage check --reference-run outputs/transfer_mechanisms_gpu
python scripts/run_soft_components.py --stage train --reference-run outputs/transfer_mechanisms_gpu --device cuda --output-dir outputs/soft_components_gpu
python scripts/run_soft_components.py --stage score --reference-run outputs/transfer_mechanisms_gpu --output-dir outputs/soft_components_gpu

# Direct+range control
python scripts/run_paper_controls.py --stage interval --output-dir outputs/paper_controls_gpu
```

### 2. Independent Tree-Based and Neural Benchmarks (Table 3)

```bash
python scripts/run_external_trees.py --out outputs/external_benchmarks/trees
python scripts/run_external_neural.py --out outputs/external_benchmarks/neural
python scripts/import_external_benchmarks.py --run-dir outputs/external_benchmarks --output-dir evidence/external_benchmarks
```
