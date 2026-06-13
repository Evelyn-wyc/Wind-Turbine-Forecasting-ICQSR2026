# ICQSR 2026 Wind Power Forecasting

This repository contains the source code for our solution to the ICQSR 2026 Data Challenge on wind turbine power forecasting.

The task is to predict turbine-level active power for two wind farms over a 288-step forecasting horizon. Our method trains one model per wind farm and uses a teacher-guided status-gated temporal convolutional network. The teacher model uses all training-available SCADA features, while the deployed student model only uses features available at test time.

## Method Overview

The forecasting pipeline contains the following components:

- farm-level data alignment and 288-step window generation;
- test-visible student feature construction;
- teacher-student distillation from full training features to test-visible features;
- temporal convolutional sequence modeling;
- cross-turbine attention within each wind farm;
- turbine-specific embeddings and wind-bin calibration;
- status-aware inference with a hard rule for non-operating turbine states.

At test time, only the student model is used. The original test templates are preserved, and predictions are written only into the final `Active Power (kW)` column.

## File Structure

```text
.
├── config.py          # Shared constants, farm configuration, and default settings
├── features.py        # Column definitions, CSV loading helpers, and feature utilities
├── data.py            # Feature engineering, farm alignment, window generation, and scaling
├── model.py           # PyTorch model, datasets, training loops, and prediction utilities
├── validation.py      # Validation-window selection and diagnostic metrics
├── train.py           # Main entry point for training, validation, and test prediction
└── README.md
```

## How to Run

Run commands from this repository directory. The default command expects the four challenge CSV files to be in the same directory as `train.py`:

```text
WF1_train.csv
WF1_test.csv
WF2_train.csv
WF2_test.csv
```

Train both wind farms and generate prediction files:

```bash
python train.py --data-dir . --output-dir outputs --team-name WT_Challenge
```

Train only one wind farm:

```bash
python train.py --farm WF1 --data-dir . --output-dir outputs_wf1
```

Skip internal validation and train final submission models only:

```bash
python train.py --skip-validation --data-dir . --output-dir outputs_final
```

Run a small CPU smoke test:

```bash
python train.py \
  --farm WF1 \
  --quick \
  --device cpu \
  --max-windows 2 \
  --teacher-epochs 1 \
  --student-epochs 1 \
  --batch-size 1 \
  --validation-match-stride 288 \
  --output-dir outputs_smoke \
  --no-progress
```

If the CSV files are stored in a subdirectory, pass that relative path:

```bash
python train.py --data-dir ./data --output-dir outputs
```

The default output files are:

```text
outputs/ICQSR2026_WT_Challenge_WF1_test.csv
outputs/ICQSR2026_WT_Challenge_WF2_test.csv
```
