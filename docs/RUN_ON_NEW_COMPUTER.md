# ECG final-report package

This folder is a portable copy of the ECG project and its raw WFDB data. It
contains the Part 1 and Part 2 report notebook at
`notebooks/final_report_parts1_2.ipynb`.

## Contents

- Project code: segmentation, subject-level splitting, model, training, and
  downstream-probe scripts.
- Raw Autonomic Aging waveform files in `data/raw/`.
- The current processing manifest and fixed split specification in
  `data/processed/`.
- The report notebook with Parts 1 and 2 written, and Sections 4 and 5
  reserved for final results.

The original raw data are included, so this package can regenerate the
processed `.npz` files on another computer. Large processed subject files and
trained checkpoints were not present in the source project and are therefore
not claimed to be included.

## First-time setup

Use Python 3.10 or later. From the repository root (`ecg/`):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r docs/requirements-portable.txt
```

## Open the report

```bash
jupyter lab notebooks/final_report_parts1_2.ipynb
```

Parts 1--3 of the notebook run from the included manifest and split files.
The notebook states explicitly when an artifact needed for later analyses is
not yet available.

## Regenerate processed waveform data

Run this once before model training or Sections 4--5 of the report:

```bash
python data/run_full_segmentation.py
python data/make_splits.py
```

This creates subject-level processed `.npz` files and regenerates the fixed
subject split. The raw recordings are large, so this step may take substantial
time and disk space.

## Train and evaluate

After processing completes:

```bash
python training/grid_search.py --encode-only
python training/grid_search.py --probe-only
```

Use validation results to select the final model before examining the test-set
results. Add the resulting reconstruction, probe, baseline, and limitation
figures to report Sections 4 and 5.

## Important interpretation note

The current `lambda_bp = 0` configuration removes BP reconstruction loss but
does not remove BP from the encoder input. Label it as a **no-BP-
reconstruction-loss ablation**, not as a strict ECG-only model.
