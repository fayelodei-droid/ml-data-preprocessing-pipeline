# ML Data Preprocessing Pipeline

A learning project combining Python record validation and NumPy preprocessing for a synthetic real-estate dataset. Built to practice data quality, exception handling, vectorization, and reproducible ML workflows.

## Pipeline

Raw JSON → Python validators → numeric matrix → NumPy validity masks → feature/target extraction → reproducible train/test split → quality report.

## Setup (macOS / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
python -m unittest discover -v
```

The dependency pin reflects the author's recorded local environment (Python 3.14, NumPy 2.5.5). The packaging checks were run with NumPy 2.3.5; the pinned version was not independently tested here.

## Dataset and outputs

The synthetic input has 14 records: 6 valid and 8 invalid. Columns: `area`, `rooms`, `floor`, `age`, `price`. The selected features are area, rooms and age; price is the target. Floor is validated but intentionally excluded from the feature matrix. The floor and age limits are illustrative project rules, not market standards.

Default split: 4 training rows and 2 test rows, with seed 42. Requested test fraction is 0.25; the actual fraction is 2/6 because of integer rounding. Overall validation rate is 42.86%. The Python stage rejects all eight malformed records in this sample; the NumPy stage independently checks the numeric matrix and rejects zero additional rows. Its rejection behavior is tested with separate invalid numeric inputs.

`reports/quality_report.json` records stage-level counts. Running the script also writes rejected records and four `.npy` arrays. Load arrays with `np.load()`.

```bash
python main.py --input data/raw_dataset.json --output reports --test-size 0.25 --seed 42
```

## Scope and limitations

This is an educational preprocessing pipeline, not a trained model or a production ETL service. No imputation, deduplication, scaling, or leakage-aware time/group splitting is implemented. Input is expected to be a JSON list; at least two valid records and a nonempty train/test split are required. The example is too small for meaningful model evaluation.

The original validation and NumPy preprocessing functions were developed during coursework. Integration, schema alignment, additional checks, CLI, documentation and tests were prepared with AI assistance and should be reviewed by the author before publication.
