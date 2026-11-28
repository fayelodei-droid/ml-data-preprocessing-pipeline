import argparse
import json
from pathlib import Path
import numpy as np
from src.pipeline import run_pipeline

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description='Prepare property data for ML')
    parser.add_argument('--input', type=Path, default=ROOT / 'data/raw_dataset.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'reports')
    parser.add_argument('--test-size', type=float, default=0.25)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    with args.input.open(encoding='utf-8') as f:
        raw = json.load(f)
    if not isinstance(raw, list):
        raise ValueError('Input must be a JSON list')
    result = run_pipeline(raw, args.test_size, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    for key in ('X_train', 'X_test', 'y_train', 'y_test'):
        np.save(args.output / f'{key}.npy', result[key])
    for filename, payload in [('quality_report.json', result['report']),
                              ('rejected_records.json', {'raw': result['raw_rejected'],
                               'numeric': result['rejected'].tolist()})]:
        (args.output / filename).write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(json.dumps(result['report'], indent=2))


if __name__ == '__main__':
    main()
