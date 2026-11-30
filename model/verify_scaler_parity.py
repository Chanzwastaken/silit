#!/usr/bin/env python3
"""
SILIT - scaler parity check.

The browser normalises landmarks in web/js/classifier.js with

    normalised[i] = (feature[i] - mean[i]) / scale[i]

which has to reproduce sklearn's StandardScaler.transform exactly. If it does
not, the model sees numbers it was never trained on and every prediction is
wrong without any error being raised.

This script proves two things:

  1. web/model/scaler.json carries the same mean/scale as the fitted
     model/processed_data/scaler.pkl, i.e. the export lost no precision.
  2. the hand-written formula reproduces scaler.transform() on random input,
     to within floating point noise.

It needs numpy and scikit-learn only - no TensorFlow, no trained model.

Usage:
    python model/verify_scaler_parity.py
    python model/verify_scaler_parity.py --json web/model/scaler.json
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FEATURES = 63          # 21 hand landmarks x (x, y, z)
TOLERANCE = 1e-6       # float32 vs float64 noise on normalised values
SAMPLE_ROWS = 1000


def load_scaler(path):
    with open(path, 'rb') as fh:
        return pickle.load(fh)


def js_normalise(features, mean, scale):
    """Exactly the loop web/js/classifier.js runs, vectorised."""
    return (features - mean) / scale


def check_payload(payload):
    if not isinstance(payload, dict):
        raise SystemExit('scaler.json is not a JSON object')
    for key in ('mean', 'scale'):
        if key not in payload:
            raise SystemExit(f'scaler.json has no "{key}" vector')
        if len(payload[key]) != FEATURES:
            raise SystemExit(
                f'scaler.json "{key}" has {len(payload[key])} features, expected {FEATURES}'
            )


def main():
    parser = argparse.ArgumentParser(
        description='Verify the exported scaler matches the fitted sklearn scaler'
    )
    parser.add_argument(
        '--scaler',
        default=str(ROOT / 'model' / 'processed_data' / 'scaler.pkl'),
        help='fitted scaler (default: model/processed_data/scaler.pkl)',
    )
    parser.add_argument(
        '--json',
        default=str(ROOT / 'web' / 'model' / 'scaler.json'),
        help='exported scaler (default: web/model/scaler.json)',
    )
    args = parser.parse_args()

    scaler_path = Path(args.scaler)
    json_path = Path(args.json)

    if not scaler_path.exists():
        raise SystemExit(f'Missing {scaler_path} - run the preprocessing step first')
    if not json_path.exists():
        raise SystemExit(f'Missing {json_path} - run "python model/convert_to_tfjs.py" first')

    scaler = load_scaler(scaler_path)
    payload = json.loads(json_path.read_text(encoding='utf-8'))
    check_payload(payload)

    mean = np.asarray(payload['mean'], dtype=np.float64)
    scale = np.asarray(payload['scale'], dtype=np.float64)

    failures = []

    # 1. the export kept the fitted parameters
    mean_drift = float(np.max(np.abs(mean - np.asarray(scaler.mean_, dtype=np.float64))))
    scale_drift = float(np.max(np.abs(scale - np.asarray(scaler.scale_, dtype=np.float64))))
    if mean_drift > 0.0:
        failures.append(f'mean drifted by {mean_drift:.3e} during export')
    if scale_drift > 0.0:
        failures.append(f'scale drifted by {scale_drift:.3e} during export')

    # 2. the JS formula reproduces sklearn
    rng = np.random.default_rng(0)
    samples = rng.normal(size=(SAMPLE_ROWS, FEATURES)).astype(np.float64)
    expected = scaler.transform(samples)
    actual = js_normalise(samples, mean, scale)
    formula_drift = float(np.max(np.abs(expected - actual)))
    if formula_drift > TOLERANCE:
        failures.append(f'JS normalisation differs from sklearn by {formula_drift:.3e}')

    print('=' * 60)
    print('SILIT - scaler parity check')
    print('=' * 60)
    print(f'  features:       {FEATURES}')
    print(f'  mean drift:     {mean_drift:.3e}')
    print(f'  scale drift:    {scale_drift:.3e}')
    print(f'  formula drift:  {formula_drift:.3e} (tolerance {TOLERANCE:.0e})')

    if failures:
        print('\nFAIL')
        for failure in failures:
            print(f'  - {failure}')
        return 1

    print('\nPASS - the browser normalisation matches the Python pipeline')
    return 0


if __name__ == '__main__':
    sys.exit(main())
