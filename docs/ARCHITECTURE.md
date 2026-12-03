# SILIT — Architecture

SILIT has two runtimes that share one model: a Python desktop app driven by
OpenCV, and a static web build driven by TensorFlow.js. Both consume the same
neural network and, critically, the same landmark normalisation — the scaler is
the contract between them.

```mermaid
flowchart TD
    subgraph Data["Training data"]
        A[Landmark CSVs] --> B[dataset_loader.py]
        B --> C[StandardScaler fit on train split]
        C --> D[(processed_data/scaler.pkl)]
        B --> E[X_train / y_train / X_test / y_test]
    end

    subgraph Train["Model"]
        E --> F[train.py]
        F --> G[(model_output/best_model.h5)]
        G --> H[evaluate.py]
        H --> I[Per-class precision / recall / F1<br/>+ top-10 confusions]
    end

    subgraph Export["TF.js export"]
        G --> J[convert_to_tfjs.py]
        D --> J
        J --> K[web/model/model.json + weights]
        J --> L[web/model/labels.json]
        J --> M[web/model/scaler.json]
    end

    subgraph Browser["Browser (web/)"]
        N[getUserMedia 1280x720] --> O[HandLandmarker<br/>21 landmarks, 1 hand]
        O --> P[Normalise via scaler.json<br/>63 features]
        P --> Q[TF.js model<br/>29-class softmax]
        Q --> R[Rolling buffer + stability check]
        R --> S[Letter / word readout]
        K --> Q
        L --> S
    end
```

## The shared contract: the scaler

`dataset_loader.py` fits a `StandardScaler` on the **train split only** and
writes it to `processed_data/scaler.pkl`. Every downstream consumer must apply
the exact same means and scales:

- the Python app loads the pickle directly;
- `convert_to_tfjs.py` exports it as `web/model/scaler.json` (63 means + 63
  scales = 21 landmarks × 3 coordinates);
- the browser applies it before inference.

If the browser normalises with anything other than the exported scaler, the
model still runs and still returns confident-looking predictions — they are
just wrong. That silent-failure mode is why `verify_scaler_parity.py` exists
and why CI runs it against the freshly exported `scaler.json` on every push.

## Invariants that keep predictions correct

1. **One hand only.** The Python pipeline extracts a single hand per frame, so
the model only ever saw 63-feature vectors. The browser tracker runs with
`numHands: 1` for the same reason — two hands would produce 126 features the
network has never seen.
2. **Normalise before classify.** Landmarks go through the scaler, never raw.
3. **Parity is checked in CI, not assumed.** The export and the parity check
   run in the same job, so a mismatch fails the build instead of shipping.

## Generated artifacts are not committed

`model_output/` and `web/model/` are build output. `web/model/` is gitignored
and produced by `.github/workflows/deploy.yml`, which runs the unit tests, then
the TF.js conversion, then the parity check, then asserts all three web assets
(model, weights, scaler) exist and are non-empty, and only then publishes
`web/` to GitHub Pages. A model that was never verified is worse than no model,
because the page would still load and appear to work.

## Layout

| Path | Role |
| --- | --- |
| `model/` | Dataset loading, landmark extraction, architecture, train, evaluate, TF.js export |
| `app/` | Python desktop runtime: config, MediaPipe wrapper, predictor, real-time loop |
| `web/` | Static browser build: page shell, camera bootstrap, hand tracking, inference |
| `.github/workflows/deploy.yml` | Test → convert → verify → publish |
| `docs/` | This document and generated evaluation figures |
