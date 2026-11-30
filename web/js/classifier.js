/**
 * SILIT - browser classifier.
 *
 * Loads the TensorFlow.js model that model/convert_to_tfjs.py writes into
 * web/model/, normalises a frame of hand landmarks the same way the Python
 * pipeline did, and turns the output into a letter prediction.
 *
 * The normalisation must mirror sklearn's StandardScaler exactly:
 *     normalised[i] = (feature[i] - mean[i]) / scale[i]
 * using the mean/scale vectors the converter exported to scaler.json.
 */

import * as tf from 'https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@4.22.0/dist/tf.fesm.min.js';

const MODEL_URL = new URL('../model/model.json', import.meta.url).href;
const SCALER_URL = new URL('../model/scaler.json', import.meta.url).href;
const LABELS_URL = new URL('../model/labels.json', import.meta.url).href;

const LANDMARKS_PER_HAND = 21;
const FEATURES = LANDMARKS_PER_HAND * 3;

async function fetchJson(url) {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`${url} returned ${response.status}`);
  }
  return response.json();
}

export class Classifier {
  constructor({ onStatus } = {}) {
    this.onStatus = onStatus || (() => {});
    this.model = null;
    this.mean = null;
    this.scale = null;
    this.labels = null;
  }

  async init() {
    this.onStatus('Loading classifier...');

    let model;
    let scaler;
    let labels;
    try {
      [model, scaler, labels] = await Promise.all([
        tf.loadLayersModel(MODEL_URL),
        fetchJson(SCALER_URL),
        fetchJson(LABELS_URL),
      ]);
    } catch (error) {
      // web/model is produced by the build step, so it may legitimately be absent.
      throw new Error(
        `classifier assets are not built yet (${error && error.message ? error.message : 'unknown error'})`
      );
    }

    Classifier.assertAssets(scaler, labels);

    this.model = model;
    this.mean = Float32Array.from(scaler.mean);
    this.scale = Float32Array.from(scaler.scale);
    this.labels = labels.labels;

    this.onStatus('Classifier ready');
  }

  static assertAssets(scaler, labels) {
    if (!scaler || !Array.isArray(scaler.mean) || !Array.isArray(scaler.scale)) {
      throw new Error('scaler.json is missing its mean/scale vectors');
    }
    if (scaler.mean.length !== FEATURES || scaler.scale.length !== FEATURES) {
      throw new Error(
        `scaler.json has ${scaler.mean.length} features, expected ${FEATURES}`
      );
    }
    if (!labels || !Array.isArray(labels.labels) || labels.labels.length === 0) {
      throw new Error('labels.json has no class names');
    }
  }

  /**
   * Flatten 21 landmarks into the 63-float vector the model was trained on.
   * Order is landmark-major, [L0.x, L0.y, L0.z, L1.x, ...], matching
   * model/extract_landmarks.py which does landmarks.extend([x, y, z]).
   */
  static flatten(landmarks) {
    const features = new Float32Array(landmarks.length * 3);
    for (let i = 0; i < landmarks.length; i += 1) {
      const landmark = landmarks[i];
      features[i * 3] = landmark.x;
      features[i * 3 + 1] = landmark.y;
      features[i * 3 + 2] = landmark.z;
    }
    return features;
  }

  /** sklearn StandardScaler.transform, feature by feature. */
  normalise(features) {
    const normalised = new Float32Array(features.length);
    for (let i = 0; i < features.length; i += 1) {
      normalised[i] = (features[i] - this.mean[i]) / this.scale[i];
    }
    return normalised;
  }

  /**
   * Predict the letter for one frame of landmarks.
   * Returns { label, confidence, scores }, or null when there is nothing to
   * classify (no hand in frame, or the tracker handed back an odd shape).
   */
  predict(landmarks) {
    if (!this.model || !landmarks || landmarks.length !== LANDMARKS_PER_HAND) {
      return null;
    }

    const features = Classifier.flatten(landmarks);
    const normalised = this.normalise(features);

    const scores = tf.tidy(() => {
      const input = tf.tensor2d(Array.from(normalised), [1, FEATURES]);
      return this.model.predict(input).dataSync();
    });

    let best = 0;
    for (let i = 1; i < scores.length; i += 1) {
      if (scores[i] > scores[best]) best = i;
    }

    return {
      label: this.labels[best],
      confidence: scores[best],
      scores,
    };
  }

  dispose() {
    if (this.model) this.model.dispose();
    this.model = null;
  }
}
