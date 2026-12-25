/**
 * Client-side hand landmark normalization and RBF SVM gesture classifier.
 * Matches backend/landmarks.py + scikit-learn StandardScaler + SVC(probability=True).
 */

const NUM_LANDMARKS = 21;
const FEATURE_DIM = 63;
const MIDDLE_MCP_INDEX = 9;

export function normalizeLandmarks(landmarks, handedness = "Right") {
  if (!Array.isArray(landmarks) || landmarks.length !== NUM_LANDMARKS) {
    return null;
  }

  const w = landmarks[0];
  const wx = w[0], wy = w[1], wz = w[2];
  const isLeft = typeof handedness === "string" && handedness.trim().toLowerCase() === "left";

  const relative = new Float64Array(FEATURE_DIM);
  for (let i = 0; i < NUM_LANDMARKS; i++) {
    const p = landmarks[i];
    const rx = p[0] - wx;
    const ry = p[1] - wy;
    const rz = p[2] - wz;
    if (!Number.isFinite(rx) || !Number.isFinite(ry) || !Number.isFinite(rz)) {
      return null;
    }
    const base = i * 3;
    relative[base] = isLeft ? -rx : rx;
    relative[base + 1] = ry;
    relative[base + 2] = rz;
  }

  const mBase = MIDDLE_MCP_INDEX * 3;
  const handSize = Math.hypot(relative[mBase], relative[mBase + 1], relative[mBase + 2]);
  if (handSize < 1e-6) {
    return null;
  }

  for (let i = 0; i < FEATURE_DIM; i++) {
    relative[i] /= handSize;
  }
  return relative;
}

function sigmoidPredict(dec, probA, probB) {
  const fApB = dec * probA + probB;
  if (fApB >= 0) {
    const e = Math.exp(-fApB);
    return e / (1.0 + e);
  }
  return 1.0 / (1.0 + Math.exp(fApB));
}

function multiclassProbability(k, r) {
  const p = new Float64Array(k);
  const Q = Array.from({ length: k }, () => new Float64Array(k));
  const Qp = new Float64Array(k);
  const eps = 0.005 / k;
  const maxIter = Math.max(100, k);

  for (let t = 0; t < k; t++) {
    p[t] = 1.0 / k;
    Q[t][t] = 0;
    for (let j = 0; j < t; j++) {
      Q[t][t] += r[j][t] * r[j][t];
      Q[t][j] = Q[j][t];
    }
    for (let j = t + 1; j < k; j++) {
      Q[t][t] += r[j][t] * r[j][t];
      Q[t][j] = -r[j][t] * r[t][j];
    }
  }

  for (let iter = 0; iter < maxIter; iter++) {
    let pQp = 0.0;
    for (let t = 0; t < k; t++) {
      let s = 0.0;
      for (let j = 0; j < k; j++) {
        s += Q[t][j] * p[j];
      }
      Qp[t] = s;
      pQp += p[t] * s;
    }

    let maxError = 0.0;
    for (let t = 0; t < k; t++) {
      const error = Math.abs(Qp[t] - pQp);
      if (error > maxError) maxError = error;
    }
    if (maxError < eps) break;

    for (let t = 0; t < k; t++) {
      const diff = (-Qp[t] + pQp) / Q[t][t];
      p[t] += diff;
      pQp = (pQp + diff * (diff * Q[t][t] + 2.0 * Qp[t])) / (1.0 + diff) / (1.0 + diff);
      for (let j = 0; j < k; j++) {
        Qp[j] = (Qp[j] + diff * Q[t][j]) / (1.0 + diff);
        p[j] /= 1.0 + diff;
      }
    }
  }
  return p;
}

export class GestureClassifier {
  constructor(modelData) {
    this.classes = modelData.classes;
    this.k = this.classes.length;
    this.mean = Float64Array.from(modelData.scaler_mean);
    this.scale = Float64Array.from(modelData.scaler_scale);
    this.gamma = modelData.gamma;
    this.nSupport = modelData.n_support;
    this.sv = modelData.support_vectors;
    this.nSV = this.sv.length;
    this.dualCoef = modelData.dual_coef;
    this.intercept = modelData.intercept;
    this.probA = modelData.probA;
    this.probB = modelData.probB;

    this.starts = new Int32Array(this.k);
    let offset = 0;
    for (let i = 0; i < this.k; i++) {
      this.starts[i] = offset;
      offset += this.nSupport[i];
    }

    // Reusable scratch buffers to avoid per-frame allocations
    this._scaled = new Float64Array(FEATURE_DIM);
    this._kval = new Float64Array(this.nSV);
    this._pairwise = Array.from({ length: this.k }, () => new Float64Array(this.k));
  }

  predict(landmarks, handedness = "Right") {
    const features = normalizeLandmarks(landmarks, handedness);
    if (!features) return null;

    const scaled = this._scaled;
    for (let d = 0; d < FEATURE_DIM; d++) {
      scaled[d] = (features[d] - this.mean[d]) / this.scale[d];
    }

    const kval = this._kval;
    const gamma = this.gamma;
    for (let j = 0; j < this.nSV; j++) {
      const svj = this.sv[j];
      let distSq = 0.0;
      for (let d = 0; d < FEATURE_DIM; d++) {
        const diff = scaled[d] - svj[d];
        distSq += diff * diff;
      }
      kval[j] = Math.exp(-gamma * distSq);
    }

    const k = this.k;
    const r = this._pairwise;
    const minProb = 1e-7;
    let pIdx = 0;

    for (let i = 0; i < k; i++) {
      const si = this.starts[i];
      const ci = this.nSupport[i];
      for (let j = i + 1; j < k; j++) {
        const sj = this.starts[j];
        const cj = this.nSupport[j];
        const coef1 = this.dualCoef[j - 1];
        const coef2 = this.dualCoef[i];

        let sum = 0.0;
        for (let m = 0; m < ci; m++) {
          sum += coef1[si + m] * kval[si + m];
        }
        for (let m = 0; m < cj; m++) {
          sum += coef2[sj + m] * kval[sj + m];
        }
        const dec = sum + this.intercept[pIdx];
        let prob = sigmoidPredict(dec, this.probA[pIdx], this.probB[pIdx]);
        if (prob < minProb) prob = minProb;
        if (prob > 1.0 - minProb) prob = 1.0 - minProb;
        r[i][j] = prob;
        r[j][i] = 1.0 - prob;
        pIdx++;
      }
    }

    const probs = multiclassProbability(k, r);
    let bestIdx = 0;
    for (let i = 1; i < k; i++) {
      if (probs[i] > probs[bestIdx]) bestIdx = i;
    }

    return {
      gesture: this.classes[bestIdx],
      confidence: probs[bestIdx],
    };
  }
}
