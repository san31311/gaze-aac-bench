/**
 * Z-score standardized multivariate Ridge Regression solver:
 *   1. Standardizes each feature column to mean 0, std 1 so small-amplitude
 *      pure eye-movement features (iris shifts, eyeLook blendshapes) receive full
 *      weight instead of being crushed by L2 regularization.
 *   2. Solves w = (Z^T Z + diag(lambda_j))^-1 Z^T y via Gauss-Jordan elimination.
 */
export class RidgeRegressor {
  private weights: number[] | null = null;
  private means: number[] | null = null;
  private stds: number[] | null = null;
  private readonly lambda: number;

  constructor(lambda = 0.25) {
    this.lambda = lambda;
  }

  get isFitted(): boolean {
    return this.weights !== null;
  }

  reset() {
    this.weights = null;
    this.means = null;
    this.stds = null;
  }

  fit(features: number[][], targets: number[], perFeaturePenalties?: number[]): boolean {
    const n = features.length;
    if (n < 4 || n !== targets.length) return false;
    const p = features[0].length;
    if (p === 0) return false;

    // 1. Compute mean and std per feature
    const means = new Array<number>(p).fill(0);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < p; j++) {
        means[j] += features[i][j];
      }
    }
    for (let j = 0; j < p; j++) means[j] /= n;

    const stds = new Array<number>(p).fill(0);
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < p; j++) {
        const diff = features[i][j] - means[j];
        stds[j] += diff * diff;
      }
    }
    for (let j = 0; j < p; j++) {
      const s = Math.sqrt(stds[j] / n);
      // Guard near-constant features from blowing up standardization
      stds[j] = s > 1e-4 ? s : 1.0;
    }

    // 2. Build normal equations (Z^T Z + Lambda) w = Z^T y
    const d = p + 1; // index 0 is unpenalized intercept
    const xtx: number[][] = Array.from({ length: d }, () => new Array(d).fill(0));
    const xty: number[] = new Array(d).fill(0);

    for (let i = 0; i < n; i++) {
      const row = new Array<number>(d);
      row[0] = 1;
      for (let j = 0; j < p; j++) {
        row[j + 1] = (features[i][j] - means[j]) / stds[j];
      }
      const y = targets[i];
      for (let r = 0; r < d; r++) {
        xty[r] += row[r] * y;
        for (let c = r; c < d; c++) {
          xtx[r][c] += row[r] * row[c];
        }
      }
    }

    for (let r = 0; r < d; r++) {
      for (let c = 0; c < r; c++) {
        xtx[r][c] = xtx[c][r];
      }
      if (r === 0) {
        xtx[r][r] += 1e-6;
      } else {
        const pen = perFeaturePenalties?.[r - 1] ?? this.lambda;
        // Scale penalty gently with sample size so calibration behaves consistently
        xtx[r][r] += pen * Math.max(1, n / 25);
      }
    }

    const sol = solveLinearSystem(xtx, xty);
    if (!sol) return false;
    this.weights = sol;
    this.means = means;
    this.stds = stds;
    return true;
  }

  predict(feature: number[]): number | null {
    if (!this.weights || !this.means || !this.stds || feature.length !== this.means.length) {
      return null;
    }
    let sum = this.weights[0];
    for (let j = 0; j < feature.length; j++) {
      const z = (feature[j] - this.means[j]) / this.stds[j];
      // Soft clamp extreme outlier z-scores to prevent wild cursor jumps
      const clampedZ = Math.max(-5, Math.min(5, z));
      sum += this.weights[j + 1] * clampedZ;
    }
    return sum;
  }
}

function solveLinearSystem(a: number[][], b: number[]): number[] | null {
  const n = b.length;
  const m = a.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(m[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(m[r][col]);
      if (v > maxVal) {
        maxVal = v;
        pivotRow = r;
      }
    }
    if (maxVal < 1e-12) return null;

    if (pivotRow !== col) {
      const tmp = m[col];
      m[col] = m[pivotRow];
      m[pivotRow] = tmp;
    }

    const pivot = m[col][col];
    for (let c = col; c <= n; c++) {
      m[col][c] /= pivot;
    }

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = m[r][col];
      if (factor === 0) continue;
      for (let c = col; c <= n; c++) {
        m[r][c] -= factor * m[col][c];
      }
    }
  }

  return m.map((row) => row[n]);
}
