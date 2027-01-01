/**
 * Lightweight multivariate Ridge Regression solver:
 *   w = (X^T X + lambda * I)^(-1) X^T y
 * Uses Gauss-Jordan elimination with partial pivoting; intercept term (index 0)
 * is not penalized.
 */
export class RidgeRegressor {
  private weights: number[] | null = null;
  private readonly lambda: number;

  constructor(lambda = 1e-2) {
    this.lambda = lambda;
  }

  get isFitted(): boolean {
    return this.weights !== null;
  }

  reset() {
    this.weights = null;
  }

  fit(features: number[][], targets: number[]): boolean {
    const n = features.length;
    if (n < 3 || n !== targets.length) return false;
    const d = features[0].length + 1; // +1 for bias intercept

    // Build X with leading 1.0 intercept
    const xtx: number[][] = Array.from({ length: d }, () => new Array(d).fill(0));
    const xty: number[] = new Array(d).fill(0);

    for (let i = 0; i < n; i++) {
      const row = [1, ...features[i]];
      const y = targets[i];
      for (let r = 0; r < d; r++) {
        xty[r] += row[r] * y;
        for (let c = r; c < d; c++) {
          xtx[r][c] += row[r] * row[c];
        }
      }
    }

    // Symmetrize & add L2 penalty (skip bias index 0)
    for (let r = 0; r < d; r++) {
      for (let c = 0; c < r; c++) {
        xtx[r][c] = xtx[c][r];
      }
      if (r > 0) {
        xtx[r][r] += this.lambda;
      } else {
        xtx[r][r] += 1e-6;
      }
    }

    const sol = solveLinearSystem(xtx, xty);
    if (!sol) return false;
    this.weights = sol;
    return true;
  }

  predict(feature: number[]): number | null {
    if (!this.weights || this.weights.length !== feature.length + 1) return null;
    let sum = this.weights[0];
    for (let i = 0; i < feature.length; i++) {
      sum += this.weights[i + 1] * feature[i];
    }
    return sum;
  }
}

function solveLinearSystem(a: number[][], b: number[]): number[] | null {
  const n = b.length;
  const m = a.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    // Partial pivot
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
