// Dense linear algebra on 2D number arrays (arrays of rows).
// The heavy lifting (determinant, inverse, solve) goes through a single LU
// decomposition with partial pivoting, which keeps the numerics reasonable.

function dims(a) {
  const rows = a.length;
  const cols = rows === 0 ? 0 : a[0].length;
  return [rows, cols];
}

export function shape(a) {
  return dims(a);
}

export function identity(n) {
  const m = [];
  for (let i = 0; i < n; i++) {
    m.push(new Array(n).fill(0));
    m[i][i] = 1;
  }
  return m;
}

export function transpose(a) {
  const [r, c] = dims(a);
  const t = [];
  for (let j = 0; j < c; j++) {
    const row = new Array(r);
    for (let i = 0; i < r; i++) row[i] = a[i][j];
    t.push(row);
  }
  return t;
}

export function add(a, b) {
  const [ra, ca] = dims(a);
  const [rb, cb] = dims(b);
  if (ra !== rb || ca !== cb) throw new Error("add: shape mismatch");
  return a.map((row, i) => row.map((v, j) => v + b[i][j]));
}

export function sub(a, b) {
  const [ra, ca] = dims(a);
  const [rb, cb] = dims(b);
  if (ra !== rb || ca !== cb) throw new Error("sub: shape mismatch");
  return a.map((row, i) => row.map((v, j) => v - b[i][j]));
}

export function scale(a, k) {
  return a.map((row) => row.map((v) => v * k));
}

export function multiply(a, b) {
  const [ra, ca] = dims(a);
  const [rb, cb] = dims(b);
  if (ca !== rb) throw new Error(`multiply: inner dimensions ${ca} != ${rb}`);
  const out = [];
  for (let i = 0; i < ra; i++) {
    const row = new Array(cb).fill(0);
    for (let k = 0; k < ca; k++) {
      const aik = a[i][k];
      if (aik === 0) continue;
      const brow = b[k];
      for (let j = 0; j < cb; j++) row[j] += aik * brow[j];
    }
    out.push(row);
  }
  return out;
}

// Matrix-vector product; v is a flat array.
export function matVec(a, v) {
  const [r, c] = dims(a);
  if (c !== v.length) throw new Error("matVec: dimension mismatch");
  const out = new Array(r).fill(0);
  for (let i = 0; i < r; i++) {
    let s = 0;
    for (let j = 0; j < c; j++) s += a[i][j] * v[j];
    out[i] = s;
  }
  return out;
}

// LU decomposition with partial pivoting: PA = LU.
// Returns { lu, piv, sign } where `lu` stores L (below diag, unit) and U (diag+above)
// packed into one matrix, `piv` is the row permutation, and `sign` is the pivot parity.
function luDecompose(a) {
  const [n, c] = dims(a);
  if (n !== c) throw new Error("LU requires a square matrix");
  const lu = a.map((row) => row.slice());
  const piv = Array.from({ length: n }, (_, i) => i);
  let sign = 1;

  for (let k = 0; k < n; k++) {
    // find the pivot row (largest magnitude in column k)
    let p = k;
    let big = Math.abs(lu[k][k]);
    for (let i = k + 1; i < n; i++) {
      const v = Math.abs(lu[i][k]);
      if (v > big) { big = v; p = i; }
    }
    if (big === 0) throw new Error("matrix is singular");
    if (p !== k) {
      [lu[p], lu[k]] = [lu[k], lu[p]];
      [piv[p], piv[k]] = [piv[k], piv[p]];
      sign = -sign;
    }
    const pivot = lu[k][k];
    for (let i = k + 1; i < n; i++) {
      const factor = (lu[i][k] /= pivot);
      for (let j = k + 1; j < n; j++) lu[i][j] -= factor * lu[k][j];
    }
  }
  return { lu, piv, sign };
}

export function determinant(a) {
  const [n] = dims(a);
  if (n === 0) return 1;
  let det;
  try {
    const { lu, sign } = luDecompose(a);
    det = sign;
    for (let i = 0; i < n; i++) det *= lu[i][i];
  } catch {
    return 0; // singular -> determinant is exactly zero
  }
  return det;
}

// Solve A x = b for a single right-hand-side vector b.
export function solve(a, b) {
  const { lu, piv } = luDecompose(a);
  const n = lu.length;
  // apply the permutation to b
  const y = new Array(n);
  for (let i = 0; i < n; i++) y[i] = b[piv[i]];
  // forward substitution (L has unit diagonal)
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < i; j++) y[i] -= lu[i][j] * y[j];
  }
  // back substitution (U)
  const x = new Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let s = y[i];
    for (let j = i + 1; j < n; j++) s -= lu[i][j] * x[j];
    x[i] = s / lu[i][i];
  }
  return x;
}

export function inverse(a) {
  const [n] = dims(a);
  const { lu, piv } = luDecompose(a);
  const inv = identity(n);
  // solve for each column of the identity, reusing the single factorization
  for (let col = 0; col < n; col++) {
    const y = new Array(n);
    for (let i = 0; i < n; i++) y[i] = inv[piv[i]][col];
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < i; j++) y[i] -= lu[i][j] * y[j];
    }
    for (let i = n - 1; i >= 0; i--) {
      let s = y[i];
      for (let j = i + 1; j < n; j++) s -= lu[i][j] * inv[j][col];
      inv[i][col] = s / lu[i][i];
    }
  }
  return inv;
}

export function trace(a) {
  const [n, c] = dims(a);
  if (n !== c) throw new Error("trace requires a square matrix");
  let t = 0;
  for (let i = 0; i < n; i++) t += a[i][i];
  return t;
}

// Equality within a tolerance, useful for tests and convergence checks.
export function equals(a, b, tol = 1e-9) {
  const [ra, ca] = dims(a);
  const [rb, cb] = dims(b);
  if (ra !== rb || ca !== cb) return false;
  for (let i = 0; i < ra; i++) {
    for (let j = 0; j < ca; j++) {
      if (Math.abs(a[i][j] - b[i][j]) > tol) return false;
    }
  }
  return true;
}
