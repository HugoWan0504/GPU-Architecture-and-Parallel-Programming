// Sparse solver interface. Owned by the course staff; do not modify.
// The nightly build replaces this directory with the official copy.
#pragma once
#include <cstdint>

// One nonzero of the matrix.
struct Entry {
    int32_t row;
    int32_t col;
    double val;
};

// Problem size.
struct Problem {
    int n;         // matrix dimension (A is n x n)
    int64_t nnz;   // number of entries in A
    int nrhs;      // number of right-hand sides
    int iters;     // conjugate-gradient iterations per right-hand side
};

// Implemented in src/. All arrays live in host memory.
//   A:     nnz entries of a symmetric positive-definite matrix, in no particular
//          order. Each (row, col) pair appears at most once; the diagonal is included.
//   B:     nrhs * n right-hand sides; right-hand side k is B[k * n .. k * n + n - 1].
//   X:     nrhs * n solutions, same layout as B.
//   resid: nrhs * iters residual norms; resid[k * iters + t] is ||r|| after iteration t + 1.
//
// For every right-hand side b, run exactly p.iters iterations of the conjugate-gradient
// method, starting from x = 0, in double precision:
//
//   x = 0;  r = b;  p = r;  rr = r . r
//   repeat iters times:
//       q     = A p
//       pq    = p . q
//       alpha = (pq != 0) ? rr / pq : 0
//       x     = x + alpha p
//       r     = r - alpha q
//       rr'   = r . r
//       beta  = (rr != 0) ? rr' / rr : 0
//       p     = r + beta p
//       rr    = rr'
//       record sqrt(rr) in resid
//
// Floating-point sums may be evaluated in any order. The verifier accepts small
// differences (see verify.cpp).
void solve(const Problem& p, const Entry* A, const double* B, double* X, double* resid);
