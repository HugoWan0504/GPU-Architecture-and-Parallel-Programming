// Conjugate-gradient solver for a sparse symmetric positive-definite matrix.
#include "../harness/cuda_check.h"
#include "../harness/spsolve.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#define THREADS_PER_BLOCK 256

struct Triplet {
    long long row;
    long long col;
    double val;
};

static int blocks_for(long long n) { return (int)((n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK); }

// y = A x for a matrix stored as a list of triplets (y must be zeroed first).
__global__ void spmv(const Triplet* A, long long nnz, const double* x, double* y) {
    long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (k < nnz) atomicAdd(&y[A[k].row], A[k].val * x[A[k].col]);
}

// y = y + a * x
__global__ void axpy(double* y, const double* x, double a, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = y[i] + a * x[i];
}

// p = r + b * p
__global__ void update_direction(double* p, const double* r, double b, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = r[i] + b * p[i];
}

// *result += a . b (result must be zeroed first)
__global__ void dot(const double* a, const double* b, long long n, double* result) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(result, a[i] * b[i]);
}

static double host_dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); i++) s += a[i] * b[i];
    return s;
}

static void multiply(const Triplet* d_A, long long nnz, const std::vector<double>& p,
                     std::vector<double>& q) {
    long long n = (long long)p.size();
    double *d_p, *d_q;
    CUDA_CHECK(cudaMalloc(&d_p, n * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_q, n * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_p, p.data(), n * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_q, 0, n * sizeof(double)));
    spmv<<<blocks_for(nnz), THREADS_PER_BLOCK>>>(d_A, nnz, d_p, d_q);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(q.data(), d_q, n * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_p));
    CUDA_CHECK(cudaFree(d_q));
}

// x += alpha p; r -= alpha q; returns r . r
static double update_solution(std::vector<double>& x, std::vector<double>& r,
                              const std::vector<double>& p, const std::vector<double>& q,
                              double alpha) {
    long long n = (long long)x.size();
    size_t bytes = n * sizeof(double);
    double *d_x, *d_r, *d_p, *d_q, *d_rr;
    CUDA_CHECK(cudaMalloc(&d_x, bytes));
    CUDA_CHECK(cudaMalloc(&d_r, bytes));
    CUDA_CHECK(cudaMalloc(&d_p, bytes));
    CUDA_CHECK(cudaMalloc(&d_q, bytes));
    CUDA_CHECK(cudaMalloc(&d_rr, sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_x, x.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r, r.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_p, p.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, q.data(), bytes, cudaMemcpyHostToDevice));
    axpy<<<blocks_for(n), THREADS_PER_BLOCK>>>(d_x, d_p, alpha, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    axpy<<<blocks_for(n), THREADS_PER_BLOCK>>>(d_r, d_q, -alpha, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemset(d_rr, 0, sizeof(double)));
    dot<<<blocks_for(n), THREADS_PER_BLOCK>>>(d_r, d_r, n, d_rr);
    CUDA_CHECK(cudaDeviceSynchronize());
    double rr = 0.0;
    CUDA_CHECK(cudaMemcpy(&rr, d_rr, sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(x.data(), d_x, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r.data(), d_r, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_r));
    CUDA_CHECK(cudaFree(d_p));
    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_rr));
    return rr;
}

// p = r + beta p
static void update_search_direction(std::vector<double>& p, const std::vector<double>& r,
                                    double beta) {
    long long n = (long long)p.size();
    size_t bytes = n * sizeof(double);
    double *d_p, *d_r;
    CUDA_CHECK(cudaMalloc(&d_p, bytes));
    CUDA_CHECK(cudaMalloc(&d_r, bytes));
    CUDA_CHECK(cudaMemcpy(d_p, p.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_r, r.data(), bytes, cudaMemcpyHostToDevice));
    update_direction<<<blocks_for(n), THREADS_PER_BLOCK>>>(d_p, d_r, beta, n);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(p.data(), d_p, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_p));
    CUDA_CHECK(cudaFree(d_r));
}

void solve(const Problem& p, const Entry* A, const double* B, double* X, double* resid) {
    long long n = p.n, nnz = p.nnz;
    std::vector<Triplet> triplets(nnz);
    for (long long k = 0; k < nnz; k++) {
        triplets[k].row = A[k].row;
        triplets[k].col = A[k].col;
        triplets[k].val = A[k].val;
    }

    for (int k = 0; k < p.nrhs; k++) {
        Triplet* d_A;
        CUDA_CHECK(cudaMalloc(&d_A, nnz * sizeof(Triplet)));
        CUDA_CHECK(cudaMemcpy(d_A, triplets.data(), nnz * sizeof(Triplet), cudaMemcpyHostToDevice));

        std::vector<double> x(n, 0.0), r(B + k * n, B + (k + 1) * n), dir(r), q(n);
        double rr = host_dot(r, r);
        for (int it = 0; it < p.iters; it++) {
            multiply(d_A, nnz, dir, q);
            double pq = host_dot(dir, q);
            double alpha = pq != 0.0 ? rr / pq : 0.0;
            double rr_new = update_solution(x, r, dir, q, alpha);
            double beta = rr != 0.0 ? rr_new / rr : 0.0;
            update_search_direction(dir, r, beta);
            rr = rr_new;
            resid[(long long)k * p.iters + it] = sqrt(rr);
        }
        for (long long i = 0; i < n; i++) X[k * n + i] = x[i];
        CUDA_CHECK(cudaFree(d_A));
    }
}
