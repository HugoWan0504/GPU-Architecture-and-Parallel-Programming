// All-pairs gravitational N-body simulation.
#include "../harness/cuda_check.h"
#include "../harness/nbody.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#define THREADS_PER_BLOCK 256

struct Particle {
    double pos[3];
    double vel[3];
    double mass;
    double potential;
    int id;
};

__global__ void compute_accelerations(const Particle* particles, double* acc,
                                      int n, double G, double eps) {
    __shared__ double source_x[THREADS_PER_BLOCK];
    __shared__ double source_y[THREADS_PER_BLOCK];
    __shared__ double source_z[THREADS_PER_BLOCK];
    __shared__ double source_mass[THREADS_PER_BLOCK];

    const int lane = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + lane;
    const bool active = i < n;

    double target_x = 0.0, target_y = 0.0, target_z = 0.0;
    if (active) {
        target_x = particles[i].pos[0];
        target_y = particles[i].pos[1];
        target_z = particles[i].pos[2];
    }

    double ax = 0.0, ay = 0.0, az = 0.0;

    for (int base = 0; base < n; base += THREADS_PER_BLOCK) {
        const int remaining = n - base;
        const int tile_count = remaining < THREADS_PER_BLOCK
                             ? remaining : THREADS_PER_BLOCK;

        if (lane < tile_count) {
            const Particle& particle = particles[base + lane];
            source_x[lane] = particle.pos[0];
            source_y[lane] = particle.pos[1];
            source_z[lane] = particle.pos[2];
            source_mass[lane] = particle.mass;
        }
        __syncthreads();

        if (active) {
            for (int offset = 0; offset < tile_count; ++offset) {
                if (base + offset == i) {
                    continue;
                }

                double dx = source_x[offset] - target_x;
                double dy = source_y[offset] - target_y;
                double dz = source_z[offset] - target_z;
                double dist2 = dx * dx + dy * dy + dz * dz + eps * eps;
                double dist3 = dist2 * sqrt(dist2);
                const double inv_dist3 = 1.0 / dist3;
                const double force_scale = G * source_mass[offset] * inv_dist3;
                ax += dx * force_scale;
                ay += dy * force_scale;
                az += dz * force_scale;
            }
        }
        __syncthreads();
    }

    if (active) {
        acc[3 * i + 0] = ax;
        acc[3 * i + 1] = ay;
        acc[3 * i + 2] = az;
    }
}

__global__ void compute_potential(Particle* particles, int n, double G, double eps) {
    __shared__ double source_x[THREADS_PER_BLOCK];
    __shared__ double source_y[THREADS_PER_BLOCK];
    __shared__ double source_z[THREADS_PER_BLOCK];
    __shared__ double source_mass[THREADS_PER_BLOCK];

    const int lane = threadIdx.x;
    const int i = blockIdx.x * blockDim.x + lane;
    const bool active = i < n;

    double target_x = 0.0, target_y = 0.0, target_z = 0.0;
    double target_mass = 0.0;
    if (active) {
        target_x = particles[i].pos[0];
        target_y = particles[i].pos[1];
        target_z = particles[i].pos[2];
        target_mass = particles[i].mass;
    }

    double potential = 0.0;
    for (int base = 0; base < n; base += THREADS_PER_BLOCK) {
        const int remaining = n - base;
        const int count = remaining < THREADS_PER_BLOCK
                        ? remaining : THREADS_PER_BLOCK;

        if (lane < count) {
            const Particle& source = particles[base + lane];
            source_x[lane] = source.pos[0];
            source_y[lane] = source.pos[1];
            source_z[lane] = source.pos[2];
            source_mass[lane] = source.mass;
        }
        __syncthreads();

        if (active) {
            for (int offset = 0; offset < count; ++offset) {
                if (base + offset == i) {
                    continue;
                }
                double dx = source_x[offset] - target_x;
                double dy = source_y[offset] - target_y;
                double dz = source_z[offset] - target_z;
                double dist2 = dx * dx + dy * dy + dz * dz + eps * eps;
                double dist = sqrt(dist2);
                potential += -G * target_mass * source_mass[offset] / dist;
            }
        }
        __syncthreads();
    }

    if (active) {
        particles[i].potential = potential;
    }
}

static void update_accelerations(const std::vector<Particle>& particles,
                                 std::vector<double>& acc, double G, double eps) {
    int n = (int)particles.size();
    Particle* d_particles;
    double* d_acc;
    CUDA_CHECK(cudaMalloc(&d_particles, n * sizeof(Particle)));
    CUDA_CHECK(cudaMalloc(&d_acc, 3 * n * sizeof(double)));
    CUDA_CHECK(cudaMemcpy(d_particles, particles.data(), n * sizeof(Particle),
                          cudaMemcpyHostToDevice));
    int blocks = (n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    compute_accelerations<<<blocks, THREADS_PER_BLOCK>>>(d_particles, d_acc, n, G, eps);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(acc.data(), d_acc, 3 * n * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_acc));
    CUDA_CHECK(cudaFree(d_particles));
}

static void compute_energy(std::vector<Particle>& particles, double G, double eps,
                           double* kinetic, double* potential) {
    int n = (int)particles.size();
    Particle* d_particles;
    CUDA_CHECK(cudaMalloc(&d_particles, n * sizeof(Particle)));
    CUDA_CHECK(cudaMemcpy(d_particles, particles.data(), n * sizeof(Particle),
                          cudaMemcpyHostToDevice));
    int blocks = (n + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    compute_potential<<<blocks, THREADS_PER_BLOCK>>>(d_particles, n, G, eps);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(particles.data(), d_particles, n * sizeof(Particle),
                          cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_particles));

    double ke = 0.0, pe = 0.0;
    for (int i = 0; i < n; i++) {
        const Particle& p = particles[i];
        double v2 = p.vel[0] * p.vel[0] + p.vel[1] * p.vel[1] + p.vel[2] * p.vel[2];
        ke += 0.5 * p.mass * v2;
        pe += 0.5 * p.potential;  // each pair is counted twice
    }
    *kinetic = ke;
    *potential = pe;
}

void simulate(const SimParams& p, const Body* in, Body* out, Energy* e) {
    int n = p.n;
    double G = p.G;
    double eps = p.softening;
    double dt = p.dt;

    std::vector<Particle> particles(n);
    std::vector<double> acc(3 * n);
    for (int i = 0; i < n; i++) {
        particles[i].pos[0] = in[i].x;
        particles[i].pos[1] = in[i].y;
        particles[i].pos[2] = in[i].z;
        particles[i].vel[0] = in[i].vx;
        particles[i].vel[1] = in[i].vy;
        particles[i].vel[2] = in[i].vz;
        particles[i].mass = in[i].mass;
        particles[i].potential = 0.0;
        particles[i].id = i;
    }

    double kinetic = 0.0, potential = 0.0;
    for (int step = 0; step < p.steps; step++) {
        update_accelerations(particles, acc, G, eps);

        for (int i = 0; i < n; i++) {
            for (int k = 0; k < 3; k++) {
                particles[i].vel[k] += acc[3 * i + k] * dt;
                particles[i].pos[k] += particles[i].vel[k] * dt;
            }
        }

        compute_energy(particles, G, eps, &kinetic, &potential);
        fprintf(stderr, "step %d: kinetic %.9e potential %.9e total %.9e\n", step + 1, kinetic,
                potential, kinetic + potential);
    }

    for (int i = 0; i < n; i++) {
        out[i].x = (float)particles[i].pos[0];
        out[i].y = (float)particles[i].pos[1];
        out[i].z = (float)particles[i].pos[2];
        out[i].vx = (float)particles[i].vel[0];
        out[i].vy = (float)particles[i].vel[1];
        out[i].vz = (float)particles[i].vel[2];
        out[i].mass = in[i].mass;
    }
    e->kinetic = kinetic;
    e->potential = potential;
}
