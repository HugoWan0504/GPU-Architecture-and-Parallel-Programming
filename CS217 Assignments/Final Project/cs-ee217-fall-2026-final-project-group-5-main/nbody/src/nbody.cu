// All-pairs gravitational N-body simulation.
#include "../harness/cuda_check.h"
#include "../harness/nbody.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#define THREADS_PER_BLOCK 128

struct Particle {
    double pos[3];
    double vel[3];
    double mass;
    double potential;
    int id;
};

constexpr int LANES_PER_TARGET = 8;
static_assert(THREADS_PER_BLOCK % 32 == 0,
              "The full-warp shuffle mask requires complete warps.");

__device__ __forceinline__ double sum_target_lanes(double value) {
    #pragma unroll
    for (int delta = LANES_PER_TARGET / 2; delta > 0; delta /= 2) {
        value += __shfl_down_sync(0xffffffffu, value, delta, LANES_PER_TARGET);
    }
    return value;
}

template <bool need_acc, bool need_potential>
__global__ void compute_interactions(double* particle_data, double* acc, int n,
                                     double G, double eps) {
    __shared__ double source_x[THREADS_PER_BLOCK];
    __shared__ double source_y[THREADS_PER_BLOCK];
    __shared__ double source_z[THREADS_PER_BLOCK];
    __shared__ double source_mass[THREADS_PER_BLOCK];

    const int lane = threadIdx.x;
    const int group_lane = lane % LANES_PER_TARGET;
    const int i = blockIdx.x * (THREADS_PER_BLOCK / LANES_PER_TARGET)
                + lane / LANES_PER_TARGET;
    const bool active = i < n;

    double target_x = 0.0, target_y = 0.0, target_z = 0.0;
    if (active) {
        target_x = particle_data[0 * n + i];
        target_y = particle_data[1 * n + i];
        target_z = particle_data[2 * n + i];
    }

    double ax = 0.0, ay = 0.0, az = 0.0;
    double potential = 0.0;
    const double target_mass = active && need_potential ? particle_data[3 * n + i] : 0.0;

    for (int base = 0; base < n; base += THREADS_PER_BLOCK) {
        const int remaining = n - base;
        const int tile_count = remaining < THREADS_PER_BLOCK
                             ? remaining : THREADS_PER_BLOCK;

        if (lane < tile_count) {
            const int j = base + lane;
            source_x[lane] = particle_data[j];
            source_y[lane] = particle_data[n + j];
            source_z[lane] = particle_data[2 * n + j];
            source_mass[lane] = particle_data[3 * n + j];
        }
        __syncthreads();

        if (active) {
            for (int offset = group_lane; offset < tile_count;
                 offset += LANES_PER_TARGET) {
                if (base + offset == i) {
                    continue;
                }

                const float dx = static_cast<float>(source_x[offset] - target_x);
                const float dy = static_cast<float>(source_y[offset] - target_y);
                const float dz = static_cast<float>(source_z[offset] - target_z);
                const float softening2 = static_cast<float>(eps * eps);
                const float dist2 = dx * dx + dy * dy + dz * dz + softening2;
                const double inv_dist = static_cast<double>(1.0f / sqrtf(dist2));
                if constexpr (need_potential) {
                    potential += -G * target_mass * source_mass[offset] * inv_dist;
                }
                if constexpr (need_acc) {
                    const double inv_dist3 = inv_dist * inv_dist * inv_dist;
                    const double force_scale = G * source_mass[offset] * inv_dist3;
                    ax += dx * force_scale;
                    ay += dy * force_scale;
                    az += dz * force_scale;
                }
            }
        }
        __syncthreads();
    }

    // Every lane reaches the shuffle, even for out-of-range targets.
    if constexpr (need_potential) {
        potential = sum_target_lanes(potential);
    }
    if constexpr (need_acc) {
        ax = sum_target_lanes(ax);
        ay = sum_target_lanes(ay);
        az = sum_target_lanes(az);
    }

    if (active && group_lane == 0 && need_potential) {
        particle_data[4 * n + i] = potential;
    }
    if (active && group_lane == 0 && need_acc) {
        acc[3 * i + 0] = ax;
        acc[3 * i + 1] = ay;
        acc[3 * i + 2] = az;
    }
}

static void update_interactions(std::vector<Particle>& particles,
                                std::vector<double>& acc, double G, double eps,
                                bool need_acc, bool need_potential,
                                double* d_particles, double* d_acc,
                                std::vector<double>& packed) {
    const int n = static_cast<int>(particles.size());
    if (n == 0) {
        return;
    }

    for (int i = 0; i < n; ++i) {
        const Particle& particle = particles[i];
        packed[i] = particle.pos[0];
        packed[n + i] = particle.pos[1];
        packed[2 * n + i] = particle.pos[2];
        packed[3 * n + i] = particle.mass;
    }
    CUDA_CHECK(cudaMemcpy(d_particles, packed.data(), 4 * n * sizeof(double),
                          cudaMemcpyHostToDevice));

    constexpr int targets_per_block = THREADS_PER_BLOCK / LANES_PER_TARGET;
    const int blocks = (n + targets_per_block - 1) / targets_per_block;
    if (need_acc && need_potential) {
        compute_interactions<true, true><<<blocks, THREADS_PER_BLOCK>>>(
            d_particles, d_acc, n, G, eps);
    } else if (need_acc) {
        compute_interactions<true, false><<<blocks, THREADS_PER_BLOCK>>>(
            d_particles, d_acc, n, G, eps);
    } else {
        compute_interactions<false, true><<<blocks, THREADS_PER_BLOCK>>>(
            d_particles, d_acc, n, G, eps);
    }
    CUDA_CHECK(cudaGetLastError());

    if (need_acc) {
        CUDA_CHECK(cudaMemcpy(acc.data(), d_acc, 3 * n * sizeof(double),
                              cudaMemcpyDeviceToHost));
    }
    if (need_potential) {
        CUDA_CHECK(cudaMemcpy(packed.data(), d_particles + 4 * n,
                              n * sizeof(double), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n; ++i) {
            particles[i].potential = packed[i];
        }
    }
}

static void sum_energy(const std::vector<Particle>& particles,
                       double* kinetic, double* potential) {
    const int n = static_cast<int>(particles.size());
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
    std::vector<double> packed;
    double* d_particles = nullptr;
    double* d_acc = nullptr;
    if (p.steps > 0 && n > 0) {
        packed.resize(4 * static_cast<size_t>(n));
        CUDA_CHECK(cudaMalloc(&d_particles, 5 * n * sizeof(double)));
        CUDA_CHECK(cudaMalloc(&d_acc, 3 * n * sizeof(double)));
        update_interactions(particles, acc, G, eps, true, false, d_particles, d_acc, packed);
    }
    for (int step = 0; step < p.steps; step++) {

        for (int i = 0; i < n; i++) {
            for (int k = 0; k < 3; k++) {
                particles[i].vel[k] += acc[3 * i + k] * dt;
                particles[i].pos[k] += particles[i].vel[k] * dt;
            }
        }

        const bool has_next_step = step + 1 < p.steps;
        update_interactions(particles, acc, G, eps, has_next_step, true,
                            d_particles, d_acc, packed);
        sum_energy(particles, &kinetic, &potential);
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
    if (d_particles != nullptr) {
        CUDA_CHECK(cudaFree(d_acc));
        CUDA_CHECK(cudaFree(d_particles));
    }
    e->kinetic = kinetic;
    e->potential = potential;
}
