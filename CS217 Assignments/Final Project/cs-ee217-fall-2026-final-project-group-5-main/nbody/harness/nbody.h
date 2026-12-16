// N-body interface. Owned by the course staff; do not modify.
// The nightly build replaces this directory with the official copy.
#pragma once

// One body, as stored in the input and output.
struct Body {
    float x, y, z;     // position
    float vx, vy, vz;  // velocity
    float mass;
};

// Simulation parameters.
struct SimParams {
    int n;            // number of bodies
    int steps;        // number of time steps
    float dt;         // time step
    float softening;  // softening length (epsilon)
    float G;          // gravitational constant
};

// Energies of the final state.
struct Energy {
    double kinetic;    // sum_i 0.5 * m_i * |v_i|^2
    double potential;  // -G * sum_{i<j} m_i * m_j / sqrt(|r_i - r_j|^2 + eps^2)
};

// Implemented in src/. Advances the p.n bodies in `in` by p.steps time steps
// and writes the final state to `out` (both arrays hold p.n bodies and live in
// host memory) and the energies of the final state to `e`.
//
// Each step, for every body i:
//   a_i  = G * sum_{j != i} m_j * (r_j - r_i) / (|r_j - r_i|^2 + eps^2)^(3/2)
//   v_i += a_i * dt
//   r_i += v_i * dt
// where all accelerations of a step are computed from the positions at the
// start of that step.
void simulate(const SimParams& p, const Body* in, Body* out, Energy* e);
