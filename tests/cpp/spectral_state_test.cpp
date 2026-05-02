// Build:
//   g++ -O3 -std=c++17 -Wall -Wextra -I Spectral-State-Memory-Kernel/include Spectral-State-Memory-Kernel/tests/spectral_state_test.cpp -o spectral_state_test
//
// Verifies the Spectral State Memory Kernel: rotation-cell dynamics, the ring
// buffer forget policy, top-k softmax read, and the information-gain write
// gate.

#include "spectral_state_memory/spectral_state.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <utility>
#include <vector>

namespace gm = spectral_state_memory;

namespace {

int g_failed = 0;

void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failed;
    }
}

void check_close(double got, double want, double tol, const char* msg) {
    if (std::abs(got - want) > tol) {
        std::fprintf(stderr, "FAIL: %s  got=%.12g want=%.12g (|d|=%.3g, tol=%.3g)\n",
                     msg, got, want, std::abs(got - want), tol);
        ++g_failed;
    }
}

void test_softplus_stable() {
    check_close(gm::softplus(0.0), std::log(2.0), 1e-12, "softplus(0)");
    check_close(gm::softplus(50.0), 50.0, 1e-9, "softplus saturates linearly");
    check_close(gm::softplus(-50.0), std::exp(-50.0), 1e-15,
                "softplus stays positive at -inf");
}

void test_decay_from_gate_handles_nonfinite_inputs() {
    check_close(gm::decay_from_gate(-std::numeric_limits<double>::infinity()),
                1.0, 0.0, "gate=-inf keeps state");
    check_close(gm::decay_from_gate(std::numeric_limits<double>::infinity()),
                0.0, 0.0, "gate=+inf forgets state");
    check_close(gm::decay_from_gate(std::numeric_limits<double>::quiet_NaN()),
                0.0, 0.0, "gate=nan fails closed");
}

void test_spectral_step_rotation_only() {
    // gate = -inf -> softplus = 0 -> lambda = 1 (pure rotation), B = 0 ->
    // ignore input. Then x rotates by omega each step.
    gm::SpectralState s(/*num_cells=*/1);
    s.x[0] = 1.0; s.x[1] = 0.0;
    s.omega[0] = 0.5;
    s.B[0] = 0.0; s.B[1] = 0.0;
    s.prepare();

    const double gate = -1000.0;  // lambda ~ exp(0) = 1
    const double u = 7.0;
    gm::spectral_step(s, &gate, &u);
    check_close(s.x[0], std::cos(0.5), 1e-12, "rotation only x[0]");
    check_close(s.x[1], std::sin(0.5), 1e-12, "rotation only x[1]");

    // Apply many steps; magnitude must stay (very nearly) on the unit circle.
    for (int t = 0; t < 100; ++t) gm::spectral_step(s, &gate, &u);
    const double r = std::hypot(s.x[0], s.x[1]);
    check_close(r, 1.0, 1e-9, "no decay -> unit circle");
}

void test_spectral_step_decay_contracts() {
    // gate = +large -> lambda ~ 0 -> state forgets exponentially when B = 0.
    gm::SpectralState s(1);
    s.x[0] = 3.0; s.x[1] = -4.0;
    s.omega[0] = 0.7; s.B[0] = 0.0; s.B[1] = 0.0;
    s.prepare();

    const double gate = 5.0;  // softplus(5) ~ 5, lambda ~ exp(-5) ~ 0.0067
    const double u = 0.0;
    const double r0 = std::hypot(s.x[0], s.x[1]);
    gm::spectral_step(s, &gate, &u);
    const double r1 = std::hypot(s.x[0], s.x[1]);
    check(r1 < r0, "high gate contracts state");
    const double lam = std::exp(-gm::softplus(5.0));
    check_close(r1, lam * r0, 1e-12, "contraction factor matches lambda");
}

void test_spectral_step_input_drives_state() {
    // Zero state, lambda < 1, drive a single cell with B = (1, 0) and u = 1.
    gm::SpectralState s(2);
    s.omega[0] = 0.0; s.omega[1] = 0.0;
    s.B[0] = 1.0; s.B[1] = 0.0; s.B[2] = 0.0; s.B[3] = 1.0;
    s.prepare();

    double gates[2] = {0.0, 0.0};
    double inputs[2] = {1.0, 0.0};
    gm::spectral_step(s, gates, inputs);
    check_close(s.x[0], 1.0, 1e-15, "B drives cell 0 first coord");
    check_close(s.x[1], 0.0, 1e-15, "no cross-cell leak");
    check_close(s.x[2], 0.0, 1e-15, "no cross-cell leak");
    check_close(s.x[3], 0.0, 1e-15, "cell 1 untouched without input");
}

void test_memory_write_and_read_recovers_value() {
    // Single key/value: read should return the value (softmax of one entry).
    gm::SparseMemory mem(/*capacity=*/4, /*key_dim=*/3, /*val_dim=*/2);
    double k[3] = {1.0, 0.0, 0.0};
    double v[2] = {0.7, -0.3};
    mem.write(k, v);
    check(mem.size() == 1, "size after one write");

    std::pair<double, std::size_t> scratch[2];
    double out[2] = {0.0, 0.0};
    mem.read(k, /*k=*/2, scratch, out);
    check_close(out[0], 0.7, 1e-15, "single-entry read returns value [0]");
    check_close(out[1], -0.3, 1e-15, "single-entry read returns value [1]");
}

void test_memory_topk_picks_aligned_key() {
    gm::SparseMemory mem(8, 2, 1);
    // Three keys; the third one is aligned with the query. Softmax over top-2
    // should weight the aligned key heavily.
    double k0[2] = {0.0, 1.0};   double v0[1] = {0.0};
    double k1[2] = {-1.0, 0.0};  double v1[1] = {-1.0};
    double k2[2] = {1.0, 0.0};   double v2[1] = {1.0};
    mem.write(k0, v0);
    mem.write(k1, v1);
    mem.write(k2, v2);

    double q[2] = {5.0, 0.0};  // strongly aligned with k2
    std::pair<double, std::size_t> scratch[2];
    double out[1];
    mem.read(q, 2, scratch, out);
    check(out[0] > 0.99, "top-2 softmax concentrates on aligned key");
}

void test_memory_ring_buffer_evicts_oldest() {
    // Capacity 2. Write three (k, v) pairs with orthogonal keys so each can be
    // probed independently. After three writes the first must be gone.
    gm::SparseMemory mem(2, 3, 1);
    double k0[3] = {1.0, 0.0, 0.0}; double v0[1] = {-100.0};
    double k1[3] = {0.0, 1.0, 0.0}; double v1[1] = {7.0};
    double k2[3] = {0.0, 0.0, 1.0}; double v2[1] = {9.0};
    mem.write(k0, v0);
    mem.write(k1, v1);
    mem.write(k2, v2);
    check(mem.size() == 2, "size capped at capacity");

    // Strong queries along each axis reveal which entries survived.
    std::pair<double, std::size_t> scratch[1];
    double out[1];
    double q1[3] = {0.0, 10.0, 0.0};
    double q2[3] = {0.0, 0.0, 10.0};
    double q0[3] = {10.0, 0.0, 0.0};
    mem.read(q1, 1, scratch, out);
    check_close(out[0], 7.0, 1e-15, "ring keeps second-newest entry");
    mem.read(q2, 1, scratch, out);
    check_close(out[0], 9.0, 1e-15, "ring keeps newest entry");
    mem.read(q0, 1, scratch, out);
    check(out[0] != -100.0, "evicted entry is not retrievable");
}

void test_memory_information_gain_gate() {
    check(gm::SparseMemory::should_write(/*loss_base=*/2.0,
                                         /*loss_with_mem=*/1.0,
                                         /*tau=*/0.5),
          "delta_I=1.0 > tau=0.5 -> write");
    check(!gm::SparseMemory::should_write(2.0, 1.9, 0.5),
          "delta_I=0.1 < tau=0.5 -> skip");
    check(!gm::SparseMemory::should_write(1.0, 2.0, 0.0),
          "negative gain never writes");
    check(!gm::SparseMemory::should_write(std::numeric_limits<double>::quiet_NaN(),
                                          1.0, 0.0),
          "nan base loss never writes");
    check(!gm::SparseMemory::should_write(2.0, 1.0, -0.1),
          "negative tau is rejected");
}

void test_memory_empty_read_zeroes_output() {
    gm::SparseMemory mem(4, 3, 2);
    double q[3] = {1.0, 2.0, 3.0};
    std::pair<double, std::size_t> scratch[2];
    double out[2] = {1.0, 1.0};
    mem.read(q, 2, scratch, out);
    check_close(out[0], 0.0, 0.0, "empty memory zeroes output [0]");
    check_close(out[1], 0.0, 0.0, "empty memory zeroes output [1]");
}

void test_memory_zero_capacity_is_safe() {
    gm::SparseMemory mem(0, 3, 2);
    double key[3] = {1.0, 2.0, 3.0};
    double val[2] = {4.0, 5.0};
    mem.write(key, val);
    check(mem.size() == 0, "zero-capacity memory ignores writes");

    std::pair<double, std::size_t> scratch[1];
    double out[2] = {9.0, 9.0};
    mem.read(key, 1, scratch, out);
    check_close(out[0], 0.0, 0.0, "zero-capacity read zeroes output [0]");
    check_close(out[1], 0.0, 0.0, "zero-capacity read zeroes output [1]");
}

void bench_spectral_scan() {
    // T tokens through m cells: O(T * m). One scan, no growing cache.
    const std::size_t m = 64;
    const std::size_t T = 200000;
    gm::SpectralState s(m);
    for (std::size_t j = 0; j < m; ++j) {
        s.omega[j] = 0.01 * static_cast<double>(j + 1);
        s.B[2 * j]     = 0.1;
        s.B[2 * j + 1] = -0.1;
    }
    s.prepare();
    std::vector<double> gates(m, 1.0);
    std::vector<double> inputs(m, 0.5);

    auto t0 = std::chrono::steady_clock::now();
    for (std::size_t t = 0; t < T; ++t) {
        gm::spectral_step(s, gates.data(), inputs.data());
    }
    auto t1 = std::chrono::steady_clock::now();
    const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
    std::printf("spectral_step: m=%zu, T=%zu  ->  %.0f ns/token, %.2f Mtok/s\n",
                m, T, ns / T, (T * 1.0e9 / ns) / 1.0e6);
}

void bench_memory_read() {
    // M entries, one query, top-k. Captures how O(M*k) read scales today;
    // becomes O(k log M) once a cover-tree index replaces the heap select.
    const std::size_t M = 4096;
    const std::size_t key_dim = 32;
    const std::size_t val_dim = 32;
    const std::size_t k = 8;
    gm::SparseMemory mem(M, key_dim, val_dim);
    std::vector<double> key(key_dim), val(val_dim);
    for (std::size_t i = 0; i < M; ++i) {
        for (std::size_t d = 0; d < key_dim; ++d) {
            key[d] = std::sin(0.001 * static_cast<double>(i * key_dim + d));
            val[d] = std::cos(0.001 * static_cast<double>(i * val_dim + d));
        }
        mem.write(key.data(), val.data());
    }
    std::vector<double> query(key_dim, 0.1);
    std::vector<std::pair<double, std::size_t>> scratch(k);
    std::vector<double> out(val_dim);

    const std::size_t reps = 20000;
    auto t0 = std::chrono::steady_clock::now();
    for (std::size_t r = 0; r < reps; ++r) {
        mem.read(query.data(), k, scratch.data(), out.data());
    }
    auto t1 = std::chrono::steady_clock::now();
    const double ns = std::chrono::duration<double, std::nano>(t1 - t0).count() / reps;
    std::printf("memory.read: M=%zu, key_dim=%zu, val_dim=%zu, k=%zu  ->  %.0f ns/read\n",
                M, key_dim, val_dim, k, ns);
}

}  // namespace

int main() {
    test_softplus_stable();
    test_decay_from_gate_handles_nonfinite_inputs();
    test_spectral_step_rotation_only();
    test_spectral_step_decay_contracts();
    test_spectral_step_input_drives_state();
    test_memory_write_and_read_recovers_value();
    test_memory_topk_picks_aligned_key();
    test_memory_ring_buffer_evicts_oldest();
    test_memory_information_gain_gate();
    test_memory_empty_read_zeroes_output();
    test_memory_zero_capacity_is_safe();

    if (g_failed != 0) {
        std::fprintf(stderr, "%d test(s) failed.\n", g_failed);
        return EXIT_FAILURE;
    }
    std::printf("All %s tests passed.\n", "spectral_state");
    bench_spectral_scan();
    bench_memory_read();
    return EXIT_SUCCESS;
}
