// Spectral State Memory Kernel, C++17.
//
// Header-only recurrent sequence core with bounded sparse associative memory.
// The recurrent state is a bank of stable 2-D spectral cells. External memory
// writes are gated by information gain: Delta I = NLL_base - NLL_base+memory.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace spectral_state_memory {

// ---------- numerical helpers ----------

inline double softplus(double x) noexcept {
    if (std::isnan(x)) return x;
    if (x == std::numeric_limits<double>::infinity()) return x;
    if (x == -std::numeric_limits<double>::infinity()) return 0.0;
    if (x > 20.0) return x;
    if (x < -20.0) return std::exp(x);
    return std::log1p(std::exp(x));
}

inline double decay_from_gate(double gate) noexcept {
    if (std::isnan(gate)) return 0.0;
    const double sp = softplus(gate);
    if (!std::isfinite(sp)) return gate > 0.0 ? 0.0 : 1.0;
    return std::exp(-sp);
}

inline double information_gain(double loss_base, double loss_with_mem) noexcept {
    return loss_base - loss_with_mem;
}

inline bool valid_write_losses(double loss_base, double loss_with_mem,
                               double tau) noexcept {
    return std::isfinite(loss_base) &&
           std::isfinite(loss_with_mem) &&
           std::isfinite(tau) &&
           tau >= 0.0;
}

// ---------- Spectral cells ----------

struct SpectralState {
    std::size_t m = 0;
    std::vector<double> x;       // [2 * m]
    std::vector<double> omega;   // [m]
    std::vector<double> B;       // [2 * m]
    std::vector<double> rot;     // [cos(omega_j), sin(omega_j)] per cell

    SpectralState() = default;
    explicit SpectralState(std::size_t num_cells)
        : m(num_cells), x(2 * num_cells, 0.0),
          omega(num_cells, 0.0), B(2 * num_cells, 0.0),
          rot(2 * num_cells, 0.0) {
        set_identity_rotation();
    }

    std::size_t state_dim() const noexcept { return 2 * m; }

    void reset_state() noexcept {
        std::fill(x.begin(), x.end(), 0.0);
    }

    void prepare() noexcept {
        for (std::size_t j = 0; j < m; ++j) {
            rot[2 * j]     = std::cos(omega[j]);
            rot[2 * j + 1] = std::sin(omega[j]);
        }
    }

private:
    void set_identity_rotation() noexcept {
        for (std::size_t j = 0; j < m; ++j) {
            rot[2 * j]     = 1.0;
            rot[2 * j + 1] = 0.0;
        }
    }
};

// x_{t+1}^{(j)} = lambda_j R(omega_j) x_t^{(j)} + B_j u_j.
inline void spectral_step(SpectralState& s,
                          const double* gates,
                          const double* inputs) noexcept {
    if ((s.m > 0) && (!gates || !inputs)) return;

    double* x = s.x.data();
    const double* rot = s.rot.data();
    const double* B = s.B.data();
    for (std::size_t j = 0; j < s.m; ++j) {
        const double lam = decay_from_gate(gates[j]);
        const double cw = rot[2 * j];
        const double sw = rot[2 * j + 1];
        const double a = x[2 * j];
        const double b = x[2 * j + 1];
        const double u = inputs[j];
        x[2 * j]     = lam * (cw * a - sw * b) + B[2 * j]     * u;
        x[2 * j + 1] = lam * (sw * a + cw * b) + B[2 * j + 1] * u;
    }
}

// ---------- Sparse associative memory ----------

class SparseMemory {
public:
    SparseMemory(std::size_t capacity, std::size_t key_dim, std::size_t val_dim)
        : capacity_(capacity), key_dim_(key_dim), val_dim_(val_dim),
          keys_(capacity * key_dim, 0.0),
          vals_(capacity * val_dim, 0.0),
          head_(0), size_(0) {}

    std::size_t size() const noexcept { return size_; }
    std::size_t capacity() const noexcept { return capacity_; }
    std::size_t key_dim() const noexcept { return key_dim_; }
    std::size_t val_dim() const noexcept { return val_dim_; }

    static double information_gain(double loss_base, double loss_with_mem) noexcept {
        return spectral_state_memory::information_gain(loss_base, loss_with_mem);
    }

    static bool should_write(double loss_base, double loss_with_mem,
                             double tau) noexcept {
        return valid_write_losses(loss_base, loss_with_mem, tau) &&
               information_gain(loss_base, loss_with_mem) > tau;
    }

    void write(const double* key, const double* val) noexcept {
        if (capacity_ == 0 || !key || !val) return;

        const std::size_t slot = (size_ < capacity_) ? size_ : head_;
        std::copy_n(key, key_dim_, keys_.data() + slot * key_dim_);
        std::copy_n(val, val_dim_, vals_.data() + slot * val_dim_);
        if (size_ < capacity_) {
            ++size_;
        } else {
            head_ = (head_ + 1) % capacity_;
        }
    }

    // Hard top-k retrieval followed by a stable softmax over selected values.
    // The caller owns topk_scratch to keep this path allocation-free.
    void read(const double* query, std::size_t k,
              std::pair<double, std::size_t>* topk_scratch,
              double* out) const noexcept {
        if (!out) return;
        for (std::size_t v = 0; v < val_dim_; ++v) out[v] = 0.0;
        if (size_ == 0 || k == 0 || !query || !topk_scratch) return;

        const std::size_t kk = std::min(k, size_);
        auto cmp = [](const std::pair<double, std::size_t>& a,
                      const std::pair<double, std::size_t>& b) {
            return a.first > b.first;  // min-heap by score
        };

        std::size_t filled = 0;
        for (std::size_t i = 0; i < size_; ++i) {
            const double* key_i = keys_.data() + i * key_dim_;
            double score = 0.0;
            for (std::size_t d = 0; d < key_dim_; ++d) score += key_i[d] * query[d];
            if (!std::isfinite(score)) score = -std::numeric_limits<double>::infinity();

            if (filled < kk) {
                topk_scratch[filled++] = {score, i};
                if (filled == kk) std::make_heap(topk_scratch, topk_scratch + kk, cmp);
            } else if (score > topk_scratch[0].first) {
                std::pop_heap(topk_scratch, topk_scratch + kk, cmp);
                topk_scratch[kk - 1] = {score, i};
                std::push_heap(topk_scratch, topk_scratch + kk, cmp);
            }
        }

        double mx = topk_scratch[0].first;
        for (std::size_t i = 1; i < kk; ++i) mx = std::max(mx, topk_scratch[i].first);
        if (!std::isfinite(mx)) return;

        double z = 0.0;
        for (std::size_t i = 0; i < kk; ++i) {
            const double e = std::exp(topk_scratch[i].first - mx);
            topk_scratch[i].first = e;
            z += e;
        }
        if (!(z > 0.0) || !std::isfinite(z)) return;

        const double inv_z = 1.0 / z;
        for (std::size_t i = 0; i < kk; ++i) {
            const double alpha = topk_scratch[i].first * inv_z;
            const double* val_i = vals_.data() + topk_scratch[i].second * val_dim_;
            for (std::size_t v = 0; v < val_dim_; ++v) out[v] += alpha * val_i[v];
        }
    }

    void clear() noexcept {
        head_ = 0;
        size_ = 0;
    }

private:
    std::size_t capacity_;
    std::size_t key_dim_;
    std::size_t val_dim_;
    std::vector<double> keys_;
    std::vector<double> vals_;
    std::size_t head_;
    std::size_t size_;
};

}  // namespace spectral_state_memory
