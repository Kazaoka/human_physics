#pragma once
// Zero-dependency C++17 MLP policy inference engine & reaction delay buffer
// for real-time MuJoCo baseball agents (Android / WebAssembly / Desktop).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace baseball_sim {

struct MlpPolicyView {
    int obs_dim = 0;
    int h1_dim = 0;
    int h2_dim = 0;
    int act_dim = 0;

    const float* obs_mean = nullptr;
    const float* obs_inv_std = nullptr;
    const float* w0 = nullptr;
    const float* b0 = nullptr;
    const float* w1 = nullptr;
    const float* b1 = nullptr;
    const float* w2 = nullptr;
    const float* b2 = nullptr;

    bool valid() const noexcept {
        return obs_dim > 0 && h1_dim > 0 && h2_dim > 0 && act_dim > 0 &&
               obs_mean && obs_inv_std && w0 && b0 && w1 && b1 && w2 && b2;
    }
};

// Owning storage when loading weights dynamically from a .bin file (BPP1 format)
class OwnedMlpPolicy {
public:
    bool load_from_binary(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;

        char magic[4] = {};
        ifs.read(magic, 4);
        if (std::memcmp(magic, "BPP1", 4) != 0) return false;

        uint32_t dims[4] = {};
        ifs.read(reinterpret_cast<char*>(dims), sizeof(dims));
        if (!ifs) return false;

        obs_dim_ = static_cast<int>(dims[0]);
        h1_dim_ = static_cast<int>(dims[1]);
        h2_dim_ = static_cast<int>(dims[2]);
        act_dim_ = static_cast<int>(dims[3]);

        const size_t total_floats =
            static_cast<size_t>(obs_dim_) * 2 +
            static_cast<size_t>(h1_dim_) * obs_dim_ + h1_dim_ +
            static_cast<size_t>(h2_dim_) * h1_dim_ + h2_dim_ +
            static_cast<size_t>(act_dim_) * h2_dim_ + act_dim_;

        storage_.resize(total_floats);
        ifs.read(reinterpret_cast<char*>(storage_.data()),
                 static_cast<std::streamsize>(total_floats * sizeof(float)));
        return static_cast<bool>(ifs);
    }

    MlpPolicyView view() const noexcept {
        MlpPolicyView v;
        if (storage_.empty()) return v;
        const float* p = storage_.data();
        v.obs_dim = obs_dim_;
        v.h1_dim = h1_dim_;
        v.h2_dim = h2_dim_;
        v.act_dim = act_dim_;

        v.obs_mean = p;    p += obs_dim_;
        v.obs_inv_std = p; p += obs_dim_;
        v.w0 = p;          p += static_cast<size_t>(h1_dim_) * obs_dim_;
        v.b0 = p;          p += h1_dim_;
        v.w1 = p;          p += static_cast<size_t>(h2_dim_) * h1_dim_;
        v.b1 = p;          p += h2_dim_;
        v.w2 = p;          p += static_cast<size_t>(act_dim_) * h2_dim_;
        v.b2 = p;
        return v;
    }

private:
    int obs_dim_ = 0;
    int h1_dim_ = 0;
    int h2_dim_ = 0;
    int act_dim_ = 0;
    std::vector<float> storage_;
};

// Scratchpad per worker thread (zero heap allocations during inference)
struct InferenceScratch {
    std::vector<float> x_norm;
    std::vector<float> h1;
    std::vector<float> h2;

    void ensure_capacity(const MlpPolicyView& p) {
        if (static_cast<int>(x_norm.size()) < p.obs_dim) x_norm.resize(p.obs_dim);
        if (static_cast<int>(h1.size()) < p.h1_dim) h1.resize(p.h1_dim);
        if (static_cast<int>(h2.size()) < p.h2_dim) h2.resize(p.h2_dim);
    }
};

// Pure C++ forward pass: obs -> VecNormalize(clip +-10) -> Linear+Tanh -> Linear+Tanh -> Linear -> clip[-1,1]
inline void infer_mlp_policy(
    const MlpPolicyView& p,
    const float* obs_in,
    float* act_out,
    InferenceScratch& scratch) noexcept
{
    scratch.ensure_capacity(p);

    // 1. Observation normalization
    for (int i = 0; i < p.obs_dim; ++i) {
        const float v = (obs_in[i] - p.obs_mean[i]) * p.obs_inv_std[i];
        scratch.x_norm[i] = std::clamp(v, -10.0f, 10.0f);
    }

    // 2. Layer 0: obs_dim -> h1_dim + tanh
    for (int r = 0; r < p.h1_dim; ++r) {
        const float* row = p.w0 + static_cast<size_t>(r) * p.obs_dim;
        float acc = p.b0[r];
        for (int c = 0; c < p.obs_dim; ++c) {
            acc += row[c] * scratch.x_norm[c];
        }
        scratch.h1[r] = std::tanh(acc);
    }

    // 3. Layer 1: h1_dim -> h2_dim + tanh
    for (int r = 0; r < p.h2_dim; ++r) {
        const float* row = p.w1 + static_cast<size_t>(r) * p.h1_dim;
        float acc = p.b1[r];
        for (int c = 0; c < p.h1_dim; ++c) {
            acc += row[c] * scratch.h1[c];
        }
        scratch.h2[r] = std::tanh(acc);
    }

    // 4. Output layer: h2_dim -> act_dim, clamped to [-1, 1]
    for (int r = 0; r < p.act_dim; ++r) {
        const float* row = p.w2 + static_cast<size_t>(r) * p.h2_dim;
        float acc = p.b2[r];
        for (int c = 0; c < p.h2_dim; ++c) {
            acc += row[c] * scratch.h2[c];
        }
        act_out[r] = std::clamp(acc, -1.0f, 1.0f);
    }
}

// Ring buffer for player-specific neural reaction delay (12 floats per tactical command)
template <int MaxSteps = 45, int CmdDim = 12>
class ReactionDelayBuffer {
public:
    void reset(const std::array<float, CmdDim>& initial_cmd) noexcept {
        for (auto& slot : buffer_) slot = initial_cmd;
        head_ = 0;
    }

    void push(const std::array<float, CmdDim>& cmd) noexcept {
        head_ = (head_ + 1) % MaxSteps;
        buffer_[head_] = cmd;
    }

    const std::array<float, CmdDim>& get_delayed(int delay_steps) const noexcept {
        const int clamped = std::clamp(delay_steps, 0, MaxSteps - 1);
        const int idx = (head_ - clamped + MaxSteps) % MaxSteps;
        return buffer_[idx];
    }

private:
    std::array<std::array<float, CmdDim>, MaxSteps> buffer_{};
    int head_ = 0;
};

}  // namespace baseball_sim
