#include "physics/MlpPolicy.h"

#ifdef __ANDROID__
#include <android/log.h>
#define HPD_LOGI(...) __android_log_print(ANDROID_LOG_INFO, "HPD", __VA_ARGS__)
#define HPD_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "HPD", __VA_ARGS__)
#else
#include <cstdio>
#define HPD_LOGI(...) do { std::fprintf(stdout, "[INFO] " __VA_ARGS__); std::fputc('\n', stdout); } while (0)
#define HPD_LOGE(...) do { std::fprintf(stderr, "[ERR]  " __VA_ARGS__); std::fputc('\n', stderr); } while (0)
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace hpd {

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace {

inline float DotRow(const float* a, const float* b, uint32_t n) {
#if defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float32x4_t acc = vaddq_f32(acc0, acc1);
    float sum = vaddvq_f32(acc);
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
#else
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
#endif
}

#if defined(__ARM_NEON)
inline float32x4_t FastExpNeon(float32x4_t x) {
    // Clamp to [-20, 20] (SiLU clamps to [-30, 30]; exp(-20) ~ 2e-9, exp(20) ~ 4.85e8)
    const float32x4_t lo = vdupq_n_f32(-20.0f);
    const float32x4_t hi = vdupq_n_f32(20.0f);
    x = vmaxq_f32(lo, vminq_f32(hi, x));
    // Range reduction: exp(x) = 2^n * exp(r), n = round(x * log2(e)), r = x - n * ln(2)
    const float32x4_t log2e = vdupq_n_f32(1.4426950408889634f);
    const float32x4_t ln2_hi = vdupq_n_f32(0.693145751953125f);
    const float32x4_t ln2_lo = vdupq_n_f32(1.4286067653301870e-6f);
    const float32x4_t t = vmulq_f32(x, log2e);
    const int32x4_t n = vcvtnq_s32_f32(t);
    const float32x4_t nf = vcvtq_f32_s32(n);
    float32x4_t r = vfmsq_f32(x, nf, ln2_hi);
    r = vfmsq_f32(r, nf, ln2_lo);
    // Degree-5 Horner polynomial on r in [-0.3466, 0.3466] (max rel error < 1e-6)
    float32x4_t p = vdupq_n_f32(1.0f / 120.0f);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f),  p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f),         p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),         p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f),         p, r);
    // Construct 2^n via IEEE-754 exponent bits
    const int32x4_t pow2n_i = vshlq_n_s32(vaddq_s32(n, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(pow2n_i));
}

inline float32x4_t SiLUNeon(float32x4_t x) {
    const float32x4_t c = vmaxq_f32(vdupq_n_f32(-30.0f), vminq_f32(vdupq_n_f32(30.0f), x));
    const float32x4_t denom = vaddq_f32(vdupq_n_f32(1.0f), FastExpNeon(vnegq_f32(c)));
    // 2-step Newton-Raphson reciprocal (~full IEEE-754 float accuracy, lower latency than vdivq_f32!)
    float32x4_t inv = vrecpeq_f32(denom);
    inv = vmulq_f32(vrecpsq_f32(denom, inv), inv);
    inv = vmulq_f32(vrecpsq_f32(denom, inv), inv);
    return vmulq_f32(c, inv);
}

// 4-row tiled 8-wide unrolled GEMV with pure-register vpaddq reduction (zero stack spill!)
void Linear4(const float* w, const float* b, const float* x, float* out, uint32_t outDim, uint32_t inDim, bool applySiLU) {
    uint32_t r = 0;
    for (; r + 4 <= outDim; r += 4) {
        const float* r0 = w + static_cast<size_t>(r + 0) * inDim;
        const float* r1 = w + static_cast<size_t>(r + 1) * inDim;
        const float* r2 = w + static_cast<size_t>(r + 2) * inDim;
        const float* r3 = w + static_cast<size_t>(r + 3) * inDim;
        float32x4_t a0 = vdupq_n_f32(0.0f);
        float32x4_t a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f);
        float32x4_t a3 = vdupq_n_f32(0.0f);
        uint32_t i = 0;
        for (; i + 8 <= inDim; i += 8) {
            const float32x4_t x0 = vld1q_f32(x + i);
            const float32x4_t x1 = vld1q_f32(x + i + 4);
            a0 = vfmaq_f32(a0, vld1q_f32(r0 + i), x0);
            a1 = vfmaq_f32(a1, vld1q_f32(r1 + i), x0);
            a2 = vfmaq_f32(a2, vld1q_f32(r2 + i), x0);
            a3 = vfmaq_f32(a3, vld1q_f32(r3 + i), x0);
            a0 = vfmaq_f32(a0, vld1q_f32(r0 + i + 4), x1);
            a1 = vfmaq_f32(a1, vld1q_f32(r1 + i + 4), x1);
            a2 = vfmaq_f32(a2, vld1q_f32(r2 + i + 4), x1);
            a3 = vfmaq_f32(a3, vld1q_f32(r3 + i + 4), x1);
        }
        for (; i + 4 <= inDim; i += 4) {
            const float32x4_t xv = vld1q_f32(x + i);
            a0 = vfmaq_f32(a0, vld1q_f32(r0 + i), xv);
            a1 = vfmaq_f32(a1, vld1q_f32(r1 + i), xv);
            a2 = vfmaq_f32(a2, vld1q_f32(r2 + i), xv);
            a3 = vfmaq_f32(a3, vld1q_f32(r3 + i), xv);
        }
        // Horizontal reduction strictly in NEON registers (no stack spill!)
        const float32x4_t p01 = vpaddq_f32(a0, a1);
        const float32x4_t p23 = vpaddq_f32(a2, a3);
        float32x4_t v = vaddq_f32(vpaddq_f32(p01, p23), vld1q_f32(b + r));
        if (i < inDim) {
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            for (; i < inDim; ++i) {
                const float xv = x[i];
                t0 += r0[i] * xv;
                t1 += r1[i] * xv;
                t2 += r2[i] * xv;
                t3 += r3[i] * xv;
            }
            const float tail[4] = {t0, t1, t2, t3};
            v = vaddq_f32(v, vld1q_f32(tail));
        }
        if (applySiLU) {
            v = SiLUNeon(v);
        } else {
            v = vmaxq_f32(vdupq_n_f32(-1.0f), vminq_f32(vdupq_n_f32(1.0f), v));
        }
        vst1q_f32(out + r, v);
    }
    for (; r < outDim; ++r) {
        const float* row = w + static_cast<size_t>(r) * inDim;
        float s = b[r] + DotRow(row, x, inDim);
        if (applySiLU) {
            const float c = std::clamp(s, -30.0f, 30.0f);
            out[r] = c / (1.0f + std::exp(-c));
        } else {
            out[r] = std::clamp(s, -1.0f, 1.0f);
        }
    }
}
#endif

inline float SiLU(float x) {
    const float c = std::clamp(x, -30.0f, 30.0f);
    return c / (1.0f + std::exp(-c));
}

} // namespace

bool MlpPolicy::LoadFromBuffer(const uint8_t* data, size_t totalBytes, const char* label, const char* expectedMagic) {
    loaded_ = false;
    if (!data || totalBytes < 20) {
        HPD_LOGE("MlpPolicy: buffer too small: %s", label ? label : "(null)");
        return false;
    }

    if (std::memcmp(data, expectedMagic, 4) != 0) {
        HPD_LOGE("MlpPolicy: magic mismatch in %s (expected %s)", label ? label : "(null)", expectedMagic);
        return false;
    }

    uint32_t dims[4]{};
    std::memcpy(dims, data + 4, sizeof(dims));
    obsDim_ = dims[0];
    h1_ = dims[1];
    h2_ = dims[2];
    actDim_ = dims[3];

    const size_t neededFloats =
        static_cast<size_t>(obsDim_) * 2 +
        static_cast<size_t>(h1_) * obsDim_ + h1_ +
        static_cast<size_t>(h2_) * h1_ + h2_ +
        static_cast<size_t>(actDim_) * h2_ + actDim_;
    if (totalBytes < 20 + neededFloats * sizeof(float)) {
        HPD_LOGE("MlpPolicy: truncated weights in %s", label ? label : "(null)");
        return false;
    }

    const auto* f = reinterpret_cast<const float*>(data + 20);
    auto take = [&](std::vector<float>& dst, size_t n) {
        dst.assign(f, f + n);
        f += n;
    };

    take(obsMean_, obsDim_);
    take(obsInvStd_, obsDim_);
    take(w0_, static_cast<size_t>(h1_) * obsDim_);
    take(b0_, h1_);
    take(w1_, static_cast<size_t>(h2_) * h1_);
    take(b1_, h2_);
    take(w2_, static_cast<size_t>(actDim_) * h2_);
    take(b2_, actDim_);

    tmpX_.resize(obsDim_);
    tmpH1_.resize(h1_);
    tmpH2_.resize(h2_);
    loaded_ = true;
    HPD_LOGI("MlpPolicy loaded %s (%s): (%u -> %u -> %u -> %u)",
             label ? label : "(null)", expectedMagic, obsDim_, h1_, h2_, actDim_);
    return true;
}

bool MlpPolicy::LoadFromFile(const std::string& filePath, const char* expectedMagic) {
    loaded_ = false;
    std::ifstream ifs(filePath, std::ios::binary | std::ios::ate);
    if (!ifs) {
        HPD_LOGE("MlpPolicy: failed to open file %s", filePath.c_str());
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz < 20) {
        HPD_LOGE("MlpPolicy: file too small: %s", filePath.c_str());
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
        HPD_LOGE("MlpPolicy: failed to read file %s", filePath.c_str());
        return false;
    }
    return LoadFromBuffer(buf.data(), buf.size(), filePath.c_str(), expectedMagic);
}

#ifdef __ANDROID__
bool MlpPolicy::LoadFromAsset(AAssetManager* assets, const char* assetPath, const char* expectedMagic) {
    loaded_ = false;
    if (!assets) return false;
    AAsset* asset = AAssetManager_open(assets, assetPath, AASSET_MODE_BUFFER);
    if (!asset) {
        HPD_LOGE("MlpPolicy: failed to open asset %s", assetPath);
        return false;
    }
    const size_t totalBytes = static_cast<size_t>(AAsset_getLength(asset));
    if (totalBytes < 20) {
        AAsset_close(asset);
        HPD_LOGE("MlpPolicy: asset too small: %s", assetPath);
        return false;
    }
    std::vector<uint8_t> buf(totalBytes);
    AAsset_read(asset, buf.data(), totalBytes);
    AAsset_close(asset);
    return LoadFromBuffer(buf.data(), buf.size(), assetPath, expectedMagic);
}
#endif

void MlpPolicy::Forward(const float* obs, float* outAct) const {
    if (!loaded_) {
        std::fill(outAct, outAct + actDim_, 0.0f);
        return;
    }
#if defined(__ARM_NEON)
    const float32x4_t lo = vdupq_n_f32(-10.0f);
    const float32x4_t hi = vdupq_n_f32(10.0f);
    uint32_t i = 0;
    for (; i + 4 <= obsDim_; i += 4) {
        const float32x4_t d = vsubq_f32(vld1q_f32(obs + i), vld1q_f32(obsMean_.data() + i));
        const float32x4_t s = vmulq_f32(d, vld1q_f32(obsInvStd_.data() + i));
        vst1q_f32(tmpX_.data() + i, vmaxq_f32(lo, vminq_f32(hi, s)));
    }
    for (; i < obsDim_; ++i) {
        tmpX_[i] = std::clamp((obs[i] - obsMean_[i]) * obsInvStd_[i], -10.0f, 10.0f);
    }
    Linear4(w0_.data(), b0_.data(), tmpX_.data(),  tmpH1_.data(), h1_,     obsDim_, true);
    Linear4(w1_.data(), b1_.data(), tmpH1_.data(), tmpH2_.data(), h2_,     h1_,     true);
    Linear4(w2_.data(), b2_.data(), tmpH2_.data(), outAct,        actDim_, h2_,     false);
#else
    for (uint32_t i = 0; i < obsDim_; ++i) {
        tmpX_[i] = std::clamp((obs[i] - obsMean_[i]) * obsInvStd_[i], -10.0f, 10.0f);
    }
    for (uint32_t r = 0; r < h1_; ++r) {
        const float* row = w0_.data() + static_cast<size_t>(r) * obsDim_;
        tmpH1_[r] = SiLU(b0_[r] + DotRow(row, tmpX_.data(), obsDim_));
    }
    for (uint32_t r = 0; r < h2_; ++r) {
        const float* row = w1_.data() + static_cast<size_t>(r) * h1_;
        tmpH2_[r] = SiLU(b1_[r] + DotRow(row, tmpH1_.data(), h1_));
    }
    for (uint32_t r = 0; r < actDim_; ++r) {
        const float* row = w2_.data() + static_cast<size_t>(r) * h2_;
        outAct[r] = std::clamp(b2_[r] + DotRow(row, tmpH2_.data(), h2_), -1.0f, 1.0f);
    }
#endif
}

} // namespace hpd
