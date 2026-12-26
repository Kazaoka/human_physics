#pragma once

#ifdef __ANDROID__
#include <android/asset_manager.h>
#endif
#include <cstdint>
#include <string>
#include <vector>

namespace hpd {

// Pure C++20 zero-dependency MLP inference runner for AMPW & GETW policy binaries.
class MlpPolicy {
public:
#ifdef __ANDROID__
    bool LoadFromAsset(AAssetManager* assets, const char* assetPath, const char* expectedMagic);
#endif
    bool LoadFromBuffer(const uint8_t* data, size_t totalBytes, const char* label, const char* expectedMagic);
    bool LoadFromFile(const std::string& filePath, const char* expectedMagic);
    bool IsLoaded() const { return loaded_; }

    uint32_t ObsDim() const { return obsDim_; }
    uint32_t ActDim() const { return actDim_; }

    // Runs SiLU-activated 2-hidden-layer MLP forward pass: outAct[actDim].
    void Forward(const float* obs, float* outAct) const;

private:
    bool loaded_ = false;
    uint32_t obsDim_ = 0;
    uint32_t h1_ = 0;
    uint32_t h2_ = 0;
    uint32_t actDim_ = 0;

    std::vector<float> obsMean_;
    std::vector<float> obsInvStd_;
    std::vector<float> w0_, b0_;
    std::vector<float> w1_, b1_;
    std::vector<float> w2_, b2_;

    mutable std::vector<float> tmpX_;
    mutable std::vector<float> tmpH1_;
    mutable std::vector<float> tmpH2_;
};

} // namespace hpd
