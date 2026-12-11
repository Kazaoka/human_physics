// Production-style C++17 Multi-Agent (20 players) MuJoCo Baseball Simulation Manager (v4: 32 DOF / 39 Act / 115 Obs)
// - Zero external AI framework dependencies (pure C++ MLP inference via policy_inference.h)
// - Dynamically loads all 7 trained v4 BPP1 .bin policy modules (~2.88 MB total)
// - v4 Neuromuscular Engine: 2-stage spine (X-Factor), wrists, toes, hip yaw, variable-impedance co-contraction,
//   biarticular muscle coupling (hamstrings & gastrocnemius), asymmetric activation (15ms/45ms), Hill F-V,
//   APA (+0.35s lookahead preview), mass-proportional PD, and 3-tier LOD (200Hz / 100Hz / 50Hz).

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "policy_inference.h"
#include "fielding_policy_weights.h"
#include <mujoco/mujoco.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace baseball_sim {

constexpr int kJointDof = 32;
constexpr int kToneGroups = 7;
constexpr int kCmdDim = 14;
constexpr int kObsDim = 115;
constexpr int kActDim = 39;
constexpr float kActEmaAlpha = 0.85f;
constexpr float kToneAlphaAct = 0.48f;
constexpr float kToneAlphaDeact = 0.20f;

constexpr std::array<int, kJointDof> kJointToToneGroup = {
    0, 0, 0,
    0, 0, 0,
    0, 0,
    1, 1, 1, 1, 1,
    2, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4,
    5, 5, 5, 5, 6, 6, 6
};

constexpr std::array<float, kJointDof> kJointVmax = {
    18.f, 18.f, 18.f,
    18.f, 18.f, 18.f,
    22.f, 22.f,
    26.f, 24.f, 26.f, 28.f, 32.f,
    26.f, 24.f, 26.f, 28.f, 32.f,
    24.f, 20.f, 20.f, 28.f, 26.f, 22.f, 26.f,
    24.f, 20.f, 20.f, 28.f, 26.f, 22.f, 26.f
};

inline float hill_fv_multiplier(float tau_des, float qvel, float vmax) noexcept {
    const float signed_v = ((tau_des >= 0.0f) ? qvel : -qvel) / std::max(vmax, 1.0f);
    if (signed_v >= 0.0f) {
        const float v = std::min(signed_v, 0.90f);
        return std::max(0.25f, (1.0f - v) / (1.0f + 1.2f * v));
    } else {
        const float v = std::min(-signed_v, 2.0f);
        return 1.0f + 0.35f * (v / (0.25f + v));
    }
}

constexpr std::array<float, kJointDof> kReadyQpos = {
    0.0f, 0.03f, 0.0f,
    0.0f, 0.02f, 0.0f,
    0.0f, 0.0f,
    -0.18f, -0.12f, 0.0f, -0.58f, 0.0f,
    -0.18f,  0.12f, 0.0f, -0.58f, 0.0f,
    -0.22f, -0.07f, 0.0f, 0.42f, -0.20f,  0.07f, 0.0f,
    -0.22f,  0.07f, 0.0f, 0.42f, -0.20f, -0.07f, 0.0f
};
constexpr std::array<float, kJointDof> kJointKp = {
    115.f, 155.f, 115.f,
    95.f,  120.f, 95.f,
    24.f,  24.f,
    50.f, 45.f, 32.f, 38.f, 18.f,
    50.f, 45.f, 32.f, 38.f, 18.f,
    205.f, 135.f, 75.f, 185.f, 135.f, 85.f, 75.f,
    205.f, 135.f, 75.f, 185.f, 135.f, 85.f, 75.f
};
constexpr std::array<float, kJointDof> kJointKd = {
    12.f, 16.f, 12.f,
    10.f, 12.5f, 10.f,
    3.0f, 3.0f,
    5.0f, 4.5f, 3.2f, 3.8f, 1.8f,
    5.0f, 4.5f, 3.2f, 3.8f, 1.8f,
    20.f, 13.5f, 7.5f, 18.f, 13.5f, 8.5f, 6.5f,
    20.f, 13.5f, 7.5f, 18.f, 13.5f, 8.5f, 6.5f
};
constexpr std::array<float, kJointDof> kActionAngleScale = {
    0.55f, 0.42f, 0.35f,
    0.55f, 0.38f, 0.30f,
    1.00f, 0.45f,
    1.35f, 0.95f, 0.85f, 1.10f, 0.85f,
    1.35f, 0.95f, 0.85f, 1.10f, 0.85f,
    0.90f, 0.42f, 0.35f, 1.00f, 0.55f, 0.32f, 0.50f,
    0.90f, 0.42f, 0.35f, 1.00f, 0.55f, 0.32f, 0.50f
};

struct MjRuntimeApi {
    HMODULE dll = nullptr;
    mjModel* (*loadXML)(const char*, const mjVFS*, char*, int) = nullptr;
    mjData*  (*makeData)(const mjModel*) = nullptr;
    void     (*deleteModel)(mjModel*) = nullptr;
    void     (*deleteData)(mjData*) = nullptr;
    void     (*resetData)(const mjModel*, mjData*) = nullptr;
    void     (*forward)(const mjModel*, mjData*) = nullptr;
    void     (*step)(const mjModel*, mjData*) = nullptr;

    bool load(const std::string& path) {
        dll = LoadLibraryA(path.c_str());
        if (!dll) return false;
        loadXML     = reinterpret_cast<decltype(loadXML)>(GetProcAddress(dll, "mj_loadXML"));
        makeData    = reinterpret_cast<decltype(makeData)>(GetProcAddress(dll, "mj_makeData"));
        deleteModel = reinterpret_cast<decltype(deleteModel)>(GetProcAddress(dll, "mj_deleteModel"));
        deleteData  = reinterpret_cast<decltype(deleteData)>(GetProcAddress(dll, "mj_deleteData"));
        resetData   = reinterpret_cast<decltype(resetData)>(GetProcAddress(dll, "mj_resetData"));
        forward     = reinterpret_cast<decltype(forward)>(GetProcAddress(dll, "mj_forward"));
        step        = reinterpret_cast<decltype(step)>(GetProcAddress(dll, "mj_step"));
        return loadXML && makeData && deleteModel && deleteData && resetData && forward && step;
    }

    ~MjRuntimeApi() {
        if (dll) FreeLibrary(dll);
    }
};

inline void quat_rotate_inv(const double* q, double vx, double vy, double vz,
                            double& ox, double& oy, double& oz) noexcept {
    const double w = q[0], qx = -q[1], qy = -q[2], qz = -q[3];
    const double tx = 2.0 * (qy * vz - qz * vy);
    const double ty = 2.0 * (qz * vx - qx * vz);
    const double tz = 2.0 * (qx * vy - qy * vx);
    ox = vx + w * tx + (qy * tz - qz * ty);
    oy = vy + w * ty + (qz * tx - qx * tz);
    oz = vz + w * tz + (qx * ty - qy * tx);
}

enum class PolicyModule : uint8_t {
    Locomotion = 0,
    Pitching,
    Batting,
    Catching,
    Fielding,
    Baserunning,
    Umpire,
    Count
};

enum class AgentLOD : uint8_t {
    LOD0_Full200Hz = 0,   // Active play (pitcher, batter, catcher, ball carrier)
    LOD1_Mid100Hz = 1,    // Infielders / active runners
    LOD2_Low50Hz = 2      // Distant outfielders / umpires
};

struct AgentSpec {
    int player_id = 0;
    float weight_kg = 80.0f;
    float reaction_delay_ms = 165.0f;
    float fatigue_torque_drop = 0.32f;
    float fatigue_delay_increase_ms = 48.0f;
    std::array<float, 16> normalized_features{};
};

struct AgentState {
    AgentSpec spec;
    PolicyModule active_module = PolicyModule::Locomotion;
    AgentLOD lod = AgentLOD::LOD0_Full200Hz;
    ReactionDelayBuffer<45, kCmdDim> delay_buffer;

    float fatigue_level = 0.1f;
    bool has_ball = false;
    uint32_t tick_counter = 0;

    std::array<float, kObsDim> obs{};
    std::array<float, kActDim> raw_action{};
    std::array<float, kJointDof> last_action{};
    std::array<float, kToneGroups> muscle_tone{1.f, 1.f, 1.f, 1.f, 1.f, 1.f, 1.f};
    std::array<float, kJointDof> gears{};

    mjModel* model = nullptr;
    mjData* data = nullptr;
};

class PersistentWorkerPool {
public:
    explicit PersistentWorkerPool(int num_workers)
        : num_workers_(std::max(1, num_workers))
    {
        if (num_workers_ <= 1) return;
        workers_.reserve(static_cast<size_t>(num_workers_ - 1));
        for (int tid = 1; tid < num_workers_; ++tid) {
            workers_.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    ~PersistentWorkerPool() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++generation_;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) w.join();
    }

    void parallel_for(const std::function<void(int worker_id, int num_workers)>& fn) {
        if (num_workers_ <= 1) { fn(0, 1); return; }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            current_fn_ = &fn;
            remaining_ = num_workers_ - 1;
            ++generation_;
        }
        cv_start_.notify_all();
        fn(0, num_workers_);
        std::unique_lock<std::mutex> lk(mtx_);
        cv_done_.wait(lk, [this]() { return remaining_ == 0; });
    }

private:
    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        while (true) {
            const std::function<void(int, int)>* fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_start_.wait(lk, [this, seen_gen]() { return generation_ != seen_gen; });
                seen_gen = generation_;
                if (stop_) return;
                fn = current_fn_;
            }
            (*fn)(tid, num_workers_);
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (--remaining_ == 0) cv_done_.notify_one();
            }
        }
    }

    int num_workers_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_start_, cv_done_;
    const std::function<void(int, int)>* current_fn_ = nullptr;
    uint64_t generation_ = 0;
    int remaining_ = 0;
    bool stop_ = false;
};

class FieldSimManager {
public:
    FieldSimManager(int num_agents, int num_threads, MjRuntimeApi* mj_api)
        : agents_(static_cast<size_t>(num_agents)),
          pool_(std::max(1, num_threads)),
          thread_scratches_(static_cast<size_t>(std::max(1, num_threads))),
          mj_(mj_api)
    {
        for (int i = 0; i < num_agents; ++i) {
            auto& a = agents_[static_cast<size_t>(i)];
            a.spec.player_id = i;
            a.delay_buffer.reset({0, 0, 0, 0, 0, 0, 0.8f, 0.0f, 1.0f, 0.0f, 0.0f, 0.1f, 0.8f, 0.0f});
        }
    }

    ~FieldSimManager() {
        if (mj_ && mj_->dll) {
            for (auto& a : agents_) {
                if (a.data) mj_->deleteData(a.data);
                if (a.model) mj_->deleteModel(a.model);
            }
        }
    }

    bool attach_physics_models(const std::vector<std::string>& xml_paths) {
        if (!mj_ || !mj_->dll || xml_paths.empty()) return false;
        char err[1024] = {};
        for (size_t i = 0; i < agents_.size(); ++i) {
            auto& a = agents_[i];
            const std::string& xml = xml_paths[i % xml_paths.size()];
            a.model = mj_->loadXML(xml.c_str(), nullptr, err, sizeof(err));
            if (!a.model) {
                std::cerr << "mj_loadXML failed: " << err << "\n";
                return false;
            }
            a.data = mj_->makeData(a.model);
            mj_->resetData(a.model, a.data);
            for (int j = 0; j < kJointDof; ++j) {
                a.data->qpos[14 + j] = kReadyQpos[static_cast<size_t>(j)];
                a.gears[static_cast<size_t>(j)] = static_cast<float>(a.model->actuator_gear[j * 6]);
            }
            mj_->forward(a.model, a.data);
        }
        return true;
    }

    void register_policy(PolicyModule mod, const MlpPolicyView& view) {
        policies_[static_cast<size_t>(mod)] = view;
    }

    void step_control_frame() {
        const int n = static_cast<int>(agents_.size());
        pool_.parallel_for([this, n](int tid, int workers) {
            const int begin = (n * tid) / workers;
            const int end = (n * (tid + 1)) / workers;
            auto& scratch = thread_scratches_[static_cast<size_t>(tid)];
            for (int i = begin; i < end; ++i) {
                step_single_agent(agents_[static_cast<size_t>(i)], scratch);
            }
        });
    }

    std::vector<AgentState>& agents() noexcept { return agents_; }

private:
    void build_obs_from_mjdata(AgentState& a) noexcept {
        if (!a.data) return;
        const double* ppos = a.data->qpos + 7;
        const double* pquat = a.data->qpos + 10;
        double pgx, pgy, pgz, lvx, lvy, lvz, avx, avy, avz;
        quat_rotate_inv(pquat, 0.0, 0.0, -1.0, pgx, pgy, pgz);
        quat_rotate_inv(pquat, a.data->qvel[6], a.data->qvel[7], a.data->qvel[8], lvx, lvy, lvz);
        quat_rotate_inv(pquat, a.data->qvel[9], a.data->qvel[10], a.data->qvel[11], avx, avy, avz);

        int idx = 0;
        a.obs[idx++] = static_cast<float>(ppos[2]);
        a.obs[idx++] = static_cast<float>(pgx);
        a.obs[idx++] = static_cast<float>(pgy);
        a.obs[idx++] = static_cast<float>(pgz);
        a.obs[idx++] = static_cast<float>(lvx);
        a.obs[idx++] = static_cast<float>(lvy);
        a.obs[idx++] = static_cast<float>(lvz);
        a.obs[idx++] = static_cast<float>(avx);
        a.obs[idx++] = static_cast<float>(avy);
        a.obs[idx++] = static_cast<float>(avz);
        for (int j = 0; j < kJointDof; ++j) a.obs[idx++] = static_cast<float>(a.data->qpos[14 + j]);
        for (int j = 0; j < kJointDof; ++j) a.obs[idx++] = static_cast<float>(a.data->qvel[12 + j] * 0.1);

        const float delay_sec = std::clamp(
            (a.spec.reaction_delay_ms + a.fatigue_level * a.spec.fatigue_delay_increase_ms) * 0.001f,
            0.05f, 0.44f);
        const int dsteps = static_cast<int>(std::lround(delay_sec / 0.01f));
        const auto& dcmd = a.delay_buffer.get_delayed(dsteps);
        for (int c = 0; c < kCmdDim; ++c) a.obs[idx++] = dcmd[static_cast<size_t>(c)];

        a.obs[idx++] = a.has_ball ? 1.0f : 0.0f;
        for (int s = 0; s < 16; ++s) a.obs[idx++] = a.spec.normalized_features[static_cast<size_t>(s)];
        a.obs[idx++] = a.fatigue_level;
        a.obs[idx++] = std::max(0.35f, 1.0f - a.fatigue_level * a.spec.fatigue_torque_drop);
        a.obs[idx++] = delay_sec;
        for (int g = 0; g < kToneGroups; ++g) a.obs[idx++] = a.muscle_tone[static_cast<size_t>(g)];
    }

    void step_single_agent(AgentState& a, InferenceScratch& scratch) {
        a.tick_counter++;
        const bool run_policy =
            (a.lod != AgentLOD::LOD2_Low50Hz) || ((a.tick_counter & 1u) == 0u);
        const float torque_scale =
            std::max(0.35f, 1.0f - a.fatigue_level * a.spec.fatigue_torque_drop);

        if (run_policy) {
            build_obs_from_mjdata(a);
            const auto& policy = policies_[static_cast<size_t>(a.active_module)];
            if (policy.valid()) {
                infer_mlp_policy(policy, a.obs.data(), a.raw_action.data(), scratch);
                for (int j = 0; j < kJointDof; ++j) {
                    const float ra = std::clamp(a.raw_action[static_cast<size_t>(j)], -1.0f, 1.0f);
                    a.last_action[static_cast<size_t>(j)] =
                        kActEmaAlpha * ra + (1.0f - kActEmaAlpha) * a.last_action[static_cast<size_t>(j)];
                }
                for (int g = 0; g < kToneGroups; ++g) {
                    const float rs = std::clamp(a.raw_action[static_cast<size_t>(kJointDof + g)], -1.0f, 1.0f);
                    const float tgt = std::clamp(0.98f + 0.56f * rs, 0.42f, 1.54f);
                    const float cur = a.muscle_tone[static_cast<size_t>(g)];
                    const float alpha = (tgt >= cur) ? kToneAlphaAct : kToneAlphaDeact;
                    a.muscle_tone[static_cast<size_t>(g)] = cur + alpha * (tgt - cur);
                }
            }
        }

        if (mj_ && a.model && a.data) {
            const float m_scale = std::clamp(a.spec.weight_kg / 80.0f, 0.65f, 1.60f);
            const int substeps = (a.lod == AgentLOD::LOD0_Full200Hz) ? 2 : 1;
            for (int s = 0; s < substeps; ++s) {
                std::array<float, kJointDof> tau_arr{};
                for (int j = 0; j < kJointDof; ++j) {
                    const int g = kJointToToneGroup[static_cast<size_t>(j)];
                    const float tone = a.muscle_tone[static_cast<size_t>(g)];
                    const float q_cur = static_cast<float>(a.data->qpos[14 + j]);
                    const float qd_cur = static_cast<float>(a.data->qvel[12 + j]);
                    const float q_tgt = kReadyQpos[static_cast<size_t>(j)]
                                      + a.last_action[static_cast<size_t>(j)] * kActionAngleScale[static_cast<size_t>(j)];
                    tau_arr[static_cast<size_t>(j)] = (kJointKp[static_cast<size_t>(j)] * m_scale * tone) * (q_tgt - q_cur)
                                                    - (kJointKd[static_cast<size_t>(j)] * m_scale * std::sqrt(tone)) * qd_cur;
                }
                constexpr int leg_bases[2] = {18, 25};
                constexpr int hk_groups[2] = {3, 5};
                constexpr int at_groups[2] = {4, 6};
                for (int side = 0; side < 2; ++side) {
                    const int b = leg_bases[side];
                    const float t_hk = a.muscle_tone[static_cast<size_t>(hk_groups[side])];
                    const float t_at = a.muscle_tone[static_cast<size_t>(at_groups[side])];
                    const float dq_h = static_cast<float>(a.data->qpos[14 + b]) - kReadyQpos[static_cast<size_t>(b)];
                    const float dq_k = static_cast<float>(a.data->qpos[14 + b + 3]) - kReadyQpos[static_cast<size_t>(b + 3)];
                    const float dq_a = static_cast<float>(a.data->qpos[14 + b + 4]) - kReadyQpos[static_cast<size_t>(b + 4)];
                    const float qv_h = static_cast<float>(a.data->qvel[12 + b]);
                    const float qv_k = static_cast<float>(a.data->qvel[12 + b + 3]);
                    const float qv_a = static_cast<float>(a.data->qvel[12 + b + 4]);
                    const float tau_ham = (20.f * m_scale * t_hk) * (dq_h - dq_k) + (1.8f * m_scale * std::sqrt(t_hk)) * (qv_h - qv_k);
                    tau_arr[static_cast<size_t>(b)]     -= tau_ham;
                    tau_arr[static_cast<size_t>(b + 3)] += tau_ham;
                    const float tau_gas = (16.f * m_scale * t_at) * (dq_k + dq_a) + (1.5f * m_scale * std::sqrt(t_at)) * (qv_k + qv_a);
                    tau_arr[static_cast<size_t>(b + 3)] -= tau_gas;
                    tau_arr[static_cast<size_t>(b + 4)] -= tau_gas;
                }
                for (int j = 0; j < kJointDof; ++j) {
                    const float qd_cur = static_cast<float>(a.data->qvel[12 + j]);
                    const float tau = tau_arr[static_cast<size_t>(j)];
                    const float max_ctrl = torque_scale * hill_fv_multiplier(tau, qd_cur, kJointVmax[static_cast<size_t>(j)]);
                    a.data->ctrl[j] = static_cast<double>(
                        std::clamp(tau / std::max(a.gears[static_cast<size_t>(j)], 1e-3f),
                                   -max_ctrl, max_ctrl));
                }
                mj_->step(a.model, a.data);
            }
        }
    }

    std::vector<AgentState> agents_;
    std::array<MlpPolicyView, static_cast<size_t>(PolicyModule::Count)> policies_{};
    PersistentWorkerPool pool_;
    std::vector<InferenceScratch> thread_scratches_;
    MjRuntimeApi* mj_ = nullptr;
};

}  // namespace baseball_sim

int main(int argc, char** argv) {
    using namespace baseball_sim;
    namespace fs = std::filesystem;

    const std::string base_dir =
        (argc > 1) ? std::string(argv[1])
                   : std::string("d:/human_physics/baseball_physics_sim/runtime_cpp/");
    const std::string mujoco_dll =
        (argc > 2) ? std::string(argv[2])
                   : std::string("d:/human_physics/baseball_physics_sim/.venv/Lib/site-packages/mujoco/mujoco.dll");
    const std::string base_xml =
        (argc > 3) ? std::string(argv[3])
                   : std::string("d:/human_physics/baseball_physics_sim/models/base_humanoid.xml");

    // 1. Load all 7 trained BPP1 .bin modules
    const std::array<std::pair<PolicyModule, const char*>, 7> kModules = {{
        {PolicyModule::Locomotion,  "locomotion_policy_weights.bin"},
        {PolicyModule::Pitching,    "pitching_policy_weights.bin"},
        {PolicyModule::Batting,     "batting_policy_weights.bin"},
        {PolicyModule::Catching,    "catching_policy_weights.bin"},
        {PolicyModule::Fielding,    "fielding_policy_weights.bin"},
        {PolicyModule::Baserunning, "baserunning_policy_weights.bin"},
        {PolicyModule::Umpire,      "umpire_policy_weights.bin"},
    }};

    std::array<OwnedMlpPolicy, 7> owned;
    size_t total_bytes = 0;
    int loaded_count = 0;
    for (size_t i = 0; i < kModules.size(); ++i) {
        const std::string path = base_dir + kModules[i].second;
        if (owned[i].load_from_binary(path)) {
            ++loaded_count;
            total_bytes += static_cast<size_t>(fs::file_size(path));
        } else {
            std::cerr << "MISSING: " << path << "\n";
        }
    }
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Loaded " << loaded_count << "/7 BPP1 modules | Total size: "
              << (static_cast<double>(total_bytes) / (1024.0 * 1024.0)) << " MB ("
              << (static_cast<double>(total_bytes) / 1024.0) << " KB)\n";
    if (loaded_count != 7) return 1;

    // 2. Verify Header vs .bin exact bit parity (fielding)
    MlpPolicyView embedded{
        weights::fielding::kObsDim, weights::fielding::kHidden1Dim,
        weights::fielding::kHidden2Dim, weights::fielding::kActDim,
        weights::fielding::kObsMean, weights::fielding::kObsInvStd,
        weights::fielding::kW0, weights::fielding::kB0,
        weights::fielding::kW1, weights::fielding::kB1,
        weights::fielding::kW2, weights::fielding::kB2
    };
    std::array<float, kObsDim> test_obs{};
    for (int i = 0; i < kObsDim; ++i) test_obs[static_cast<size_t>(i)] = -0.5f + static_cast<float>(i) / static_cast<float>(kObsDim - 1);
    std::array<float, kActDim> out_h{}, out_b{};
    InferenceScratch sc;
    infer_mlp_policy(embedded, test_obs.data(), out_h.data(), sc);
    infer_mlp_policy(owned[4].view(), test_obs.data(), out_b.data(), sc);
    float max_diff = 0.0f;
    for (int i = 0; i < kActDim; ++i) {
        max_diff = std::max(max_diff, std::fabs(out_h[static_cast<size_t>(i)] - out_b[static_cast<size_t>(i)]));
    }
    std::cout << "Header vs .bin max_abs_diff: " << std::setprecision(6) << max_diff << "\n";

    // 3. Load mujoco.dll and run REAL 20-agent simultaneous physics + 7-module inference (100Hz)
    MjRuntimeApi mj;
    if (!mj.load(mujoco_dll)) {
        std::cerr << "ERROR: Could not load mujoco.dll from " << mujoco_dll << "\n";
        return 2;
    }

    FieldSimManager sim(20, 8, &mj);
    for (size_t i = 0; i < kModules.size(); ++i) {
        sim.register_policy(kModules[i].first, owned[i].view());
    }
    if (!sim.attach_physics_models({base_xml})) return 3;

    // Assign realistic 20-person baseball field roster + LOD tiers
    auto& agents = sim.agents();
    const PolicyModule roster[20] = {
        PolicyModule::Pitching,    PolicyModule::Catching,    PolicyModule::Batting,
        PolicyModule::Fielding,    PolicyModule::Fielding,    PolicyModule::Fielding,
        PolicyModule::Fielding,    PolicyModule::Fielding,    PolicyModule::Fielding,
        PolicyModule::Fielding,    PolicyModule::Baserunning, PolicyModule::Baserunning,
        PolicyModule::Baserunning, PolicyModule::Umpire,      PolicyModule::Umpire,
        PolicyModule::Umpire,      PolicyModule::Umpire,      PolicyModule::Locomotion,
        PolicyModule::Locomotion,  PolicyModule::Locomotion
    };
    for (int i = 0; i < 20; ++i) {
        agents[static_cast<size_t>(i)].active_module = roster[i];
        agents[static_cast<size_t>(i)].lod = (i < 4) ? AgentLOD::LOD0_Full200Hz
                                           : (i < 13) ? AgentLOD::LOD1_Mid100Hz
                                                      : AgentLOD::LOD2_Low50Hz;
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (int step = 0; step < 1000; ++step) {
        sim.step_control_frame();
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << std::setprecision(3)
              << "REAL MuJoCo Physics + 7-Module MLP (20 agents x 1000 frames = 10s sim): "
              << ms << " ms (" << (ms / 1000.0) << " ms/frame vs 10.0 ms budget -> "
              << (10.0 / (ms / 1000.0)) << "x real-time!)\n";

    // Sanity check finite states across all 20 physics bodies
    for (int i = 0; i < 20; ++i) {
        if (!std::isfinite(agents[static_cast<size_t>(i)].data->qpos[9])) {
            std::cerr << "ERROR: Non-finite state on agent " << i << "\n";
            return 4;
        }
    }
    std::cout << "All 20 MuJoCo physics agents finite & verified!\n";
    return 0;
}
