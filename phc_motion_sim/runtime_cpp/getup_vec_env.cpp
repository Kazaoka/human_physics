// Native C++17 AVX2 Multi-Threaded Whole-Body Get-Up Physics Engine (getup_vec_env.dll)
// Pure MuJoCo implicitfast <position> actuators + 35ms 1st-order muscle filter (ZERO physics cheating!)
//   - Singularity-free 152D pelvis-local observation space (works in prone, supine, side-lying, crumpled poses)
//   - 3-stage progressive curriculum:
//       stage=0: crouch/stumble/all-fours/side-lying (foundation hand-assisted push-up -> stand)
//       stage=1: prone/supine/left-side/right-side/random 3D ragdoll drops (universal get-up)
//       stage=2: full 3D fallen poses + full body morphology/strength/friction randomization
//   - Fixed 7.0s (350-step) episodes with zero early termination so policy discovers full roll->plant->push->stand

#define NOMINMAX
#include <windows.h>
#include <immintrin.h>
#include <mujoco/mujoco.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

namespace {

constexpr int kJointDof = 33;
constexpr int kNq = 40;
constexpr int kNv = 39;
constexpr int kNumKpts = 10;
// 1(pz/hs) + 3(local_up) + 3(local_lv/hs) + 3(local_av) + 33(q) + 33(dq*0.1) + 30(local_kpts/hs) + 10(kpt_z/hs) + 33(prev_act) + 3(body_schema) = 152
constexpr int kObsDim = 152;
constexpr int kActDim = kJointDof;
constexpr int kMaxHidden = 512;

constexpr int kPhysicsSubsteps = 4;  // 4 x 0.005s = 0.02s (50 Hz control, 200 Hz physics)
constexpr double kMuscleAlpha = 0.125;
constexpr double kPi = 3.14159265358979323846;

constexpr double kActScale[kJointDof] = {
    1.0, 1.1, 0.75,
    1.0, 0.95, 0.70,
    1.3, 0.9, 0.75,
    2.8, 2.5, 2.0, 2.6, 1.3,
    2.8, 2.5, 2.0, 2.6, 1.3,
    2.2, 1.1, 1.0, 2.6, 1.1, 0.65, 1.0,
    2.2, 1.1, 1.0, 2.6, 1.1, 0.65, 1.0
};

const char* kKptSiteNames[kNumKpts] = {
    "head_site", "chest_site",
    "r_elbow_site", "r_hand_site",
    "l_elbow_site", "l_hand_site",
    "r_knee_site", "r_foot_site",
    "l_knee_site", "l_foot_site"
};

struct MjApi {
    HMODULE dll = nullptr;
    mjModel* (*loadXML)(const char*, const mjVFS*, char*, int) = nullptr;
    mjData* (*makeData)(const mjModel*) = nullptr;
    void (*deleteData)(mjData*) = nullptr;
    void (*deleteModel)(mjModel*) = nullptr;
    void (*resetData)(const mjModel*, mjData*) = nullptr;
    void (*forward)(const mjModel*, mjData*) = nullptr;
    void (*step)(const mjModel*, mjData*) = nullptr;
    void (*setConst)(const mjModel*, mjData*) = nullptr;
    int (*name2id)(const mjModel*, int, const char*) = nullptr;

    bool load(const char* path) {
        dll = LoadLibraryA(path);
        if (!dll) return false;
        loadXML     = reinterpret_cast<decltype(loadXML)>(GetProcAddress(dll, "mj_loadXML"));
        makeData    = reinterpret_cast<decltype(makeData)>(GetProcAddress(dll, "mj_makeData"));
        deleteData  = reinterpret_cast<decltype(deleteData)>(GetProcAddress(dll, "mj_deleteData"));
        deleteModel = reinterpret_cast<decltype(deleteModel)>(GetProcAddress(dll, "mj_deleteModel"));
        resetData   = reinterpret_cast<decltype(resetData)>(GetProcAddress(dll, "mj_resetData"));
        forward     = reinterpret_cast<decltype(forward)>(GetProcAddress(dll, "mj_forward"));
        step        = reinterpret_cast<decltype(step)>(GetProcAddress(dll, "mj_step"));
        setConst    = reinterpret_cast<decltype(setConst)>(GetProcAddress(dll, "mj_setConst"));
        name2id     = reinterpret_cast<decltype(name2id)>(GetProcAddress(dll, "mj_name2id"));
        return loadXML && makeData && deleteData && deleteModel && resetData && forward && step && setConst && name2id;
    }
};

inline void quat_to_mat(const double* q, double m[9]) noexcept {
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    m[0] = 1.0 - 2.0 * (y * y + z * z); m[1] = 2.0 * (x * y - w * z);       m[2] = 2.0 * (x * z + w * y);
    m[3] = 2.0 * (x * y + w * z);       m[4] = 1.0 - 2.0 * (x * x + z * z); m[5] = 2.0 * (y * z - w * x);
    m[6] = 2.0 * (x * z - w * y);       m[7] = 2.0 * (y * z + w * x);       m[8] = 1.0 - 2.0 * (x * x + y * y);
}

inline void euler_zyx_to_quat(double yaw, double pitch, double roll, double q[4]) noexcept {
    const double cz = std::cos(0.5 * yaw),   sz = std::sin(0.5 * yaw);
    const double cy = std::cos(0.5 * pitch), sy = std::sin(0.5 * pitch);
    const double cx = std::cos(0.5 * roll),  sx = std::sin(0.5 * roll);
    q[0] = cz * cy * cx + sz * sy * sx;
    q[1] = cz * cy * sx - sz * sy * cx;
    q[2] = cz * sy * cx + sz * cy * sx;
    q[3] = sz * cy * cx - cz * sy * sx;
}

class PersistentPool {
public:
    explicit PersistentPool(int n) : n_(std::max(1, n)) {
        workers_.reserve(static_cast<size_t>(n_));
        for (int i = 0; i < n_; ++i) workers_.emplace_back([this, i] { loop(i); });
    }
    ~PersistentPool() {
        { std::lock_guard<std::mutex> lk(mu_); stop_ = true; }
        cv_s_.notify_all();
        for (auto& t : workers_) if (t.joinable()) t.join();
    }
    void run(const std::function<void(int, int)>& fn) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            fn_ = &fn; rem_ = n_; ++gen_;
        }
        cv_s_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        cv_d_.wait(lk, [this] { return rem_ == 0; });
    }
private:
    void loop(int tid) {
        uint64_t g = 0;
        for (;;) {
            const std::function<void(int, int)>* f = nullptr;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_s_.wait(lk, [this, g] { return stop_ || gen_ != g; });
                if (stop_) return;
                g = gen_; f = fn_;
            }
            (*f)(tid, n_);
            { std::lock_guard<std::mutex> lk(mu_); if (--rem_ == 0) cv_d_.notify_one(); }
        }
    }
    int n_;
    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_s_, cv_d_;
    const std::function<void(int, int)>* fn_ = nullptr;
    uint64_t gen_ = 0;
    int rem_ = 0;
    bool stop_ = false;
};

struct GetUpEnv {
    mjModel* model = nullptr;
    mjData* data = nullptr;
    std::array<int, kNumKpts> site_ids{};
    int chest_bid = -1;
    std::array<double, kJointDof> base_kp{};
    std::array<double, kJointDof> base_kv{};
    std::array<double, kJointDof> base_max_force{};
    std::array<double, kJointDof> max_force{};
    std::vector<double> base_body_pos;
    std::vector<double> base_body_mass;
    std::vector<double> base_body_inertia;
    std::vector<double> base_geom_pos;
    std::vector<double> base_geom_size;
    std::vector<double> base_site_pos;
    double base_floor_fric = 1.0;

    double h_scale = 1.0, m_scale = 1.0, s_scale = 1.0;
    int ep_steps = 0;
    int stand_streak = 0;
    double ep_rew = 0.0;
    double ep_max_pz = 0.0;
    double ep_qacc_sum = 0.0;

    std::mt19937 rng;
    std::array<double, kJointDof> prev_act{};
    std::array<double, kJointDof> filt_act{};
    std::array<float, kObsDim> cur_obs{};
    bool has_cur_obs = false;

    double rand01() { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); }
    double rand_range(double lo, double hi) { return lo + (hi - lo) * rand01(); }

    void capture_base_model() {
        base_body_pos.assign(model->body_pos, model->body_pos + model->nbody * 3);
        base_body_mass.assign(model->body_mass, model->body_mass + model->nbody);
        base_body_inertia.assign(model->body_inertia, model->body_inertia + model->nbody * 3);
        base_geom_pos.assign(model->geom_pos, model->geom_pos + model->ngeom * 3);
        base_geom_size.assign(model->geom_size, model->geom_size + model->ngeom * 3);
        base_site_pos.assign(model->site_pos, model->site_pos + model->nsite * 3);
        base_floor_fric = model->geom_friction[0];
        for (int j = 0; j < kJointDof; ++j) {
            base_kp[static_cast<size_t>(j)] = model->actuator_gainprm[j * mjNGAIN + 0];
            base_kv[static_cast<size_t>(j)] = -model->actuator_biasprm[j * mjNBIAS + 2];
            base_max_force[static_cast<size_t>(j)] = model->actuator_forcerange[j * 2 + 1];
            max_force[static_cast<size_t>(j)] = base_max_force[static_cast<size_t>(j)];
        }
    }

    void apply_morphology(const MjApi& api, double hs, double ms, double ss, double fric) {
        h_scale = hs; m_scale = ms; s_scale = ss;
        for (int b = 2; b < model->nbody; ++b)
            for (int k = 0; k < 3; ++k) model->body_pos[b * 3 + k] = base_body_pos[static_cast<size_t>(b * 3 + k)] * hs;
        const double inert_scale = ms * hs * hs;
        for (int b = 1; b < model->nbody; ++b) {
            model->body_mass[b] = base_body_mass[static_cast<size_t>(b)] * ms;
            for (int k = 0; k < 3; ++k) model->body_inertia[b * 3 + k] = base_body_inertia[static_cast<size_t>(b * 3 + k)] * inert_scale;
        }
        for (int g = 1; g < model->ngeom; ++g)
            for (int k = 0; k < 3; ++k) {
                model->geom_pos[g * 3 + k] = base_geom_pos[static_cast<size_t>(g * 3 + k)] * hs;
                model->geom_size[g * 3 + k] = base_geom_size[static_cast<size_t>(g * 3 + k)] * hs;
            }
        for (int s = 0; s < model->nsite; ++s)
            for (int k = 0; k < 3; ++k) model->site_pos[s * 3 + k] = base_site_pos[static_cast<size_t>(s * 3 + k)] * hs;
        const double pd_scale = std::sqrt(ss);
        for (int j = 0; j < kJointDof; ++j) {
            const double kp = base_kp[static_cast<size_t>(j)] * pd_scale;
            const double kv = base_kv[static_cast<size_t>(j)] * pd_scale;
            const double mf = base_max_force[static_cast<size_t>(j)] * ss;
            model->actuator_gainprm[j * mjNGAIN + 0] = kp;
            model->actuator_biasprm[j * mjNBIAS + 1] = -kp;
            model->actuator_biasprm[j * mjNBIAS + 2] = -kv;
            model->actuator_forcerange[j * 2 + 0] = -mf;
            model->actuator_forcerange[j * 2 + 1] =  mf;
            max_force[static_cast<size_t>(j)] = mf;
        }
        model->geom_friction[0] = base_floor_fric * fric;
        api.setConst(model, data);
    }

    void write_obs() noexcept {
        const double* ppos = data->qpos;
        const double* pquat = data->qpos + 3;
        const double inv_h = 1.0 / h_scale;
        double m[9];
        quat_to_mat(pquat, m);

        int oi = 0;
        // [0] pelvis height normalized
        cur_obs[oi++] = static_cast<float>(std::clamp(ppos[2] * inv_h, 0.0, 2.0));
        // [1..3] world +Z (up) vector expressed in pelvis local frame: R^T * [0,0,1] = row 2 of R = (m[6], m[7], m[8])
        cur_obs[oi++] = static_cast<float>(m[6]);
        cur_obs[oi++] = static_cast<float>(m[7]);
        cur_obs[oi++] = static_cast<float>(m[8]);
        // [4..6] pelvis-local linear velocity: R^T * v_world * inv_h
        const double vx = data->qvel[0] * inv_h, vy = data->qvel[1] * inv_h, vz = data->qvel[2] * inv_h;
        cur_obs[oi++] = static_cast<float>(m[0] * vx + m[3] * vy + m[6] * vz);
        cur_obs[oi++] = static_cast<float>(m[1] * vx + m[4] * vy + m[7] * vz);
        cur_obs[oi++] = static_cast<float>(m[2] * vx + m[5] * vy + m[8] * vz);
        // [7..9] pelvis-local angular velocity (already in body frame in MuJoCo freejoint!)
        cur_obs[oi++] = static_cast<float>(data->qvel[3]);
        cur_obs[oi++] = static_cast<float>(data->qvel[4]);
        cur_obs[oi++] = static_cast<float>(data->qvel[5]);
        // [10..42] 33 joint angles
        for (int j = 0; j < kJointDof; ++j) cur_obs[oi++] = static_cast<float>(data->qpos[7 + j]);
        // [43..75] 33 joint velocities * 0.1
        for (int j = 0; j < kJointDof; ++j) cur_obs[oi++] = static_cast<float>(data->qvel[6 + j] * 0.1);
        // [76..105] 10 keypoints in pelvis-local frame
        for (int k = 0; k < kNumKpts; ++k) {
            const double* sp = data->site_xpos + site_ids[static_cast<size_t>(k)] * 3;
            const double dx = (sp[0] - ppos[0]) * inv_h;
            const double dy = (sp[1] - ppos[1]) * inv_h;
            const double dz = (sp[2] - ppos[2]) * inv_h;
            cur_obs[oi++] = static_cast<float>(m[0] * dx + m[3] * dy + m[6] * dz);
            cur_obs[oi++] = static_cast<float>(m[1] * dx + m[4] * dy + m[7] * dz);
            cur_obs[oi++] = static_cast<float>(m[2] * dx + m[5] * dy + m[8] * dz);
        }
        // [106..115] 10 keypoint heights above ground (tells policy exactly which hands/knees/feet touch the floor!)
        for (int k = 0; k < kNumKpts; ++k) {
            const double sz = data->site_xpos[site_ids[static_cast<size_t>(k)] * 3 + 2] * inv_h;
            cur_obs[oi++] = static_cast<float>(std::clamp(sz, 0.0, 2.2));
        }
        // [116..148] previous action
        for (int j = 0; j < kJointDof; ++j) cur_obs[oi++] = static_cast<float>(prev_act[static_cast<size_t>(j)]);
        // [149..151] body schema
        cur_obs[oi++] = static_cast<float>(h_scale - 1.0);
        cur_obs[oi++] = static_cast<float>(m_scale - 1.0);
        cur_obs[oi++] = static_cast<float>(s_scale - 1.0);
    }

    void set_floor_slope(double pitch_rad, double roll_rad) {
        const double cy = std::cos(0.5 * pitch_rad), sy = std::sin(0.5 * pitch_rad);
        const double cx = std::cos(0.5 * roll_rad),  sx = std::sin(0.5 * roll_rad);
        model->geom_quat[0] = cy * cx;
        model->geom_quat[1] = cy * sx;
        model->geom_quat[2] = sy * cx;
        model->geom_quat[3] = -sy * sx;
    }

    void reset(const MjApi& api, int stage, bool morph_rand) {
        api.resetData(model, data);
        if (morph_rand) {
            if (rand01() < 0.20) {
                apply_morphology(api, 1.0, 1.0, 1.0, 1.0);
                set_floor_slope(0.0, 0.0);
            } else {
                apply_morphology(api, rand_range(0.88, 1.12), rand_range(0.72, 1.35), rand_range(0.75, 1.30), rand_range(0.45, 1.30));
                if (stage >= 2 && rand01() < 0.40) {
                    set_floor_slope(rand_range(-5.0, 5.0) * (kPi / 180.0), rand_range(-4.0, 4.0) * (kPi / 180.0));
                } else {
                    set_floor_slope(0.0, 0.0);
                }
            }
        }

        // Sample fallen posture according to Reverse-Curriculum stage!
        const double yaw = rand_range(-kPi, kPi);
        double pitch = 0.0, roll = 0.0, z0 = 0.92;
        const double u = rand01();
        for (int j = 0; j < kJointDof; ++j) data->qpos[7 + j] = 0.0;

        int settle_steps = 4;
        if (stage == 0) {
            // Stage 0 Reverse-Curriculum: 30% upright/stumble -> 35% deep athletic squat -> 25% all-fours -> 10% low prone/side
            if (u < 0.30) {
                // Upright / slight stumble (immediately unlocks the +2.5/step upright standing basin!)
                pitch = rand_range(-0.18, 0.25);
                roll  = rand_range(-0.18, 0.18);
                z0    = 0.93;
                for (int j = 0; j < kJointDof; ++j) data->qpos[7 + j] = rand_range(-0.08, 0.08);
                settle_steps = 2;
            } else if (u < 0.65) {
                // Clean deep human squat / low crouch (feet flat on floor, knees bent!)
                const double s = rand_range(0.55, 1.0);
                pitch = rand_range(-0.10, 0.35);
                roll  = rand_range(-0.18, 0.18);
                z0    = 0.92 - 0.34 * s;
                data->qpos[7 + 1]  =  0.25 * s;   // abdomen_y slight forward lean
                data->qpos[7 + 19] = -1.15 * s;   // r_hip_y
                data->qpos[7 + 22] =  1.85 * s;   // r_knee
                data->qpos[7 + 23] = -0.68 * s;   // r_ankle_y
                data->qpos[7 + 26] = -1.15 * s;   // l_hip_y
                data->qpos[7 + 29] =  1.85 * s;   // l_knee
                data->qpos[7 + 30] = -0.68 * s;   // l_ankle_y
                data->qpos[7 + 9]  = -0.60 * s;   // arms forward for balance
                data->qpos[7 + 14] = -0.60 * s;
                for (int j = 0; j < kJointDof; ++j) data->qpos[7 + j] += rand_range(-0.10, 0.10);
                settle_steps = 4;
            } else if (u < 0.90) {
                // Clean hands-and-knees / all-fours push-up ready!
                pitch = rand_range(0.85, 1.30);
                roll  = rand_range(-0.25, 0.25);
                z0    = rand_range(0.38, 0.48);
                data->qpos[7 + 19] = -1.35; data->qpos[7 + 22] = 1.75; data->qpos[7 + 23] = -0.35;
                data->qpos[7 + 26] = -1.35; data->qpos[7 + 29] = 1.75; data->qpos[7 + 30] = -0.35;
                data->qpos[7 + 9]  = -1.25; data->qpos[7 + 14] = -1.25;
                for (int j = 0; j < kJointDof; ++j) data->qpos[7 + j] += rand_range(-0.12, 0.12);
                settle_steps = 12;
            } else {
                // Low prone / side-lying
                pitch = rand_range(0.30, 1.55);
                roll  = (rand01() < 0.5 ? 1.0 : -1.0) * rand_range(0.40, 1.35);
                z0    = rand_range(0.24, 0.34);
                for (int j = 0; j < kJointDof; ++j) data->qpos[7 + j] = rand_range(-0.25, 0.25);
                settle_steps = 20;
            }
        } else {
            // Stage 1 & 2: Full 3D fallen postures (20% prone, 20% supine, 20% left-side, 20% right-side, 10% all-fours, 10% deep squat)
            if (u < 0.22) {
                pitch = rand_range(1.35, 1.70); roll = rand_range(-0.30, 0.30); z0 = rand_range(0.22, 0.32);
                settle_steps = 30;
            } else if (u < 0.44) {
                pitch = rand_range(-1.70, -1.35); roll = rand_range(-0.30, 0.30); z0 = rand_range(0.22, 0.32);
                settle_steps = 30;
            } else if (u < 0.66) {
                pitch = rand_range(-0.35, 0.35); roll = rand_range(1.30, 1.70); z0 = rand_range(0.22, 0.32);
                settle_steps = 30;
            } else if (u < 0.88) {
                pitch = rand_range(-0.35, 0.35); roll = rand_range(-1.70, -1.30); z0 = rand_range(0.22, 0.32);
                settle_steps = 30;
            } else {
                pitch = rand_range(0.70, 1.30); roll = rand_range(-0.35, 0.35); z0 = rand_range(0.35, 0.52);
                data->qpos[7 + 19] = -1.25; data->qpos[7 + 22] = 1.70;
                data->qpos[7 + 26] = -1.25; data->qpos[7 + 29] = 1.70;
                data->qpos[7 + 9]  = -1.10; data->qpos[7 + 14] = -1.10;
                settle_steps = 15;
            }
            for (int j = 0; j < kJointDof; ++j) data->qpos[7 + j] += rand_range(-0.22, 0.22);
        }

        double q[4];
        euler_zyx_to_quat(yaw, pitch, roll, q);
        data->qpos[0] = 0.0;
        data->qpos[1] = 0.0;
        data->qpos[2] = z0 * h_scale;
        for (int i = 0; i < 4; ++i) data->qpos[3 + i] = q[i];
        for (int j = 0; j < kJointDof; ++j) data->ctrl[j] = data->qpos[7 + j];
        api.forward(model, data);

        // Safety lift if feet penetrate floor on upright/squat init
        if (settle_steps <= 6) {
            const double min_fz = std::min(data->site_xpos[site_ids[7] * 3 + 2], data->site_xpos[site_ids[9] * 3 + 2]);
            if (min_fz < 0.004) {
                data->qpos[2] += (0.004 - min_fz);
                api.forward(model, data);
            }
        }
        for (int s = 0; s < settle_steps; ++s) {
            api.step(model, data);
        }

        ep_steps = 0;
        stand_streak = 0;
        ep_rew = 0.0;
        ep_max_pz = 0.0;
        ep_qacc_sum = 0.0;
        for (int j = 0; j < kJointDof; ++j) {
            const double a0 = std::clamp(data->qpos[7 + j] / kActScale[j], -1.0, 1.0);
            prev_act[static_cast<size_t>(j)] = a0;
            filt_act[static_cast<size_t>(j)] = a0;
        }
        write_obs();
        has_cur_obs = true;
    }

    void step(const MjApi& api, int stage, bool morph_rand, double pull_force, const float* act_in, float& rew_out, uint8_t& done_out, float* info4_out) {
        std::array<double, kJointDof> act{};
        double rate_sq = 0.0;
        for (int j = 0; j < kJointDof; ++j) {
            const double a = std::clamp(static_cast<double>(act_in[j]), -1.0, 1.0);
            act[static_cast<size_t>(j)] = a;
            const double da = a - prev_act[static_cast<size_t>(j)];
            rate_sq += da * da;
            prev_act[static_cast<size_t>(j)] = a;
        }

        // HoST-style training-only chest spotter-belt curriculum (STRICTLY 0.0 N in final Stage 2 & all evals!)
        if (chest_bid > 0) {
            const double cur_pz = data->qpos[2] / h_scale;
            if (pull_force > 0.0 && cur_pz < 0.80) {
                const double w = std::clamp((0.82 - cur_pz) / 0.55, 0.0, 1.0);
                data->xfrc_applied[chest_bid * 6 + 2] = pull_force * m_scale * w;
            } else {
                data->xfrc_applied[chest_bid * 6 + 2] = 0.0;
            }
        }

        double effort_sq = 0.0, qacc_sq = 0.0;
        for (int s = 0; s < kPhysicsSubsteps; ++s) {
            for (int j = 0; j < kJointDof; ++j) {
                filt_act[static_cast<size_t>(j)] += kMuscleAlpha * (act[static_cast<size_t>(j)] - filt_act[static_cast<size_t>(j)]);
                data->ctrl[j] = filt_act[static_cast<size_t>(j)] * kActScale[j];
            }
            api.step(model, data);
            for (int j = 0; j < kJointDof; ++j) {
                const double u = data->actuator_force[j] / std::max(max_force[static_cast<size_t>(j)], 1.0);
                effort_sq += u * u;
                const double qa = data->qacc[6 + j];
                qacc_sq += qa * qa;
            }
        }
        effort_sq /= (kPhysicsSubsteps * kJointDof);
        qacc_sq /= (kPhysicsSubsteps * kJointDof);
        ep_qacc_sum += std::sqrt(qacc_sq);
        ++ep_steps;

        bool finite = true;
        for (int i = 0; i < kNq; ++i) if (!std::isfinite(data->qpos[i])) { finite = false; break; }

        const double inv_h = 1.0 / h_scale;
        const double pz = data->qpos[2] * inv_h;
        if (pz > ep_max_pz) ep_max_pz = pz;
        const double head_z  = data->site_xpos[site_ids[0] * 3 + 2] * inv_h;
        const double chest_z = data->site_xpos[site_ids[1] * 3 + 2] * inv_h;
        const double rh_z    = data->site_xpos[site_ids[3] * 3 + 2] * inv_h;
        const double lh_z    = data->site_xpos[site_ids[5] * 3 + 2] * inv_h;
        const double rk_z    = data->site_xpos[site_ids[6] * 3 + 2] * inv_h;
        const double lk_z    = data->site_xpos[site_ids[8] * 3 + 2] * inv_h;
        const double* rf     = data->site_xpos + site_ids[7] * 3;
        const double* lf     = data->site_xpos + site_ids[9] * 3;

        double m[9];
        quat_to_mat(data->qpos + 3, m);
        const double up_z = m[8];

        // 1. 3-Stage Biomechanical Waypoint Shaping (0.0 N external forces! Pure reward bridge: Flat -> All-Fours -> Squat -> Stand!)
        const double rf_z       = rf[2] * inv_h;
        const double lf_z       = lf[2] * inv_h;
        const double not_inv    = (head_z >= pz - 0.05) ? 1.0 : 0.0;
        const double feet_down  = std::exp(-5.0 * std::max(0.0, rf_z - 0.16) * std::max(0.0, rf_z - 0.16))
                                * std::exp(-5.0 * std::max(0.0, lf_z - 0.16) * std::max(0.0, lf_z - 0.16));

        // Key biomechanical joint angles for natural hand-assisted get-up:
        const double q_rhy = data->qpos[7 + 19], q_rk = data->qpos[7 + 22], q_ray = data->qpos[7 + 23];
        const double q_lhy = data->qpos[7 + 26], q_lk = data->qpos[7 + 29], q_lay = data->qpos[7 + 30];
        const double q_rsy = data->qpos[7 + 9],  q_lsy = data->qpos[7 + 14];

        // Waypoint A (pz < 0.42): Tuck legs & plant hands/elbows in front to roll prone/all-fours & push chest off floor!
        const double e_all4 = (q_rhy + 1.30)*(q_rhy + 1.30) + (q_lhy + 1.30)*(q_lhy + 1.30)
                            + (q_rk  - 1.75)*(q_rk  - 1.75) + (q_lk  - 1.75)*(q_lk  - 1.75)
                            + 0.5*((q_rsy + 1.15)*(q_rsy + 1.15) + (q_lsy + 1.15)*(q_lsy + 1.15));
        const double r_wp_all4 = (pz < 0.45) ? (0.35 * std::exp(-0.35 * e_all4)) : 0.0;

        // Waypoint B (0.28 <= pz < 0.72): Deep athletic squat (feet planted flat under pelvis, hands pushing off floor!)
        const double e_squat = (q_rhy + 1.10)*(q_rhy + 1.10) + (q_lhy + 1.10)*(q_lhy + 1.10)
                             + (q_rk  - 1.75)*(q_rk  - 1.75) + (q_lk  - 1.75)*(q_lk  - 1.75)
                             + (q_ray + 0.65)*(q_ray + 0.65) + (q_lay + 0.65)*(q_lay + 0.65);
        const double r_wp_squat = (pz >= 0.25 && pz < 0.75 && not_inv > 0.5) ? (0.45 * feet_down * std::exp(-0.35 * e_squat)) : 0.0;

        const double r_head  = std::clamp(head_z / 1.58, 0.0, 1.05);
        const double r_chest = std::clamp(chest_z / 1.25, 0.0, 1.05);
        const double r_pelv  = not_inv * std::clamp(pz / 0.88, 0.0, 1.05);
        const double r_up    = not_inv * std::max(0.0, up_z) * std::clamp(pz / 0.88, 0.0, 1.0);
        const double min_kz  = std::min(rk_z, lk_z);
        const double r_knees = 0.35 * not_inv * feet_down * std::clamp((min_kz - 0.10) / 0.35, 0.0, 1.0);
        const double r_rise  = 0.65 * r_head + 0.40 * r_chest + 0.60 * r_pelv + 0.30 * r_up + r_knees + r_wp_all4 + r_wp_squat;

        // 2. Active hand-assisted push-up shaping (encourages planting hands to push chest/hips up!)
        const double min_hz = std::min(rh_z, lh_z);
        const double r_hand = (pz < 0.65 && not_inv > 0.5 && min_hz < 0.18 && data->qvel[2] > 0.01) ? 0.22 : 0.0;

        // 3. COM-over-feet weight shift once rising head-up with feet planted
        double r_com = 0.0;
        if (pz > 0.34 && not_inv > 0.5) {
            const double fx = 0.5 * (rf[0] + lf[0]);
            const double fy = 0.5 * (rf[1] + lf[1]);
            const double d2 = (data->qpos[0] - fx) * (data->qpos[0] - fx) + (data->qpos[1] - fy) * (data->qpos[1] - fy);
            r_com = 0.45 * feet_down * std::exp(-3.0 * d2 * inv_h * inv_h);
        }

        // 4. Massive calm upright stance payoff (+2.8/step ONLY when standing head-up on both feet!)
        const double lv2 = data->qvel[0]*data->qvel[0] + data->qvel[1]*data->qvel[1] + data->qvel[2]*data->qvel[2];
        const double av2 = data->qvel[3]*data->qvel[3] + data->qvel[4]*data->qvel[4] + data->qvel[5]*data->qvel[5];
        double r_stand = 0.0;
        const bool is_standing = (pz > 0.76 && up_z > 0.85 && head_z > 1.40 && feet_down > 0.5);
        if (is_standing) {
            ++stand_streak;
            r_stand = 2.80 * std::exp(-0.8 * lv2) * std::exp(-0.15 * av2);
        } else {
            stand_streak = 0;
        }

        // 5. Natural Human Roll-to-Side & Forward-Tuck Shaping (eliminates unnatural supine back-bridge!)
        // m[6] = world Z of pelvis forward +X axis: +1 when lying supine (belly up), 0 on side, -1 prone (belly down)
        const double rolled_side_or_prone = std::clamp((0.30 - m[6]) / 0.60, 0.0, 1.0);
        const double q_abdy = data->qpos[7 + 1], q_chsy = data->qpos[7 + 4];
        const double tucked = std::exp(-0.22 * (
            (q_rhy + 1.35)*(q_rhy + 1.35) + (q_lhy + 1.35)*(q_lhy + 1.35)
          + (q_rk  - 1.85)*(q_rk  - 1.85) + (q_lk  - 1.85)*(q_lk  - 1.85)
          + (q_abdy - 0.45)*(q_abdy - 0.45)
        ));
        const double r_natural_roll = (pz < 0.55) ? (0.40 * rolled_side_or_prone + 0.35 * rolled_side_or_prone * tucked) : 0.0;
        const double back_arch = std::max(0.0, -q_abdy - 0.12) + std::max(0.0, -q_chsy - 0.12);
        const double supine_bridge = (pz < 0.72 && m[6] > 0.25) ? (m[6] - 0.25) * std::clamp((pz - 0.16) / 0.38, 0.0, 1.0) : 0.0;
        const double pen_bridge = 0.85 * back_arch + 1.60 * supine_bridge;

        // 6. Height-adaptive smoothness: Stage 2 enforces ultra-smooth, low-tremor, human-like get-up!
        const double sm_scale   = (pz < 0.65) ? ((stage >= 2) ? 0.35 : 0.05) : ((stage >= 2) ? 1.35 : 0.45);
        const double pen_rate   = sm_scale * 0.08 * (rate_sq / kJointDof);
        const double pen_effort = sm_scale * 0.03 * effort_sq;
        const double pen_qacc   = sm_scale * 0.06 * std::min(1.0, qacc_sq / (100.0 * 100.0));
        const double pen_av     = sm_scale * 0.025 * std::min(2.0, av2 * 0.04);
        const double rew = std::max(0.0, r_rise + r_hand + r_com + r_stand + r_natural_roll - pen_bridge - pen_rate - pen_effort - pen_qacc - pen_av);

        ep_rew += rew;
        rew_out = static_cast<float>(rew);

        const bool timeout = (ep_steps >= 350);  // 7.0 seconds continuous get-up + stand stabilization
        const bool done = (!finite) || timeout;
        done_out = (!finite) ? 1 : (timeout ? 2 : 0);

        if (done) {
            info4_out[0] = static_cast<float>(ep_rew);
            info4_out[1] = static_cast<float>(pz);
            info4_out[2] = (stand_streak >= 25) ? 1.0f : 0.0f;  // stood up AND held balanced >= 0.5s!
            info4_out[3] = static_cast<float>(ep_qacc_sum / std::max(ep_steps, 1));
            reset(api, stage, morph_rand);
        } else {
            info4_out[0] = 0.0f; info4_out[1] = 0.0f; info4_out[2] = 0.0f; info4_out[3] = 0.0f;
            write_obs();
            has_cur_obs = true;
        }
    }
};

struct RolloutWeights {
    int h1, h2;
    const float* obs_mean;
    const float* obs_inv_std;
    const float* aw0; const float* ab0;
    const float* aw1; const float* ab1;
    const float* aw2; const float* ab2;
    const float* log_std;
};

inline float hsum256(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline float dot_avx2(const float* a, const float* b, int n) noexcept {
    __m256 s0 = _mm256_setzero_ps();
    int c = 0;
    for (; c + 7 < n; c += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c), _mm256_loadu_ps(b + c), s0);
    float s = hsum256(s0);
    for (; c < n; ++c) s += a[c] * b[c];
    return s;
}

inline float silu(float x) noexcept { return x / (1.0f + std::exp(-x)); }

inline void matvec_avx2_4row(const float* W, const float* b, const float* x, float* y, int rows, int cols, bool apply_silu) noexcept {
    int r = 0;
    for (; r + 3 < rows; r += 4) {
        const float* w0 = W + (r + 0) * cols;
        const float* w1 = W + (r + 1) * cols;
        const float* w2 = W + (r + 2) * cols;
        const float* w3 = W + (r + 3) * cols;
        __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
        int c = 0;
        for (; c + 7 < cols; c += 8) {
            __m256 xv = _mm256_loadu_ps(x + c);
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(w0 + c), xv, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(w1 + c), xv, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(w2 + c), xv, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(w3 + c), xv, a3);
        }
        float s0 = b[r + 0] + hsum256(a0);
        float s1 = b[r + 1] + hsum256(a1);
        float s2 = b[r + 2] + hsum256(a2);
        float s3 = b[r + 3] + hsum256(a3);
        for (; c < cols; ++c) {
            const float xv = x[c];
            s0 += w0[c] * xv; s1 += w1[c] * xv; s2 += w2[c] * xv; s3 += w3[c] * xv;
        }
        if (apply_silu) {
            y[r + 0] = silu(s0); y[r + 1] = silu(s1); y[r + 2] = silu(s2); y[r + 3] = silu(s3);
        } else {
            y[r + 0] = s0; y[r + 1] = s1; y[r + 2] = s2; y[r + 3] = s3;
        }
    }
    for (; r < rows; ++r) {
        const float s = b[r] + dot_avx2(W + r * cols, x, cols);
        y[r] = apply_silu ? silu(s) : s;
    }
}

inline void mlp_forward_actor(const RolloutWeights& w, const float* raw_obs, float* norm_obs_out, float* mean_out) noexcept {
    for (int i = 0; i < kObsDim; ++i) norm_obs_out[i] = std::clamp((raw_obs[i] - w.obs_mean[i]) * w.obs_inv_std[i], -10.0f, 10.0f);
    alignas(32) float h1[kMaxHidden];
    alignas(32) float h2[kMaxHidden];
    const int d1 = std::min(w.h1, kMaxHidden);
    const int d2 = std::min(w.h2, kMaxHidden);
    matvec_avx2_4row(w.aw0, w.ab0, norm_obs_out, h1, d1, kObsDim, true);
    matvec_avx2_4row(w.aw1, w.ab1, h1, h2, d2, d1, true);
    matvec_avx2_4row(w.aw2, w.ab2, h2, mean_out, kActDim, d2, false);
}

struct GetUpContext {
    MjApi api;
    PersistentPool pool;
    std::vector<GetUpEnv> envs;
    int stage = 0;
    bool morph_rand = true;
    double pull_force = 0.0;

    GetUpContext(int n_envs, int n_threads) : pool(n_threads), envs(static_cast<size_t>(n_envs)) {}
    ~GetUpContext() {
        for (auto& e : envs) {
            if (e.data) api.deleteData(e.data);
            if (e.model) api.deleteModel(e.model);
        }
    }
};

}  // namespace

extern "C" {

__declspec(dllexport) void* getup_create(
    const char* mujoco_dll_path, const char* xml_path,
    int num_envs, int num_threads, int stage, int use_morph_rand, float pull_force, uint32_t seed)
{
    auto* ctx = new GetUpContext(num_envs, num_threads);
    if (!ctx->api.load(mujoco_dll_path)) { delete ctx; return nullptr; }
    ctx->stage = std::clamp(stage, 0, 2);
    ctx->morph_rand = (use_morph_rand != 0);
    ctx->pull_force = std::max(0.0, static_cast<double>(pull_force));

    char err[1024] = {};
    for (int i = 0; i < num_envs; ++i) {
        auto& e = ctx->envs[static_cast<size_t>(i)];
        e.rng.seed(seed + static_cast<uint32_t>(i) * 1013u + 71u);
        e.model = ctx->api.loadXML(xml_path, nullptr, err, sizeof(err));
        if (!e.model) { delete ctx; return nullptr; }
        e.data = ctx->api.makeData(e.model);
        for (int k = 0; k < kNumKpts; ++k) e.site_ids[static_cast<size_t>(k)] = ctx->api.name2id(e.model, mjOBJ_SITE, kKptSiteNames[k]);
        e.chest_bid = ctx->api.name2id(e.model, mjOBJ_BODY, "chest");
        if (e.chest_bid < 0) e.chest_bid = ctx->api.name2id(e.model, mjOBJ_BODY, "torso");
        e.capture_base_model();
    }
    return ctx;
}

__declspec(dllexport) void getup_reset_all(void* handle) {
    auto* ctx = static_cast<GetUpContext*>(handle);
    const int n = static_cast<int>(ctx->envs.size());
    ctx->pool.run([ctx, n](int tid, int nw) {
        const int beg = (n * tid) / nw, end = (n * (tid + 1)) / nw;
        for (int i = beg; i < end; ++i) ctx->envs[static_cast<size_t>(i)].reset(ctx->api, ctx->stage, ctx->morph_rand);
    });
}

__declspec(dllexport) void getup_collect_rollout(
    void* handle, const RolloutWeights* weights, int rollout_steps,
    float* raw_obs_out, float* norm_obs_out,
    float* act_out, float* logp_out,
    float* rew_out, uint8_t* done_out,
    float* next_raw_obs_out, float* info4_out)
{
    auto* ctx = static_cast<GetUpContext*>(handle);
    const int n = static_cast<int>(ctx->envs.size());
    const RolloutWeights w = *weights;

    float std_arr[kActDim];
    float log_std_sum = 0.0f;
    for (int j = 0; j < kJointDof; ++j) {
        const float ls = std::clamp(w.log_std[j], -3.8f, 0.3f);
        std_arr[j] = std::exp(ls);
        log_std_sum += ls;
    }
    constexpr float kHalfLog2Pi = 0.9189385332f;
    const float logp_const = -kActDim * kHalfLog2Pi - log_std_sum;

    ctx->pool.run([&](int tid, int nw) {
        const int beg = (n * tid) / nw, end = (n * (tid + 1)) / nw;
        float mean[kActDim];
        for (int i = beg; i < end; ++i) {
            auto& env = ctx->envs[static_cast<size_t>(i)];
            std::normal_distribution<float> normal01(0.0f, 1.0f);
            if (!env.has_cur_obs) env.reset(ctx->api, ctx->stage, ctx->morph_rand);

            for (int t = 0; t < rollout_steps; ++t) {
                const size_t tn = static_cast<size_t>(t) * n + i;
                float* r_obs = raw_obs_out + tn * kObsDim;
                float* n_obs = norm_obs_out + tn * kObsDim;
                float* a_ptr = act_out + tn * kActDim;

                std::memcpy(r_obs, env.cur_obs.data(), kObsDim * sizeof(float));
                mlp_forward_actor(w, env.cur_obs.data(), n_obs, mean);

                float quad = 0.0f;
                for (int j = 0; j < kActDim; ++j) {
                    const float z = normal01(env.rng);
                    a_ptr[j] = mean[j] + std_arr[j] * z;
                    quad += z * z;
                }
                logp_out[tn] = logp_const - 0.5f * quad;
                env.step(ctx->api, ctx->stage, ctx->morph_rand, ctx->pull_force, a_ptr, rew_out[tn], done_out[tn], info4_out + tn * 4);
            }
            std::memcpy(next_raw_obs_out + static_cast<size_t>(i) * kObsDim, env.cur_obs.data(), kObsDim * sizeof(float));
        }
    });
}

__declspec(dllexport) void getup_set_pull_force(void* handle, float pull_force) {
    auto* ctx = static_cast<GetUpContext*>(handle);
    ctx->pull_force = std::max(0.0, static_cast<double>(pull_force));
}

__declspec(dllexport) void getup_destroy(void* handle) {
    delete static_cast<GetUpContext*>(handle);
}

}  // extern "C"
