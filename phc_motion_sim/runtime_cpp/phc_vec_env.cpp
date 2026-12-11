// Native C++17 AVX2 Multi-Threaded DeepMimic / PHC Physics Engine (phc_vec_env.dll)
// Zero physics cheating: pure MuJoCo freejoint + 33-DOF physiological torque actuators.
// Features:
//   - Binary PHC1 reference clip library loaded directly into C++ memory
//   - Reference State Initialization (RSI) + Early Termination (ET)
//   - Heading-invariant proprioception + 3-horizon future reference targets (+0.02s, +0.08s, +0.20s)
//   - Exact 10-keypoint 3D FK tracking reward + pose/vel/root trajectory rewards
//   - Asymmetric Actor-Critic (36D privileged state for GPU Critic)
//   - 16-thread persistent pool + AVX2 FMA fused Actor rollout (supports up to 512x512 hidden)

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
#include <fstream>
#include <functional>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kJointDof = 33;
constexpr int kNq = 40;         // 7 root + 33 joints
constexpr int kNv = 39;         // 6 root + 33 joints
constexpr int kNumKpts = 10;    // head, chest, r/l elbow, r/l hand, r/l knee, r/l foot
constexpr int kKptDim = kNumKpts * 3;  // 30
constexpr int kNumHorizons = 3;
constexpr int kHorizonSteps[kNumHorizons] = {1, 4, 10};  // +0.02s, +0.08s, +0.20s @ 50Hz
constexpr int kHorizonFeat = 3 + 6 + kJointDof + 12;     // 54 per horizon
// Obs: 1(pz) + 6(rot6d) + 3(lv) + 3(av) + 33(q) + 33(dq) + 30(kpts) + 3*54(targets) + 33(prev_act) + 3(body_schema) = 307
constexpr int kObsDim = 109 + kNumHorizons * kHorizonFeat + kJointDof + 3;
constexpr int kPrivDim = 36;
constexpr int kActDim = kJointDof;
constexpr int kMaxHidden = 1024;

constexpr int kPhysicsSubsteps = 4;  // 4 x 0.005s = 0.02s (50 Hz control, 200 Hz physics)
constexpr double kControlDt = 0.02;
// Physiological 1st-order muscle activation low-pass filter @ 200 Hz (tau_m = 35 ms -> alpha = 0.005 / 0.040 = 0.125)
constexpr double kMuscleAlpha = 0.125;

// Crisp Stable-PD gains (1.6x responsiveness for fast sprints, baseball pitches, and dance turns)
constexpr double kJointKp[kJointDof] = {
    280, 340, 280,  // abdomen z, y, x
    240, 280, 240,  // chest z, y, x
     70,  70,  55,  // neck z, y, x
    150, 150, 120, 120,  45,  // r_arm
    150, 150, 120, 120,  45,  // l_arm
    400, 300, 210, 360, 250, 120, 50,  // r_leg
    400, 300, 210, 360, 250, 120, 50   // l_leg
};

constexpr double kJointKd[kJointDof] = {
    24, 30, 24,
    20, 24, 20,
     6,  6,  5,
    12, 12, 10, 10,  4.0,
    12, 12, 10, 10,  4.0,
    34, 26, 18, 30, 22, 11,  4.5,
    34, 26, 18, 30, 22, 11,  4.5
};

// Action angle range (rad) around neutral 0 (covers full anatomical ROM cleanly)
constexpr double kActScale[kJointDof] = {
    1.0, 1.1, 0.75,
    1.0, 0.95, 0.70,
    1.3, 0.9, 0.75,
    2.8, 2.5, 2.0, 2.6, 1.3,
    2.8, 2.5, 2.0, 2.6, 1.3,
    2.2, 1.1, 1.0, 2.6, 1.1, 0.65, 1.0,
    2.2, 1.1, 1.0, 2.6, 1.1, 0.65, 1.0
};

// Pose tracking weights per joint (emphasize spine/pelvis rotation, hips, knees, shoulders)
constexpr double kPoseW[kJointDof] = {
    1.4, 1.4, 1.2,  // abdomen
    1.3, 1.3, 1.1,  // chest
    0.8, 0.8, 0.7,  // neck
    1.1, 1.1, 0.9, 1.0, 0.4,  // r_arm
    1.1, 1.1, 0.9, 1.0, 0.4,  // l_arm
    1.5, 1.3, 1.2, 1.4, 1.1, 0.8, 0.5,  // r_leg
    1.5, 1.3, 1.2, 1.4, 1.1, 0.8, 0.5   // l_leg
};

const char* kKptSiteNames[kNumKpts] = {
    "head_site", "chest_site",
    "r_elbow_site", "r_hand_site",
    "l_elbow_site", "l_hand_site",
    "r_knee_site", "r_foot_site",
    "l_knee_site", "l_foot_site"
};
// 4 end-effector indices inside kKptSiteNames: r_hand(3), l_hand(5), r_foot(7), l_foot(9)
constexpr int kEeIdx[4] = {3, 5, 7, 9};

struct MjApi {
    HMODULE dll = nullptr;
    mjModel* (*loadXML)(const char*, const mjVFS*, char*, int) = nullptr;
    mjData* (*makeData)(const mjModel*) = nullptr;
    void (*deleteData)(mjData*) = nullptr;
    void (*deleteModel)(mjModel*) = nullptr;
    void (*resetData)(const mjModel*, mjData*) = nullptr;
    void (*forward)(const mjModel*, mjData*) = nullptr;
    void (*step)(const mjModel*, mjData*) = nullptr;
    void (*setConst)(mjModel*, mjData*) = nullptr;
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

struct RefClip {
    int num_frames = 0;
    float dt = 0.02f;
    std::vector<float> qpos;  // num_frames * 40
    std::vector<float> qvel;  // num_frames * 39
    std::vector<float> kpts;  // num_frames * 30
};

bool load_phc_clips(const char* path, std::vector<RefClip>& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    char magic[4] = {};
    ifs.read(magic, 4);
    if (std::memcmp(magic, "PHC1", 4) != 0) return false;
    uint32_t hdr[4] = {};
    ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!ifs || hdr[1] != kNq || hdr[2] != kNv || hdr[3] != kKptDim) return false;

    const uint32_t num_clips = hdr[0];
    out.resize(num_clips);
    for (uint32_t i = 0; i < num_clips; ++i) {
        uint32_t nf = 0;
        float dt = 0.02f;
        ifs.read(reinterpret_cast<char*>(&nf), 4);
        ifs.read(reinterpret_cast<char*>(&dt), 4);
        out[i].num_frames = static_cast<int>(nf);
        out[i].dt = dt;
        out[i].qpos.resize(static_cast<size_t>(nf) * kNq);
        out[i].qvel.resize(static_cast<size_t>(nf) * kNv);
        out[i].kpts.resize(static_cast<size_t>(nf) * kKptDim);
        ifs.read(reinterpret_cast<char*>(out[i].qpos.data()), static_cast<std::streamsize>(out[i].qpos.size() * 4));
        ifs.read(reinterpret_cast<char*>(out[i].qvel.data()), static_cast<std::streamsize>(out[i].qvel.size() * 4));
        ifs.read(reinterpret_cast<char*>(out[i].kpts.data()), static_cast<std::streamsize>(out[i].kpts.size() * 4));
    }
    return static_cast<bool>(ifs);
}

// Quaternion & Heading-Frame Math Helpers (w, x, y, z)
inline void quat_to_mat(const double* q, double m[9]) noexcept {
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    m[0] = 1.0 - 2.0 * (y * y + z * z); m[1] = 2.0 * (x * y - w * z);       m[2] = 2.0 * (x * z + w * y);
    m[3] = 2.0 * (x * y + w * z);       m[4] = 1.0 - 2.0 * (x * x + z * z); m[5] = 2.0 * (y * z - w * x);
    m[6] = 2.0 * (x * z - w * y);       m[7] = 2.0 * (y * z + w * x);       m[8] = 1.0 - 2.0 * (x * x + y * y);
}

inline void extract_heading(const double* q, double& ch, double& sh) noexcept {
    // Pelvis forward axis (+X_local) projected onto world XY plane
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    const double fx = 1.0 - 2.0 * (y * y + z * z);
    const double fy = 2.0 * (x * y + w * z);
    const double n = std::sqrt(fx * fx + fy * fy);
    if (n > 1e-6) { ch = fx / n; sh = fy / n; }
    else { ch = 1.0; sh = 0.0; }
}

inline void world_to_heading(double ch, double sh, double wx, double wy, double wz,
                             double& lx, double& ly, double& lz) noexcept {
    lx =  ch * wx + sh * wy;
    ly = -sh * wx + ch * wy;
    lz =  wz;
}

inline void quat_to_heading_rot6d(double ch, double sh, const double* q, float* out6) noexcept {
    // R_local = Rz(-yaw) * R(q), write first two columns (col0, col2) = 6D continuous rotation repr
    double m[9];
    quat_to_mat(q, m);
    double c0x, c0y, c0z, c2x, c2y, c2z;
    world_to_heading(ch, sh, m[0], m[3], m[6], c0x, c0y, c0z);
    world_to_heading(ch, sh, m[2], m[5], m[8], c2x, c2y, c2z);
    out6[0] = static_cast<float>(c0x); out6[1] = static_cast<float>(c0y); out6[2] = static_cast<float>(c0z);
    out6[3] = static_cast<float>(c2x); out6[4] = static_cast<float>(c2y); out6[5] = static_cast<float>(c2z);
}

inline double quat_angle_err(const double* q1, const double* q2) noexcept {
    const double d = std::abs(q1[0]*q2[0] + q1[1]*q2[1] + q1[2]*q2[2] + q1[3]*q2[3]);
    return 2.0 * std::acos(std::clamp(d, 0.0, 1.0));
}

inline void quat_rotate(const double* q, double vx, double vy, double vz,
                        double& ox, double& oy, double& oz) noexcept {
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    const double tx = 2.0 * (y * vz - z * vy);
    const double ty = 2.0 * (z * vx - x * vz);
    const double tz = 2.0 * (x * vy - y * vx);
    ox = vx + w * tx + (y * tz - z * ty);
    oy = vy + w * ty + (z * tx - x * tz);
    oz = vz + w * tz + (x * ty - y * tx);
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
            fn_ = &fn;
            rem_ = n_;
            ++gen_;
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
                g = gen_;
                f = fn_;
            }
            (*f)(tid, n_);
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--rem_ == 0) cv_d_.notify_one();
            }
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

struct PhcEnv {
    mjModel* model = nullptr;
    mjData* data = nullptr;
    std::array<int, kNumKpts> site_ids{};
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

    // Active body morphology & strength scales for this episode
    double h_scale = 1.0;  // height / limb length scale [0.88, 1.12]
    double m_scale = 1.0;  // body mass scale [0.72, 1.35]
    double s_scale = 1.0;  // muscle strength (peak torque) scale [0.75, 1.30]
    std::mt19937 rng;

    int clip_idx = 0;
    int frame_idx = 0;
    int ep_steps = 0;
    double ep_return = 0.0;
    double ep_mpjpe_sum = 0.0;

    std::array<double, kJointDof> prev_act{};
    std::array<double, kJointDof> filt_act{};
    std::array<float, kObsDim> cur_obs{};
    std::array<float, kPrivDim> cur_priv{};
    bool has_cur_obs = false;

    int rand_int(int lo, int hi) {
        std::uniform_int_distribution<int> d(lo, hi);
        return d(rng);
    }

    double rand01() {
        std::uniform_real_distribution<double> d(0.0, 1.0);
        return d(rng);
    }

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
        h_scale = hs;
        m_scale = ms;
        s_scale = ss;
        // Scale kinematic body offsets (skip world=0 and pelvis=1), geoms (skip floor=0), and sites
        for (int b = 2; b < model->nbody; ++b) {
            for (int k = 0; k < 3; ++k) {
                model->body_pos[b * 3 + k] = base_body_pos[static_cast<size_t>(b * 3 + k)] * hs;
            }
        }
        const double inert_scale = ms * hs * hs;
        for (int b = 1; b < model->nbody; ++b) {
            model->body_mass[b] = base_body_mass[static_cast<size_t>(b)] * ms;
            for (int k = 0; k < 3; ++k) {
                model->body_inertia[b * 3 + k] = base_body_inertia[static_cast<size_t>(b * 3 + k)] * inert_scale;
            }
        }
        for (int g = 1; g < model->ngeom; ++g) {
            for (int k = 0; k < 3; ++k) {
                model->geom_pos[g * 3 + k] = base_geom_pos[static_cast<size_t>(g * 3 + k)] * hs;
                model->geom_size[g * 3 + k] = base_geom_size[static_cast<size_t>(g * 3 + k)] * hs;
            }
        }
        for (int s = 0; s < model->nsite; ++s) {
            for (int k = 0; k < 3; ++k) {
                model->site_pos[s * 3 + k] = base_site_pos[static_cast<size_t>(s * 3 + k)] * hs;
            }
        }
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

    int sample_clip_prioritized(int clip_lo, int clip_hi, const std::vector<double>& fail_ema) {
        if (clip_lo >= clip_hi) return clip_lo;
        double total = 0.0;
        for (int c = clip_lo; c <= clip_hi; ++c) {
            total += 0.15 + 1.85 * fail_ema[static_cast<size_t>(c)];
        }
        double r = rand01() * total;
        for (int c = clip_lo; c <= clip_hi; ++c) {
            r -= (0.15 + 1.85 * fail_ema[static_cast<size_t>(c)]);
            if (r <= 0.0) return c;
        }
        return clip_hi;
    }

    void write_obs_and_priv(const std::vector<RefClip>& clips) noexcept {
        const RefClip& c = clips[static_cast<size_t>(clip_idx)];
        const double* ppos = data->qpos;
        const double* pquat = data->qpos + 3;
        double ch, sh;
        extract_heading(pquat, ch, sh);

        int oi = 0;
        // [0] pelvis height
        cur_obs[oi++] = static_cast<float>(ppos[2]);
        // [1..6] heading-frame 6D root orientation
        quat_to_heading_rot6d(ch, sh, pquat, cur_obs.data() + oi);
        oi += 6;
        // [7..9] root linear velocity in heading frame
        double lvx, lvy, lvz;
        world_to_heading(ch, sh, data->qvel[0], data->qvel[1], data->qvel[2], lvx, lvy, lvz);
        cur_obs[oi++] = static_cast<float>(lvx);
        cur_obs[oi++] = static_cast<float>(lvy);
        cur_obs[oi++] = static_cast<float>(lvz);
        // [10..12] root angular velocity in heading frame (convert body-local qvel[3..5] -> world -> heading)
        double wwx, wwy, wwz, hwx, hwy, hwz;
        quat_rotate(pquat, data->qvel[3], data->qvel[4], data->qvel[5], wwx, wwy, wwz);
        world_to_heading(ch, sh, wwx, wwy, wwz, hwx, hwy, hwz);
        cur_obs[oi++] = static_cast<float>(hwx);
        cur_obs[oi++] = static_cast<float>(hwy);
        cur_obs[oi++] = static_cast<float>(hwz);
        // [13..45] 33 joint qpos
        for (int j = 0; j < kJointDof; ++j) cur_obs[oi++] = static_cast<float>(data->qpos[7 + j]);
        // [46..78] 33 joint qvel * 0.1
        for (int j = 0; j < kJointDof; ++j) cur_obs[oi++] = static_cast<float>(data->qvel[6 + j] * 0.1);
        // [79..108] 10 current keypoints relative to pelvis in heading frame
        for (int k = 0; k < kNumKpts; ++k) {
            const double* sp = data->site_xpos + site_ids[static_cast<size_t>(k)] * 3;
            double lx, ly, lz;
            world_to_heading(ch, sh, sp[0] - ppos[0], sp[1] - ppos[1], sp[2] - ppos[2], lx, ly, lz);
            cur_obs[oi++] = static_cast<float>(lx);
            cur_obs[oi++] = static_cast<float>(ly);
            cur_obs[oi++] = static_cast<float>(lz);
        }
        // [109..270] 3-horizon future reference targets (+1, +4, +10 frames), scaled by h_scale
        const double hs = h_scale;
        for (int h = 0; h < kNumHorizons; ++h) {
            const int tf = std::min(frame_idx + kHorizonSteps[h], c.num_frames - 1);
            const float* rq = c.qpos.data() + static_cast<size_t>(tf) * kNq;
            const float* rk = c.kpts.data() + static_cast<size_t>(tf) * kKptDim;
            // Delta root pos in current heading frame
            double drx, dry, drz;
            world_to_heading(ch, sh, rq[0] * hs - ppos[0], rq[1] * hs - ppos[1], rq[2] * hs - ppos[2], drx, dry, drz);
            cur_obs[oi++] = static_cast<float>(std::clamp(drx, -3.0, 3.0));
            cur_obs[oi++] = static_cast<float>(std::clamp(dry, -3.0, 3.0));
            cur_obs[oi++] = static_cast<float>(std::clamp(drz, -2.0, 2.0));
            // Target root rot6d in current heading frame
            double rquat[4] = {rq[3], rq[4], rq[5], rq[6]};
            quat_to_heading_rot6d(ch, sh, rquat, cur_obs.data() + oi);
            oi += 6;
            // Target 33 joint angles
            for (int j = 0; j < kJointDof; ++j) cur_obs[oi++] = rq[7 + j];
            // Target 4 key end-effectors relative to target pelvis in current heading frame
            for (int e = 0; e < 4; ++e) {
                const int ki = kEeIdx[e];
                double ex, ey, ez;
                world_to_heading(ch, sh, (rk[ki*3 + 0] - rq[0]) * hs, (rk[ki*3 + 1] - rq[1]) * hs, (rk[ki*3 + 2] - rq[2]) * hs, ex, ey, ez);
                cur_obs[oi++] = static_cast<float>(ex);
                cur_obs[oi++] = static_cast<float>(ey);
                cur_obs[oi++] = static_cast<float>(ez);
            }
        }
        // [271..303] previous action (33)
        for (int j = 0; j < kJointDof; ++j) cur_obs[oi++] = static_cast<float>(prev_act[static_cast<size_t>(j)]);
        // [304..306] proprioceptive body schema: (height_scale - 1, mass_scale - 1, strength_scale - 1)
        cur_obs[oi++] = static_cast<float>(h_scale - 1.0);
        cur_obs[oi++] = static_cast<float>(m_scale - 1.0);
        cur_obs[oi++] = static_cast<float>(s_scale - 1.0);

        // Privileged 36D Critic state (exact current tracking errors, contacts, ref velocities)
        int pi = 0;
        const int cf = std::min(frame_idx, c.num_frames - 1);
        const float* cq = c.qpos.data() + static_cast<size_t>(cf) * kNq;
        const float* cv = c.qvel.data() + static_cast<size_t>(cf) * kNv;
        const float* ck = c.kpts.data() + static_cast<size_t>(cf) * kKptDim;
        double erx, ery, erz;
        world_to_heading(ch, sh, cq[0] * hs - ppos[0], cq[1] * hs - ppos[1], cq[2] * hs - ppos[2], erx, ery, erz);
        cur_priv[pi++] = static_cast<float>(erx);
        cur_priv[pi++] = static_cast<float>(ery);
        cur_priv[pi++] = static_cast<float>(erz);
        double cquat[4] = {cq[3], cq[4], cq[5], cq[6]};
        cur_priv[pi++] = static_cast<float>(quat_angle_err(pquat, cquat));
        for (int k = 0; k < kNumKpts; ++k) {
            const double* sp = data->site_xpos + site_ids[static_cast<size_t>(k)] * 3;
            const double dx = sp[0] - ck[k*3 + 0] * hs, dy = sp[1] - ck[k*3 + 1] * hs, dz = sp[2] - ck[k*3 + 2] * hs;
            cur_priv[pi++] = static_cast<float>(std::sqrt(dx*dx + dy*dy + dz*dz));
        }
        // Foot contact heights & flags (4)
        const double rfz = data->site_xpos[site_ids[7] * 3 + 2];
        const double lfz = data->site_xpos[site_ids[9] * 3 + 2];
        cur_priv[pi++] = static_cast<float>(rfz);
        cur_priv[pi++] = static_cast<float>(lfz);
        cur_priv[pi++] = (rfz < 0.025) ? 1.0f : 0.0f;
        cur_priv[pi++] = (lfz < 0.025) ? 1.0f : 0.0f;
        // Ref root velocities in heading frame (6)
        double rlvx, rlvy, rlvz;
        world_to_heading(ch, sh, cv[0] * hs, cv[1] * hs, cv[2] * hs, rlvx, rlvy, rlvz);
        cur_priv[pi++] = static_cast<float>(rlvx);
        cur_priv[pi++] = static_cast<float>(rlvy);
        cur_priv[pi++] = static_cast<float>(rlvz);
        cur_priv[pi++] = cv[3];
        cur_priv[pi++] = cv[4];
        cur_priv[pi++] = cv[5];
        // Remaining clip fraction + 11 joint vel errors summary (12)
        cur_priv[pi++] = static_cast<float>(c.num_frames - 1 - cf) / 200.0f;
        for (int g = 0; g < 11; ++g) {
            double s = 0.0;
            for (int j = g * 3; j < (g + 1) * 3; ++j) {
                const double d = data->qpos[7 + j] - cq[7 + j];
                s += d * d;
            }
            cur_priv[pi++] = static_cast<float>(std::sqrt(s));
        }
    }

    void reset(const MjApi& api, const std::vector<RefClip>& clips, int clip_lo, int clip_hi, bool rsi, bool morph_rand,
               const std::vector<double>& fail_ema, const std::vector<double>& fail_frame_ema, float* obs_out) {
        api.resetData(model, data);
        if (morph_rand) {
            // 20% nominal reference body + 80% diverse human height/mass/strength/friction variations
            if (rand01() < 0.20) {
                apply_morphology(api, 1.0, 1.0, 1.0, 1.0);
            } else {
                const double hs = 0.88 + 0.24 * rand01();        // 1.57m .. 1.99m
                const double ms = 0.72 + 0.63 * rand01();        // 53kg .. 100kg
                const double ss = 0.75 + 0.55 * rand01();        // 0.75x .. 1.30x muscle strength
                const double fr = 0.75 + 0.55 * rand01();        // 0.75 .. 1.30 floor friction
                apply_morphology(api, hs, ms, ss, fr);
            }
        }
        clip_idx = sample_clip_prioritized(clip_lo, clip_hi, fail_ema);
        const RefClip& c = clips[static_cast<size_t>(clip_idx)];
        // Adaptive Failure-Window RSI: 35% frame-0 + 35% focused 15..55 frames before fail_frame_ema + 30% uniform RSI
        if (!rsi || c.num_frames <= 25) {
            frame_idx = 0;
        } else {
            const double u = rand01();
            const double ffe = fail_frame_ema[static_cast<size_t>(clip_idx)];
            if (u < 0.35) {
                frame_idx = 0;
            } else if (u < 0.70 && ffe > 12.0) {
                const int target = static_cast<int>(ffe) - rand_int(15, 55);
                frame_idx = std::clamp(target, 0, c.num_frames - 22);
            } else {
                frame_idx = rand_int(0, c.num_frames - 22);
            }
        }

        const float* rq = c.qpos.data() + static_cast<size_t>(frame_idx) * kNq;
        const float* rv = c.qvel.data() + static_cast<size_t>(frame_idx) * kNv;
        for (int i = 0; i < 3; ++i) data->qpos[i] = rq[i] * h_scale;
        for (int i = 3; i < kNq; ++i) data->qpos[i] = rq[i];
        for (int i = 0; i < 3; ++i) data->qvel[i] = rv[i] * h_scale;
        for (int i = 3; i < kNv; ++i) data->qvel[i] = rv[i];
        api.forward(model, data);

        // Safety lift if any foot penetrates floor at RSI frame
        const double min_fz = std::min(data->site_xpos[site_ids[7] * 3 + 2], data->site_xpos[site_ids[9] * 3 + 2]);
        if (min_fz < 0.002) {
            data->qpos[2] += (0.002 - min_fz);
            api.forward(model, data);
        }

        ep_steps = 0;
        ep_return = 0.0;
        ep_mpjpe_sum = 0.0;
        for (int j = 0; j < kJointDof; ++j) {
            const double a0 = std::clamp(data->qpos[7 + j] / kActScale[j], -1.0, 1.0);
            prev_act[static_cast<size_t>(j)] = a0;
            filt_act[static_cast<size_t>(j)] = a0;
        }
        write_obs_and_priv(clips);
        has_cur_obs = true;
        if (obs_out) std::memcpy(obs_out, cur_obs.data(), kObsDim * sizeof(float));
    }

    void step(const MjApi& api, const std::vector<RefClip>& clips, int clip_lo, int clip_hi, bool rsi, bool morph_rand,
              std::vector<double>& fail_ema, std::vector<double>& fail_frame_ema,
              const float* act_in, float* obs_out, float& rew_out, uint8_t& done_out, float* info4_out) {
        std::array<double, kJointDof> act{};
        double act_sq = 0.0, rate_sq = 0.0;
        for (int j = 0; j < kJointDof; ++j) {
            const double a = std::clamp(static_cast<double>(act_in[j]), -1.0, 1.0);
            act[static_cast<size_t>(j)] = a;
            act_sq += a * a;
            const double da = a - prev_act[static_cast<size_t>(j)];
            rate_sq += da * da;
            prev_act[static_cast<size_t>(j)] = a;
        }

        // Pure physical implicitfast <position> + 1st-order muscle low-pass filter @ 200 Hz (ZERO tremor, ZERO cheats!)
        double effort_sq = 0.0;
        double qacc_sq = 0.0;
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

        ++frame_idx;
        ++ep_steps;

        bool finite = true;
        for (int i = 0; i < kNq; ++i) if (!std::isfinite(data->qpos[i])) { finite = false; break; }

        const RefClip& c = clips[static_cast<size_t>(clip_idx)];
        const int cf = std::min(frame_idx, c.num_frames - 1);
        const float* rq = c.qpos.data() + static_cast<size_t>(cf) * kNq;
        const float* rv = c.qvel.data() + static_cast<size_t>(cf) * kNv;
        const float* rk = c.kpts.data() + static_cast<size_t>(cf) * kKptDim;

        // 1. Joint pose & velocity matching
        double pose_err2 = 0.0, vel_err2 = 0.0;
        for (int j = 0; j < kJointDof; ++j) {
            const double dq = data->qpos[7 + j] - rq[7 + j];
            const double dv = data->qvel[6 + j] - rv[6 + j];
            pose_err2 += kPoseW[j] * dq * dq;
            vel_err2  += dv * dv;
        }
        const double r_pose = std::exp(-2.0 * pose_err2);
        const double r_vel  = std::exp(-0.05 * vel_err2);

        // 2. Global root trajectory & orientation matching (height-scaled for body variations!)
        const double hs = h_scale;
        const double rx = data->qpos[0] - rq[0] * hs, ry = data->qpos[1] - rq[1] * hs, rz = data->qpos[2] - rq[2] * hs;
        const double root_p_err2 = rx*rx + ry*ry + rz*rz;
        const double root_p_err = std::sqrt(root_p_err2);
        double rquat[4] = {rq[3], rq[4], rq[5], rq[6]};
        const double root_r_err = quat_angle_err(data->qpos + 3, rquat);
        const double r_root_p = 0.55 * std::exp(-45.0 * root_p_err2) + 0.45 * std::exp(-4.0 * root_p_err2);
        const double r_root_r = std::exp(-10.0 * root_r_err * root_r_err);

        // 3. Root linear & angular velocity matching
        const double dvx = data->qvel[0] - rv[0] * hs, dvy = data->qvel[1] - rv[1] * hs, dvz = data->qvel[2] - rv[2] * hs;
        const double dwx = data->qvel[3] - rv[3], dwy = data->qvel[4] - rv[4], dwz = data->qvel[5] - rv[5];
        const double r_root_v = std::exp(-1.0 * (dvx*dvx + dvy*dvy + dvz*dvz) - 0.20 * (dwx*dwx + dwy*dwy + dwz*dwz));

        // 4. Exact 10-Keypoint 3D tracking (world + local relative to pelvis, PHC sharpness!)
        double kpt_world_err2 = 0.0, kpt_local_err2 = 0.0, max_kpt_err = 0.0, mpjpe_m = 0.0;
        for (int k = 0; k < kNumKpts; ++k) {
            const double* sp = data->site_xpos + site_ids[static_cast<size_t>(k)] * 3;
            const double wx = sp[0] - rk[k*3 + 0] * hs, wy = sp[1] - rk[k*3 + 1] * hs, wz = sp[2] - rk[k*3 + 2] * hs;
            const double we2 = wx*wx + wy*wy + wz*wz;
            const double we = std::sqrt(we2);
            kpt_world_err2 += we2;
            mpjpe_m += we;
            if (we > max_kpt_err) max_kpt_err = we;

            const double lx = (sp[0] - data->qpos[0]) - (rk[k*3 + 0] - rq[0]) * hs;
            const double ly = (sp[1] - data->qpos[1]) - (rk[k*3 + 1] - rq[1]) * hs;
            const double lz = (sp[2] - data->qpos[2]) - (rk[k*3 + 2] - rq[2]) * hs;
            kpt_local_err2 += lx*lx + ly*ly + lz*lz;
        }
        mpjpe_m /= kNumKpts;
        ep_mpjpe_sum += mpjpe_m;
        const double r_kpt_w = 0.65 * std::exp(-75.0 * (kpt_world_err2 / kNumKpts))
                             + 0.35 * std::exp(-8.0 * (kpt_world_err2 / kNumKpts));
        const double r_kpt_l = std::exp(-120.0 * (kpt_local_err2 / kNumKpts));
        const double r_kpt_max = std::exp(-6.0 * max_kpt_err * max_kpt_err);
        const double r_kpt   = 0.40 * r_kpt_w + 0.45 * r_kpt_l + 0.15 * r_kpt_max;

        // Pure DeepMimic / PHC composite reward + sharper root trajectory/velocity & worst-keypoint tracking
        const double r_add = 0.20 * r_pose + 0.08 * r_vel + 0.32 * r_kpt
                           + 0.22 * r_root_p + 0.10 * r_root_r + 0.08 * r_root_v;
        const double r_mul = r_pose * r_kpt_l * r_root_p;
        const double pen_rate   = 0.06 * (rate_sq / kJointDof);
        const double pen_effort = 0.03 * effort_sq;
        const double pen_qacc   = 0.04 * std::min(1.0, qacc_sq / (120.0 * 120.0));
        double reward = 0.75 * r_add + 0.25 * r_mul - pen_rate - pen_effort - pen_qacc;
        reward = std::max(0.0, reward);

        // Early Termination (ET) on severe divergence or fall
        const bool fallen = !finite || (root_p_err > 0.60 * hs) || (max_kpt_err > 0.75 * hs) || (root_r_err > 1.35)
                         || (rq[2] * hs > 0.50 * hs && data->qpos[2] < 0.28 * hs);
        const bool clip_end = (frame_idx >= c.num_frames - 1);
        const bool done = fallen || clip_end;
        ep_return += reward;
        rew_out = static_cast<float>(reward);
        done_out = done ? 1 : 0;

        if (done) {
            info4_out[0] = static_cast<float>(ep_steps);
            info4_out[1] = static_cast<float>(ep_return);
            info4_out[2] = static_cast<float>(ep_mpjpe_sum / std::max(ep_steps, 1));  // mean MPJPE (meters)
            info4_out[3] = fallen ? 0.0f : 1.0f;                                     // full clip completion
            // Update adaptive hard-clip failure EMA + Failure-Window frame EMA
            const double target_f = fallen ? 1.0 : 0.0;
            fail_ema[static_cast<size_t>(clip_idx)] = 0.96 * fail_ema[static_cast<size_t>(clip_idx)] + 0.04 * target_f;
            if (fallen) {
                double& ffe = fail_frame_ema[static_cast<size_t>(clip_idx)];
                ffe = (ffe < 0.0) ? static_cast<double>(frame_idx) : (0.85 * ffe + 0.15 * static_cast<double>(frame_idx));
            }
            reset(api, clips, clip_lo, clip_hi, rsi, morph_rand, fail_ema, fail_frame_ema, obs_out);
        } else {
            info4_out[0] = 0.0f; info4_out[1] = 0.0f; info4_out[2] = 0.0f; info4_out[3] = 0.0f;
            write_obs_and_priv(clips);
            has_cur_obs = true;
            if (obs_out) std::memcpy(obs_out, cur_obs.data(), kObsDim * sizeof(float));
        }
    }
};

struct RolloutWeights {
    int h1;
    int h2;
    const float* obs_mean;
    const float* obs_inv_std;
    const float* aw0;
    const float* ab0;
    const float* aw1;
    const float* ab1;
    const float* aw2;
    const float* ab2;
    const float* log_std;
};

inline float dot_avx2(const float* a, const float* b, int n) noexcept {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    int c = 0;
    for (; c + 15 < n; c += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c), _mm256_loadu_ps(b + c), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c + 8), _mm256_loadu_ps(b + c + 8), s1);
    }
    for (; c + 7 < n; c += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c), _mm256_loadu_ps(b + c), s0);
    s0 = _mm256_add_ps(s0, s1);
    __m128 lo = _mm256_castps256_ps128(s0);
    __m128 hi = _mm256_extractf128_ps(s0, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float acc = _mm_cvtss_f32(s);
    for (; c < n; ++c) acc += a[c] * b[c];
    return acc;
}

inline float silu(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline float hsum256(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

inline void matvec_avx2_4row(const float* W, const float* b, const float* x, float* y, int rows, int cols, bool apply_silu) noexcept {
    int r = 0;
    for (; r + 3 < rows; r += 4) {
        const float* w0 = W + (r + 0) * cols;
        const float* w1 = W + (r + 1) * cols;
        const float* w2 = W + (r + 2) * cols;
        const float* w3 = W + (r + 3) * cols;
        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();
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
    for (int i = 0; i < kObsDim; ++i) {
        norm_obs_out[i] = std::clamp((raw_obs[i] - w.obs_mean[i]) * w.obs_inv_std[i], -10.0f, 10.0f);
    }
    alignas(32) float h1[kMaxHidden];
    alignas(32) float h2[kMaxHidden];
    const int d1 = std::min(w.h1, kMaxHidden);
    const int d2 = std::min(w.h2, kMaxHidden);
    matvec_avx2_4row(w.aw0, w.ab0, norm_obs_out, h1, d1, kObsDim, true);
    matvec_avx2_4row(w.aw1, w.ab1, h1, h2, d2, d1, true);
    matvec_avx2_4row(w.aw2, w.ab2, h2, mean_out, kActDim, d2, false);
}

struct PhcContext {
    MjApi api;
    PersistentPool pool;
    std::vector<RefClip> clips;
    std::vector<double> fail_ema;
    std::vector<double> fail_frame_ema;
    std::vector<PhcEnv> envs;
    int clip_lo = 0;
    int clip_hi = 0;
    bool rsi = true;
    bool morph_rand = true;

    PhcContext(int n_envs, int n_threads) : pool(n_threads), envs(static_cast<size_t>(n_envs)) {}
    ~PhcContext() {
        for (auto& e : envs) {
            if (e.data) api.deleteData(e.data);
            if (e.model) api.deleteModel(e.model);
        }
    }
};

}  // namespace

extern "C" {

__declspec(dllexport) void* phc_create(
    const char* mujoco_dll_path,
    const char* xml_path,
    const char* clips_bin_path,
    int num_envs,
    int num_threads,
    int clip_lo,
    int clip_hi,
    int use_rsi,
    int use_morph_rand,
    uint32_t seed)
{
    auto* ctx = new PhcContext(num_envs, num_threads);
    if (!ctx->api.load(mujoco_dll_path)) { delete ctx; return nullptr; }
    if (!load_phc_clips(clips_bin_path, ctx->clips) || ctx->clips.empty()) { delete ctx; return nullptr; }
    ctx->fail_ema.assign(ctx->clips.size(), 1.0);
    ctx->fail_frame_ema.assign(ctx->clips.size(), -1.0);

    const int max_c = static_cast<int>(ctx->clips.size()) - 1;
    ctx->clip_lo = std::clamp(clip_lo, 0, max_c);
    ctx->clip_hi = (clip_hi < 0) ? max_c : std::clamp(clip_hi, ctx->clip_lo, max_c);
    ctx->rsi = (use_rsi != 0);
    ctx->morph_rand = (use_morph_rand != 0);

    char err[1024] = {};
    for (int i = 0; i < num_envs; ++i) {
        auto& e = ctx->envs[static_cast<size_t>(i)];
        e.rng.seed(seed + static_cast<uint32_t>(i) * 1009u + 31u);
        e.model = ctx->api.loadXML(xml_path, nullptr, err, sizeof(err));
        if (!e.model) { delete ctx; return nullptr; }
        e.data = ctx->api.makeData(e.model);
        for (int k = 0; k < kNumKpts; ++k) e.site_ids[static_cast<size_t>(k)] = ctx->api.name2id(e.model, mjOBJ_SITE, kKptSiteNames[k]);
        e.capture_base_model();
    }
    return ctx;
}

__declspec(dllexport) void phc_reset_all(void* handle, float* obs_out) {
    auto* ctx = static_cast<PhcContext*>(handle);
    const int n = static_cast<int>(ctx->envs.size());
    ctx->pool.run([ctx, n, obs_out](int tid, int nw) {
        const int beg = (n * tid) / nw, end = (n * (tid + 1)) / nw;
        for (int i = beg; i < end; ++i) {
            ctx->envs[static_cast<size_t>(i)].reset(
                ctx->api, ctx->clips, ctx->clip_lo, ctx->clip_hi, ctx->rsi, ctx->morph_rand, ctx->fail_ema, ctx->fail_frame_ema,
                obs_out ? (obs_out + static_cast<size_t>(i) * kObsDim) : nullptr);
        }
    });
}

__declspec(dllexport) void phc_collect_rollout(
    void* handle, const RolloutWeights* weights, int rollout_steps,
    float* raw_obs_out, float* norm_obs_out, float* priv_obs_out,
    float* act_out, float* logp_out,
    float* rew_out, uint8_t* done_out,
    float* next_raw_obs_out, float* next_priv_obs_out, float* info4_out)
{
    auto* ctx = static_cast<PhcContext*>(handle);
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
            if (!env.has_cur_obs) env.reset(ctx->api, ctx->clips, ctx->clip_lo, ctx->clip_hi, ctx->rsi, ctx->morph_rand, ctx->fail_ema, ctx->fail_frame_ema, nullptr);

            for (int t = 0; t < rollout_steps; ++t) {
                const size_t tn = static_cast<size_t>(t) * n + i;
                float* r_obs = raw_obs_out + tn * kObsDim;
                float* n_obs = norm_obs_out + tn * kObsDim;
                float* p_obs = priv_obs_out + tn * kPrivDim;
                float* a_ptr = act_out + tn * kActDim;

                std::memcpy(r_obs, env.cur_obs.data(), kObsDim * sizeof(float));
                std::memcpy(p_obs, env.cur_priv.data(), kPrivDim * sizeof(float));
                mlp_forward_actor(w, env.cur_obs.data(), n_obs, mean);

                float quad = 0.0f;
                for (int j = 0; j < kActDim; ++j) {
                    const float z = normal01(env.rng);
                    a_ptr[j] = mean[j] + std_arr[j] * z;
                    quad += z * z;
                }
                logp_out[tn] = logp_const - 0.5f * quad;

                env.step(ctx->api, ctx->clips, ctx->clip_lo, ctx->clip_hi, ctx->rsi, ctx->morph_rand, ctx->fail_ema, ctx->fail_frame_ema,
                         a_ptr, nullptr, rew_out[tn], done_out[tn], info4_out + tn * 4);
            }
            std::memcpy(next_raw_obs_out + static_cast<size_t>(i) * kObsDim, env.cur_obs.data(), kObsDim * sizeof(float));
            std::memcpy(next_priv_obs_out + static_cast<size_t>(i) * kPrivDim, env.cur_priv.data(), kPrivDim * sizeof(float));
        }
    });
}

__declspec(dllexport) void phc_destroy(void* handle) {
    delete static_cast<PhcContext*>(handle);
}

}  // extern "C"
