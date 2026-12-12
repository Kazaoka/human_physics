// Native C++17 AVX2 Multi-Threaded AMP (Adversarial Motion Priors) Physics Engine (amp_vec_env.dll)
// Phase 2: Autonomous Style-Driven Human Locomotion (ZERO frame-locked mocap tracing, ZERO tremor!)
//   - MuJoCo implicitfast <position> actuators + 35ms 1st-order muscle activation filter
//   - Actor observes ONLY proprioception + body schema + high-level (target_heading, target_speed) = 149D
//   - Emits 101D heading-invariant AMP style features (s_t, s_{t+1}) for GPU LSGAN Discriminator
//   - Full physical body morphology (height/mass/strength/friction) domain randomization per episode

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
constexpr int kNq = 40;
constexpr int kNv = 39;
constexpr int kNumKpts = 10;
constexpr int kKptDim = kNumKpts * 3;
// Obs: 1(pz/hs) + 6(rot6d) + 3(lv/hs) + 3(av) + 33(q) + 33(dq*0.1) + 30(kpts/hs) + 33(prev_act) + 3(body_schema) + 4(goal) = 149
constexpr int kObsDim = 109 + kJointDof + 3 + 4;
// AMP style feature (heading-invariant, height-normalized):
// 1(pz/hs) + 6(rot6d) + 3(lv/hs) + 3(av) + 33(q) + 33(dq*0.1) + 12(4 end-effectors/hs) + 10(not used? -> 91D!)
// Let's keep it exact & rich: 1 + 6 + 3 + 3 + 33 + 33 + 12(r_hand, l_hand, r_foot, l_foot) = 91D
constexpr int kAmpDim = 91;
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
    std::vector<float> qpos;
    std::vector<float> qvel;
    std::vector<float> kpts;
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
    out.resize(hdr[0]);
    for (uint32_t i = 0; i < hdr[0]; ++i) {
        uint32_t nf = 0; float dt = 0.02f;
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

inline void quat_to_mat(const double* q, double m[9]) noexcept {
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    m[0] = 1.0 - 2.0 * (y * y + z * z); m[1] = 2.0 * (x * y - w * z);       m[2] = 2.0 * (x * z + w * y);
    m[3] = 2.0 * (x * y + w * z);       m[4] = 1.0 - 2.0 * (x * x + z * z); m[5] = 2.0 * (y * z - w * x);
    m[6] = 2.0 * (x * z - w * y);       m[7] = 2.0 * (y * z + w * x);       m[8] = 1.0 - 2.0 * (x * x + y * y);
}

inline void extract_heading(const double* q, double& ch, double& sh) noexcept {
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    const double fx = 1.0 - 2.0 * (y * y + z * z);
    const double fy = 2.0 * (x * y + w * z);
    const double n = std::sqrt(fx * fx + fy * fy);
    if (n > 1e-6) { ch = fx / n; sh = fy / n; } else { ch = 1.0; sh = 0.0; }
}

inline void world_to_heading(double ch, double sh, double wx, double wy, double wz,
                             double& lx, double& ly, double& lz) noexcept {
    lx =  ch * wx + sh * wy;
    ly = -sh * wx + ch * wy;
    lz =  wz;
}

inline void quat_to_heading_rot6d(double ch, double sh, const double* q, float* out6) noexcept {
    double m[9];
    quat_to_mat(q, m);
    double c0x, c0y, c0z, c2x, c2y, c2z;
    world_to_heading(ch, sh, m[0], m[3], m[6], c0x, c0y, c0z);
    world_to_heading(ch, sh, m[2], m[5], m[8], c2x, c2y, c2z);
    out6[0] = static_cast<float>(c0x); out6[1] = static_cast<float>(c0y); out6[2] = static_cast<float>(c0z);
    out6[3] = static_cast<float>(c2x); out6[4] = static_cast<float>(c2y); out6[5] = static_cast<float>(c2z);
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

struct AmpEnv {
    mjModel* model = nullptr;
    mjData* data = nullptr;
    std::array<int, kNumKpts> site_ids{};
    int r_foot_bid = -1;
    int l_foot_bid = -1;
    int push_body = 1;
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
    double target_yaw = 0.0;
    double target_speed = 1.4;
    int steps_to_retarget = 150;
    int push_countdown = 120;
    int push_rem = 0;
    double push_fx = 0.0, push_fy = 0.0;
    double prev_rf[3]{}, prev_lf[3]{};
    int ep_steps = 0;
    double ep_task_rew = 0.0;
    double ep_spd_err_sum = 0.0;
    double ep_qacc_sum = 0.0;

    std::mt19937 rng;
    std::array<double, kJointDof> prev_act{};
    std::array<double, kJointDof> filt_act{};
    std::array<float, kObsDim> cur_obs{};
    std::array<float, kAmpDim> cur_amp{};
    bool has_cur_obs = false;

    int rand_int(int lo, int hi) { return std::uniform_int_distribution<int>(lo, hi)(rng); }
    double rand01() { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); }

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

    void set_floor_slope(double pitch_rad, double roll_rad) {
        // Set floor plane (geom 0) orientation quaternion: q = q_y(pitch) * q_x(roll)
        const double cy = std::cos(0.5 * pitch_rad), sy = std::sin(0.5 * pitch_rad);
        const double cx = std::cos(0.5 * roll_rad),  sx = std::sin(0.5 * roll_rad);
        model->geom_quat[0] = cy * cx;
        model->geom_quat[1] = cy * sx;
        model->geom_quat[2] = sy * cx;
        model->geom_quat[3] = -sy * sx;
    }

    void sample_new_goal(double cur_yaw, bool initial) {
        if (initial) {
            target_yaw = cur_yaw + (rand01() * 0.6 - 0.3);
        } else {
            // Smooth or sharp athletic cuts up to +/-135 deg
            target_yaw = cur_yaw + (rand01() * 4.7 - 2.35);
        }
        // Full athletic speed spectrum: 16% stand/brake (0.0), 28% walk (1.0-1.8), 26% jog/run (2.0-3.3), 30% fast run/sprint (3.4-4.8)
        const double u = rand01();
        double base_spd = 0.0;
        if (u < 0.16)      base_spd = 0.0;
        else if (u < 0.44) base_spd = 1.0 + 0.8 * rand01();
        else if (u < 0.70) base_spd = 2.0 + 1.3 * rand01();
        else               base_spd = 3.4 + 1.4 * rand01();
        target_speed = base_spd * h_scale;
        steps_to_retarget = rand_int(110, 220);  // 2.2s .. 4.4s
    }

    void write_obs_and_amp() noexcept {
        const double* ppos = data->qpos;
        const double* pquat = data->qpos + 3;
        const double inv_h = 1.0 / h_scale;
        double ch, sh;
        extract_heading(pquat, ch, sh);

        int oi = 0, ai = 0;
        // Elevation-invariant pelvis height above lowest foot (works on flat ground, bumps, AND slopes!)
        const double min_fz = std::min(data->site_xpos[site_ids[7] * 3 + 2], data->site_xpos[site_ids[9] * 3 + 2]);
        const float pz_n = static_cast<float>(std::clamp((ppos[2] - min_fz) * inv_h, 0.0, 1.8));
        cur_obs[oi++] = pz_n;
        cur_amp[ai++] = pz_n;

        float r6[6];
        quat_to_heading_rot6d(ch, sh, pquat, r6);
        for (int k = 0; k < 6; ++k) { cur_obs[oi++] = r6[k]; cur_amp[ai++] = r6[k]; }

        double lvx, lvy, lvz;
        world_to_heading(ch, sh, data->qvel[0] * inv_h, data->qvel[1] * inv_h, data->qvel[2] * inv_h, lvx, lvy, lvz);
        cur_obs[oi++] = static_cast<float>(lvx); cur_amp[ai++] = static_cast<float>(lvx);
        cur_obs[oi++] = static_cast<float>(lvy); cur_amp[ai++] = static_cast<float>(lvy);
        cur_obs[oi++] = static_cast<float>(lvz); cur_amp[ai++] = static_cast<float>(lvz);

        double wwx, wwy, wwz, hwx, hwy, hwz;
        quat_rotate(pquat, data->qvel[3], data->qvel[4], data->qvel[5], wwx, wwy, wwz);
        world_to_heading(ch, sh, wwx, wwy, wwz, hwx, hwy, hwz);
        cur_obs[oi++] = static_cast<float>(hwx); cur_amp[ai++] = static_cast<float>(hwx);
        cur_obs[oi++] = static_cast<float>(hwy); cur_amp[ai++] = static_cast<float>(hwy);
        cur_obs[oi++] = static_cast<float>(hwz); cur_amp[ai++] = static_cast<float>(hwz);

        for (int j = 0; j < kJointDof; ++j) {
            const float q = static_cast<float>(data->qpos[7 + j]);
            cur_obs[oi++] = q; cur_amp[ai++] = q;
        }
        for (int j = 0; j < kJointDof; ++j) {
            const float dq = static_cast<float>(data->qvel[6 + j] * 0.1);
            cur_obs[oi++] = dq; cur_amp[ai++] = dq;
        }
        // 10 keypoints for obs, 4 end-effectors for AMP style
        double kpts_loc[kNumKpts][3];
        for (int k = 0; k < kNumKpts; ++k) {
            const double* sp = data->site_xpos + site_ids[static_cast<size_t>(k)] * 3;
            world_to_heading(ch, sh, (sp[0] - ppos[0]) * inv_h, (sp[1] - ppos[1]) * inv_h, (sp[2] - ppos[2]) * inv_h,
                             kpts_loc[k][0], kpts_loc[k][1], kpts_loc[k][2]);
            cur_obs[oi++] = static_cast<float>(kpts_loc[k][0]);
            cur_obs[oi++] = static_cast<float>(kpts_loc[k][1]);
            cur_obs[oi++] = static_cast<float>(kpts_loc[k][2]);
        }
        for (int e = 0; e < 4; ++e) {
            const int ki = kEeIdx[e];
            cur_amp[ai++] = static_cast<float>(kpts_loc[ki][0]);
            cur_amp[ai++] = static_cast<float>(kpts_loc[ki][1]);
            cur_amp[ai++] = static_cast<float>(kpts_loc[ki][2]);
        }

        // Previous action (33)
        for (int j = 0; j < kJointDof; ++j) cur_obs[oi++] = static_cast<float>(prev_act[static_cast<size_t>(j)]);
        // Body schema (3)
        cur_obs[oi++] = static_cast<float>(h_scale - 1.0);
        cur_obs[oi++] = static_cast<float>(m_scale - 1.0);
        cur_obs[oi++] = static_cast<float>(s_scale - 1.0);
        // High-level autonomous goal in current heading frame (4): (cos_dyaw, sin_dyaw, target_speed_norm, is_run)
        const double cur_yaw = std::atan2(sh, ch);
        const double dyaw = target_yaw - cur_yaw;
        cur_obs[oi++] = static_cast<float>(std::cos(dyaw));
        cur_obs[oi++] = static_cast<float>(std::sin(dyaw));
        cur_obs[oi++] = static_cast<float>(target_speed * inv_h);
        cur_obs[oi++] = (target_speed * inv_h > 2.2) ? 1.0f : 0.0f;
    }

    void reset(const MjApi& api, const std::vector<RefClip>& clips, int clip_lo, int clip_hi, bool morph_rand) {
        api.resetData(model, data);
        if (morph_rand) {
            if (rand01() < 0.20) {
                apply_morphology(api, 1.0, 1.0, 1.0, 1.0);
                set_floor_slope(0.0, 0.0);
            } else {
                apply_morphology(api, 0.88 + 0.24 * rand01(), 0.72 + 0.63 * rand01(), 0.75 + 0.55 * rand01(), 0.50 + 0.80 * rand01());
                if (rand01() < 0.45) {
                    const double pitch = (rand01() * 10.0 - 5.0) * (kPi / 180.0);  // +/-5 deg slope
                    const double roll  = (rand01() * 8.0 - 4.0)  * (kPi / 180.0);  // +/-4 deg cross-slope
                    set_floor_slope(pitch, roll);
                } else {
                    set_floor_slope(0.0, 0.0);
                }
            }
        }
        // Initialize from a random locomotion mocap state (RSI) so the humanoid starts in realistic mid-stride/standing poses
        const int cid = rand_int(clip_lo, clip_hi);
        const RefClip& c = clips[static_cast<size_t>(cid)];
        const int f = rand_int(0, std::max(0, c.num_frames - 5));
        const float* rq = c.qpos.data() + static_cast<size_t>(f) * kNq;
        const float* rv = c.qvel.data() + static_cast<size_t>(f) * kNv;
        data->qpos[0] = 0.0; data->qpos[1] = 0.0; data->qpos[2] = rq[2] * h_scale;
        for (int i = 3; i < kNq; ++i) data->qpos[i] = rq[i];
        for (int i = 0; i < 3; ++i) data->qvel[i] = rv[i] * h_scale;
        for (int i = 3; i < kNv; ++i) data->qvel[i] = rv[i];
        api.forward(model, data);

        const double min_fz = std::min(data->site_xpos[site_ids[7] * 3 + 2], data->site_xpos[site_ids[9] * 3 + 2]);
        if (min_fz < 0.002) {
            data->qpos[2] += (0.002 - min_fz);
            api.forward(model, data);
        }

        double ch, sh;
        extract_heading(data->qpos + 3, ch, sh);
        sample_new_goal(std::atan2(sh, ch), true);
        push_countdown = rand_int(100, 220);
        push_rem = 0;
        push_fx = 0.0; push_fy = 0.0;
        for (int k = 0; k < 3; ++k) {
            prev_rf[k] = data->site_xpos[site_ids[7] * 3 + k];
            prev_lf[k] = data->site_xpos[site_ids[9] * 3 + k];
        }

        ep_steps = 0;
        ep_task_rew = 0.0;
        ep_spd_err_sum = 0.0;
        ep_qacc_sum = 0.0;
        for (int j = 0; j < kJointDof; ++j) {
            const double a0 = std::clamp(data->qpos[7 + j] / kActScale[j], -1.0, 1.0);
            prev_act[static_cast<size_t>(j)] = a0;
            filt_act[static_cast<size_t>(j)] = a0;
        }
        write_obs_and_amp();
        has_cur_obs = true;
    }

    void step(const MjApi& api, const std::vector<RefClip>& clips, int clip_lo, int clip_hi, bool morph_rand,
              const float* act_in, float* amp_next_out, float& task_rew_out, uint8_t& done_out, float* info4_out) {
        std::array<double, kJointDof> act{};
        double rate_sq = 0.0;
        for (int j = 0; j < kJointDof; ++j) {
            const double a = std::clamp(static_cast<double>(act_in[j]), -1.0, 1.0);
            act[static_cast<size_t>(j)] = a;
            const double da = a - prev_act[static_cast<size_t>(j)];
            rate_sq += da * da;
            prev_act[static_cast<size_t>(j)] = a;
        }

        // Clear any residual disturbance forces
        if (push_body > 0) {
            data->xfrc_applied[push_body * 6 + 0] = 0.0;
            data->xfrc_applied[push_body * 6 + 1] = 0.0;
        }
        // Random physical disturbances: 55% lateral/rear-diagonal heavy shoves (200-450N) + 25% 360-deg shoves + 20% swing-foot trips!
        if (morph_rand) {
            if (push_rem > 0) {
                --push_rem;
                data->xfrc_applied[push_body * 6 + 0] = push_fx;
                data->xfrc_applied[push_body * 6 + 1] = push_fy;
            } else {
                if (--push_countdown <= 0) {
                    const double u_dist = rand01();
                    double ch_p, sh_p;
                    extract_heading(data->qpos + 3, ch_p, sh_p);
                    const double cur_yaw = std::atan2(sh_p, ch_p);
                    if (u_dist < 0.22 && r_foot_bid > 0 && l_foot_bid > 0) {
                        // Mid-stride swing-foot trip snag on whichever foot is currently higher!
                        const double rfz = data->site_xpos[site_ids[7] * 3 + 2];
                        const double lfz = data->site_xpos[site_ids[9] * 3 + 2];
                        push_body = (rfz >= lfz) ? r_foot_bid : l_foot_bid;
                        const double mag = (80.0 + 85.0 * rand01()) * m_scale;
                        const double vnorm = std::hypot(data->qvel[0], data->qvel[1]);
                        if (vnorm > 0.4) {
                            const double bx = -data->qvel[0] / vnorm, by = -data->qvel[1] / vnorm;
                            const double lat = (rand01() * 1.2 - 0.6);
                            push_fx = mag * (bx - lat * by);
                            push_fy = mag * (by + lat * bx);
                        } else {
                            const double ang = rand01() * 2.0 * kPi;
                            push_fx = mag * std::cos(ang);
                            push_fy = mag * std::sin(ang);
                        }
                        push_rem = 4;  // 0.08s crisp foot trip!
                    } else if (u_dist < 0.77) {
                        // Targeted lateral & rear-diagonal heavy shoves (+/-65..145 deg relative to heading, 200-450N) for 360-deg symmetry!
                        push_body = 1;
                        const double side = (rand01() < 0.5) ? 1.0 : -1.0;
                        const double rel_ang = side * (1.13 + 1.40 * rand01());  // +/- 65..145 deg
                        const double ang = cur_yaw + rel_ang;
                        const double mag = (200.0 + 250.0 * rand01()) * m_scale;
                        push_fx = mag * std::cos(ang);
                        push_fy = mag * std::sin(ang);
                        push_rem = 8;  // 0.16s heavy lateral/diagonal stumble!
                    } else {
                        // Omnidirectional 360-deg torso shove (150-350N)
                        push_body = 1;
                        const double ang = rand01() * 2.0 * kPi;
                        const double mag = (150.0 + 200.0 * rand01()) * m_scale;
                        push_fx = mag * std::cos(ang);
                        push_fy = mag * std::sin(ang);
                        push_rem = 7;
                    }
                    push_countdown = rand_int(85, 175);
                }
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

        // Measure stance-phase horizontal foot slip matching exact biomechanical ground-contact window
        double slip2 = 0.0;
        const double* rf = data->site_xpos + site_ids[7] * 3;
        const double* lf = data->site_xpos + site_ids[9] * 3;
        const double min_fz_step = std::min(rf[2], lf[2]);
        if (rf[2] < min_fz_step + 0.025 * h_scale) {
            const double vx = (rf[0] - prev_rf[0]) * 50.0, vy = (rf[1] - prev_rf[1]) * 50.0;
            slip2 += vx * vx + vy * vy;
        }
        if (lf[2] < min_fz_step + 0.025 * h_scale) {
            const double vx = (lf[0] - prev_lf[0]) * 50.0, vy = (lf[1] - prev_lf[1]) * 50.0;
            slip2 += vx * vx + vy * vy;
        }
        for (int k = 0; k < 3; ++k) { prev_rf[k] = rf[k]; prev_lf[k] = lf[k]; }

        bool finite = true;
        for (int i = 0; i < kNq; ++i) if (!std::isfinite(data->qpos[i])) { finite = false; break; }

        // Pure high-level task reward: sharp velocity tracking + heading alignment + anti-slip + zero-tremor smoothness
        const double tvx = target_speed * std::cos(target_yaw);
        const double tvy = target_speed * std::sin(target_yaw);
        const double dvx = data->qvel[0] - tvx;
        const double dvy = data->qvel[1] - tvy;
        const double v_err2 = dvx * dvx + dvy * dvy;
        ep_spd_err_sum += std::sqrt(v_err2);

        double ch, sh;
        extract_heading(data->qpos + 3, ch, sh);
        const double dot_h = std::clamp(ch * std::cos(target_yaw) + sh * std::sin(target_yaw), -1.0, 1.0);
        const double yaw_err = std::acos(dot_h);

        // Uprightness check (pelvis z-axis dot world z-axis)
        double m[9];
        quat_to_mat(data->qpos + 3, m);
        const double up_z = m[8];

        // Multi-scale non-vanishing velocity reward + crisp stopping + strong anti-slip + head/neck stability
        const double v_err = std::sqrt(v_err2);
        const double r_vel = 0.45 * std::max(0.0, 1.0 - 0.22 * v_err) + 0.55 * std::exp(-2.5 * v_err2);
        const double r_yaw = 0.35 * std::max(0.0, 1.0 - yaw_err / kPi) + 0.65 * std::exp(-4.5 * yaw_err * yaw_err);
        // Neck angular velocity penalty for steady athlete vision/head stability
        const double neck_dq2 = data->qvel[6+6]*data->qvel[6+6] + data->qvel[6+7]*data->qvel[6+7] + data->qvel[6+8]*data->qvel[6+8];
        const double pen_slip   = 0.26 * std::min(1.8, slip2);
        const double pen_head   = 0.020 * std::min(2.0, neck_dq2 * 0.04);
        const double pen_smooth = 0.08 * (rate_sq / kJointDof) + 0.03 * effort_sq + 0.055 * std::min(1.0, qacc_sq / (110.0 * 110.0));
        const double task_rew = std::max(0.0, 0.80 * r_vel + 0.20 * r_yaw - pen_slip - pen_head - pen_smooth);

        // Write s_{t+1} AMP feature BEFORE potential reset!
        write_obs_and_amp();
        std::memcpy(amp_next_out, cur_amp.data(), kAmpDim * sizeof(float));

        const double h_rel = data->qpos[2] - min_fz_step;
        // Deeper stumble-recovery window (down to 0.34*h_scale and up_z 0.30) so athlete learns to recover from heavy trips/stumbles!
        const bool fallen = !finite || (h_rel < 0.34 * h_scale) || (up_z < 0.30);
        const bool timeout = (ep_steps >= 600);  // 12 seconds continuous autonomous locomotion
        const bool done = fallen || timeout;
        ep_task_rew += task_rew;
        task_rew_out = static_cast<float>(task_rew);
        done_out = fallen ? 1 : (timeout ? 2 : 0);

        if (done) {
            info4_out[0] = static_cast<float>(ep_steps);
            info4_out[1] = static_cast<float>(ep_task_rew / std::max(ep_steps, 1));
            info4_out[2] = static_cast<float>(ep_spd_err_sum / std::max(ep_steps, 1));
            info4_out[3] = static_cast<float>(ep_qacc_sum / std::max(ep_steps, 1));
            reset(api, clips, clip_lo, clip_hi, morph_rand);
        } else {
            info4_out[0] = 0.0f; info4_out[1] = 0.0f; info4_out[2] = 0.0f; info4_out[3] = 0.0f;
            if (--steps_to_retarget <= 0) {
                sample_new_goal(std::atan2(sh, ch), false);
                write_obs_and_amp();
            }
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
    float acc = hsum256(s0);
    for (; c < n; ++c) acc += a[c] * b[c];
    return acc;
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
        float s0 = b[r + 0] + hsum256(a0), s1 = b[r + 1] + hsum256(a1);
        float s2 = b[r + 2] + hsum256(a2), s3 = b[r + 3] + hsum256(a3);
        for (; c < cols; ++c) {
            const float xv = x[c];
            s0 += w0[c] * xv; s1 += w1[c] * xv; s2 += w2[c] * xv; s3 += w3[c] * xv;
        }
        if (apply_silu) { y[r] = silu(s0); y[r+1] = silu(s1); y[r+2] = silu(s2); y[r+3] = silu(s3); }
        else            { y[r] = s0;       y[r+1] = s1;       y[r+2] = s2;       y[r+3] = s3; }
    }
    for (; r < rows; ++r) {
        const float s = b[r] + dot_avx2(W + r * cols, x, cols);
        y[r] = apply_silu ? silu(s) : s;
    }
}

inline void mlp_forward_actor(const RolloutWeights& w, const float* raw_obs, float* norm_obs_out, float* mean_out) noexcept {
    for (int i = 0; i < kObsDim; ++i)
        norm_obs_out[i] = std::clamp((raw_obs[i] - w.obs_mean[i]) * w.obs_inv_std[i], -10.0f, 10.0f);
    alignas(32) float h1[kMaxHidden], h2[kMaxHidden];
    const int d1 = std::min(w.h1, kMaxHidden), d2 = std::min(w.h2, kMaxHidden);
    matvec_avx2_4row(w.aw0, w.ab0, norm_obs_out, h1, d1, kObsDim, true);
    matvec_avx2_4row(w.aw1, w.ab1, h1, h2, d2, d1, true);
    matvec_avx2_4row(w.aw2, w.ab2, h2, mean_out, kActDim, d2, false);
}

struct AmpContext {
    MjApi api;
    PersistentPool pool;
    std::vector<RefClip> clips;
    std::vector<AmpEnv> envs;
    int clip_lo = 6, clip_hi = 13;
    bool morph_rand = true;

    AmpContext(int n_envs, int n_threads) : pool(n_threads), envs(static_cast<size_t>(n_envs)) {}
    ~AmpContext() {
        for (auto& e : envs) {
            if (e.data) api.deleteData(e.data);
            if (e.model) api.deleteModel(e.model);
        }
    }
};

}  // namespace

extern "C" {

__declspec(dllexport) void* amp_create(
    const char* mujoco_dll_path, const char* xml_path, const char* clips_bin_path,
    int num_envs, int num_threads, int clip_lo, int clip_hi, int use_morph_rand, uint32_t seed)
{
    auto* ctx = new AmpContext(num_envs, num_threads);
    if (!ctx->api.load(mujoco_dll_path)) { delete ctx; return nullptr; }
    if (!load_phc_clips(clips_bin_path, ctx->clips) || ctx->clips.empty()) { delete ctx; return nullptr; }
    const int max_c = static_cast<int>(ctx->clips.size()) - 1;
    ctx->clip_lo = std::clamp(clip_lo, 0, max_c);
    ctx->clip_hi = (clip_hi < 0) ? max_c : std::clamp(clip_hi, ctx->clip_lo, max_c);
    ctx->morph_rand = (use_morph_rand != 0);

    char err[1024] = {};
    for (int i = 0; i < num_envs; ++i) {
        auto& e = ctx->envs[static_cast<size_t>(i)];
        e.rng.seed(seed + static_cast<uint32_t>(i) * 1009u + 97u);
        e.model = ctx->api.loadXML(xml_path, nullptr, err, sizeof(err));
        if (!e.model) { delete ctx; return nullptr; }
        e.data = ctx->api.makeData(e.model);
        for (int k = 0; k < kNumKpts; ++k) e.site_ids[static_cast<size_t>(k)] = ctx->api.name2id(e.model, mjOBJ_SITE, kKptSiteNames[k]);
        e.r_foot_bid = ctx->api.name2id(e.model, mjOBJ_BODY, "r_foot");
        e.l_foot_bid = ctx->api.name2id(e.model, mjOBJ_BODY, "l_foot");
        e.capture_base_model();
    }
    return ctx;
}

__declspec(dllexport) void amp_reset_all(void* handle) {
    auto* ctx = static_cast<AmpContext*>(handle);
    const int n = static_cast<int>(ctx->envs.size());
    ctx->pool.run([ctx, n](int tid, int nw) {
        const int beg = (n * tid) / nw, end = (n * (tid + 1)) / nw;
        for (int i = beg; i < end; ++i)
            ctx->envs[static_cast<size_t>(i)].reset(ctx->api, ctx->clips, ctx->clip_lo, ctx->clip_hi, ctx->morph_rand);
    });
}

__declspec(dllexport) void amp_collect_rollout(
    void* handle, const RolloutWeights* weights, int rollout_steps,
    float* raw_obs_out, float* norm_obs_out,
    float* amp_s_out, float* amp_sn_out,
    float* act_out, float* logp_out,
    float* task_rew_out, uint8_t* done_out,
    float* next_raw_obs_out, float* info4_out)
{
    auto* ctx = static_cast<AmpContext*>(handle);
    const int n = static_cast<int>(ctx->envs.size());
    const RolloutWeights w = *weights;

    float std_arr[kActDim];
    float log_std_sum = 0.0f;
    for (int j = 0; j < kActDim; ++j) {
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
            if (!env.has_cur_obs) env.reset(ctx->api, ctx->clips, ctx->clip_lo, ctx->clip_hi, ctx->morph_rand);

            for (int t = 0; t < rollout_steps; ++t) {
                const size_t tn = static_cast<size_t>(t) * n + i;
                std::memcpy(raw_obs_out + tn * kObsDim, env.cur_obs.data(), kObsDim * sizeof(float));
                std::memcpy(amp_s_out + tn * kAmpDim, env.cur_amp.data(), kAmpDim * sizeof(float));
                mlp_forward_actor(w, env.cur_obs.data(), norm_obs_out + tn * kObsDim, mean);

                float* a_ptr = act_out + tn * kActDim;
                float quad = 0.0f;
                for (int j = 0; j < kActDim; ++j) {
                    const float z = normal01(env.rng);
                    a_ptr[j] = mean[j] + std_arr[j] * z;
                    quad += z * z;
                }
                logp_out[tn] = logp_const - 0.5f * quad;

                env.step(ctx->api, ctx->clips, ctx->clip_lo, ctx->clip_hi, ctx->morph_rand,
                         a_ptr, amp_sn_out + tn * kAmpDim, task_rew_out[tn], done_out[tn], info4_out + tn * 4);
            }
            std::memcpy(next_raw_obs_out + static_cast<size_t>(i) * kObsDim, env.cur_obs.data(), kObsDim * sizeof(float));
        }
    });
}

__declspec(dllexport) void amp_destroy(void* handle) {
    delete static_cast<AmpContext*>(handle);
}

}  // extern "C"
