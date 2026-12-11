// High-throughput C++17 16-thread parallel MuJoCo Vectorized Environment DLL (v4: 32 DOF / 39 Act / 115 Obs)
// Neuromuscular & Biomechanical Architecture:
//   - 32-DOF Skeleton: 2-stage spine (lumbar + thorax X-Factor), wrists (r/l_wrist_y), toes (MTP), hip yaw
//   - Variable Impedance / Co-Contraction Control: 32 equilibrium joint targets + 7 muscle-group stiffness tones
//   - Biarticular Muscle Coupling (Hamstrings hip<->knee, Gastrocnemius knee<->ankle) for elastic energy transfer
//   - Asymmetric Neuromuscular Activation Dynamics (tau_act=15ms fast bracing, tau_deact=45ms smooth relaxation)
//   - Hill-Type MTG Force-Velocity Envelope (concentric velocity drop, eccentric 1.35x shock-absorption boost)
//   - Anticipatory Postural Adjustments (APA): +0.35s Lookahead Preview command [future_vx, future_vy]

#define WIN32_LEAN_AND_MEAN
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
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kJointDof = 32;
constexpr int kToneGroups = 7;
constexpr int kCmdDim = 14;    // 12 tactical/gait cmd + 2 APA (+0.35s lookahead preview vx, vy)
constexpr int kObsDim = 115;   // 10 root + 32 qpos + 32 qvel + 14 cmd + 1 ball + 16 spec + 3 fat + 7 tone
constexpr int kPrivDim = 24;   // v10 Asymmetric Actor-Critic privileged zero-delay physics state (GPU Critic only!)
constexpr int kActDim = 39;    // 32 equilibrium joint targets + 7 muscle-group stiffness tones
constexpr int kMaxHidden = 512;
constexpr int kMaxDelaySteps = 45;
constexpr int kPhysicsSubsteps = 2;
constexpr float kControlDt = 0.01f;
constexpr double kActEmaAlpha = 0.85;
constexpr double kToneAlphaAct   = 0.48;  // tau_act=15ms
constexpr double kToneAlphaDeact = 0.20;  // tau_deact=45ms

// Map each of the 32 joints to its anatomical muscle-tone group (0..6):
//  0: Core (lumbar 0..2, thorax 3..5, neck 6..7) | 1: R-Arm (8..12) | 2: L-Arm (13..17)
//  3: R-HipKnee (18..21) | 4: R-AnkleToe (22..24) | 5: L-HipKnee (25..28) | 6: L-AnkleToe (29..31)
constexpr std::array<int, kJointDof> kJointToToneGroup = {
    0, 0, 0,
    0, 0, 0,
    0, 0,
    1, 1, 1, 1, 1,
    2, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4,
    5, 5, 5, 5, 6, 6, 6
};

// Max physiological athletic joint angular velocity (rad/s) for Hill-type Force-Velocity curve
constexpr std::array<double, kJointDof> kJointVmax = {
    18.0, 18.0, 18.0,
    18.0, 18.0, 18.0,
    22.0, 22.0,
    26.0, 24.0, 26.0, 28.0, 32.0,
    26.0, 24.0, 26.0, 28.0, 32.0,
    24.0, 20.0, 20.0, 28.0, 26.0, 22.0, 26.0,
    24.0, 20.0, 20.0, 28.0, 26.0, 22.0, 26.0
};

// Hill-type Muscle Torque Generator (MTG) Force-Velocity multiplier:
//   - Concentric (tau * qvel > 0): force capacity drops smoothly with contraction speed
//   - Eccentric  (tau * qvel < 0): lengthening under load yields up to 1.35x shock-absorption force
inline double hill_fv_multiplier(double tau_des, double qvel, double vmax) noexcept {
    const double signed_v = ((tau_des >= 0.0) ? qvel : -qvel) / std::max(vmax, 1.0);
    if (signed_v >= 0.0) {
        const double v = std::min(signed_v, 0.90);
        return std::max(0.25, (1.0 - v) / (1.0 + 1.2 * v));
    } else {
        const double v = std::min(-signed_v, 2.0);
        return 1.0 + 0.35 * (v / (0.25 + v));
    }
}

// 32-DOF athletic ready stance:
//  0..2:   abdomen(z, y, x)
//  3..5:   chest(z, y, x)
//  6..7:   neck(yaw, pitch)
//  8..12:  r_arm(sh_y, sh_x, sh_z, elbow, wrist_y)
//  13..17: l_arm(sh_y, sh_x, sh_z, elbow, wrist_y)
//  18..24: r_leg(hip_y, hip_x, hip_z, knee, ankle_y, ankle_x, toe_y)
//  25..31: l_leg(hip_y, hip_x, hip_z, knee, ankle_y, ankle_x, toe_y)
constexpr std::array<double, kJointDof> kReadyQpos = {
    0.0, 0.03, 0.0,
    0.0, 0.02, 0.0,
    0.0, 0.0,
    -0.18, -0.12, 0.0, -0.58, 0.0,
    -0.18,  0.12, 0.0, -0.58, 0.0,
    -0.22, -0.07, 0.0, 0.42, -0.20,  0.07, 0.0,
    -0.22,  0.07, 0.0, 0.42, -0.20, -0.07, 0.0
};

// Dedicated baseball catcher low-squat stance (for task_mode == 6)
constexpr std::array<double, kJointDof> kCatcherQpos = {
    0.0, 0.16, 0.0,
    0.0, 0.10, 0.0,
    0.0, -0.18,
    -0.25, -0.18, 0.0, -0.85, 0.0,
    -0.55,  0.15, 0.0, -0.70, 0.0,
    -0.62, -0.14, 0.0, 1.22, -0.54,  0.10, 0.0,
    -0.62,  0.14, 0.0, 1.22, -0.54, -0.10, 0.0
};

// Reference PD gains for 80kg athlete (scaled by weight_kg / 80.0 and dynamic muscle tone)
constexpr std::array<double, kJointDof> kJointKp = {
    115.0, 155.0, 115.0,
    95.0,  120.0, 95.0,
    24.0,  24.0,
    50.0, 45.0, 32.0, 38.0, 18.0,
    50.0, 45.0, 32.0, 38.0, 18.0,
    205.0, 135.0, 75.0, 185.0, 135.0, 85.0, 75.0,
    205.0, 135.0, 75.0, 185.0, 135.0, 85.0, 75.0
};

constexpr std::array<double, kJointDof> kJointKd = {
    12.0, 16.0, 12.0,
    10.0, 12.5, 10.0,
    3.0,  3.0,
    5.0, 4.5, 3.2, 3.8, 1.8,
    5.0, 4.5, 3.2, 3.8, 1.8,
    20.0, 13.5, 7.5, 18.0, 13.5, 8.5, 6.5,
    20.0, 13.5, 7.5, 18.0, 13.5, 8.5, 6.5
};

constexpr std::array<double, kJointDof> kActionAngleScale = {
    0.55, 0.42, 0.35,
    0.55, 0.38, 0.30,
    1.00, 0.45,
    1.35, 0.95, 0.85, 1.10, 0.85,
    1.35, 0.95, 0.85, 1.10, 0.85,
    0.90, 0.42, 0.35, 1.00, 0.55, 0.32, 0.50,
    0.90, 0.42, 0.35, 1.00, 0.55, 0.32, 0.50
};

struct MjApi {
    HMODULE dll = nullptr;
    mjModel* (*loadXML)(const char*, const mjVFS*, char*, int) = nullptr;
    mjData*  (*makeData)(const mjModel*) = nullptr;
    void     (*deleteModel)(mjModel*) = nullptr;
    void     (*deleteData)(mjData*) = nullptr;
    void     (*resetData)(const mjModel*, mjData*) = nullptr;
    void     (*forward)(const mjModel*, mjData*) = nullptr;
    void     (*step)(const mjModel*, mjData*) = nullptr;
    int      (*name2id)(const mjModel*, int, const char*) = nullptr;

    bool load(const char* dll_path) {
        dll = LoadLibraryA(dll_path);
        if (!dll) return false;
        loadXML     = reinterpret_cast<decltype(loadXML)>(GetProcAddress(dll, "mj_loadXML"));
        makeData    = reinterpret_cast<decltype(makeData)>(GetProcAddress(dll, "mj_makeData"));
        deleteModel = reinterpret_cast<decltype(deleteModel)>(GetProcAddress(dll, "mj_deleteModel"));
        deleteData  = reinterpret_cast<decltype(deleteData)>(GetProcAddress(dll, "mj_deleteData"));
        resetData   = reinterpret_cast<decltype(resetData)>(GetProcAddress(dll, "mj_resetData"));
        forward     = reinterpret_cast<decltype(forward)>(GetProcAddress(dll, "mj_forward"));
        step        = reinterpret_cast<decltype(step)>(GetProcAddress(dll, "mj_step"));
        name2id     = reinterpret_cast<decltype(name2id)>(GetProcAddress(dll, "mj_name2id"));
        return loadXML && makeData && deleteModel && deleteData && resetData && forward && step && name2id;
    }

    ~MjApi() {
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

class PersistentPool {
public:
    explicit PersistentPool(int n) : n_(std::max(1, n)) {
        if (n_ <= 1) return;
        workers_.reserve(static_cast<size_t>(n_ - 1));
        for (int t = 1; t < n_; ++t) {
            workers_.emplace_back([this, t]() { loop(t); });
        }
    }
    ~PersistentPool() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++gen_;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) w.join();
    }
    void run(const std::function<void(int, int)>& fn) {
        if (n_ <= 1) { fn(0, 1); return; }
        {
            std::lock_guard<std::mutex> lk(mtx_);
            fn_ = &fn;
            rem_ = n_ - 1;
            ++gen_;
        }
        cv_start_.notify_all();
        fn(0, n_);
        std::unique_lock<std::mutex> lk(mtx_);
        cv_done_.wait(lk, [this]() { return rem_ == 0; });
    }
private:
    void loop(int tid) {
        uint64_t seen = 0;
        while (true) {
            const std::function<void(int, int)>* fn = nullptr;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_start_.wait(lk, [this, seen]() { return gen_ != seen; });
                seen = gen_;
                if (stop_) return;
                fn = fn_;
            }
            (*fn)(tid, n_);
            {
                std::lock_guard<std::mutex> lk(mtx_);
                if (--rem_ == 0) cv_done_.notify_one();
            }
        }
    }
    int n_ = 1;
    std::vector<std::thread> workers_;
    std::mutex mtx_;
    std::condition_variable cv_start_, cv_done_;
    const std::function<void(int, int)>* fn_ = nullptr;
    uint64_t gen_ = 0;
    int rem_ = 0;
    bool stop_ = false;
};

struct SingleEnv {
    mjModel* model = nullptr;
    mjData* data = nullptr;

    int glove_site = -1;
    int r_hand_site = -1;
    int bat_barrel_site = -1;
    int gaze_site = -1;
    int r_foot_site = -1;
    int l_foot_site = -1;
    int r_toe_site = -1;
    int l_toe_site = -1;
    std::array<double, kJointDof> gears{};

    // Player parameters (11 floats)
    float height_m = 1.80f;
    float weight_kg = 80.0f;
    float leg_length_ratio = 1.0f;
    float arm_strength = 1.0f;
    float grip_strength = 1.0f;
    float reaction_delay_ms = 165.0f;
    float fatigue_rate = 1.0f;
    float fatigue_recovery_rate = 1.0f;
    float stamina_capacity = 1.0f;
    float fatigue_torque_drop = 0.32f;
    float fatigue_delay_increase_ms = 48.0f;
    std::array<float, 16> spec_vec{};

    // Dynamic episode state
    int task_mode = 0;  // 0=fielding, 1=locomotion, 2=baserunning, 3=umpire, 4=pitching, 5=batting, 6=catching
    int umpire_call = 0;
    std::mt19937 rng;
    int step_count = 0;
    int catch_step = -1;
    int next_cmd_step = 150;
    float fatigue = 0.0f;
    bool has_ball = false;
    bool ball_thrown = false;
    bool cancel_throw = false;
    bool ever_caught = false;
    bool swung = false;
    double cmd_vel_xy[2] = {0.0, 0.0};
    double next_cmd_vel_xy[2] = {0.0, 0.0};
    double target_xy[2] = {0.0, 0.0};
    double throw_target_xy[2] = {12.0, 0.0};
    double strike_zone_pos[3] = {0.55, 0.0, 0.95};
    double gaze_dir_xy[2] = {1.0, 0.0};
    double throw_intent = 0.0;
    double relax_level = 0.2;
    double ep_return = 0.0;

    std::array<double, kJointDof> filt_act{};
    std::array<double, kJointDof> prev_act{};
    std::array<double, kJointDof> prev2_act{};
    std::array<double, kToneGroups> muscle_tone{};
    double prev_vz = 0.0;
    double prev_rf_xy[2] = {0.0, 0.0};
    double prev_lf_xy[2] = {0.0, 0.0};
    int drop_grace_steps = 0;
    double gait_phase = 0.0;

    std::array<std::array<double, kCmdDim>, kMaxDelaySteps> cmd_buf{};
    int buf_head = 0;
    std::array<float, kObsDim> cur_obs{};
    std::array<float, kPrivDim> cur_priv{};
    bool has_cur_obs = false;

    float uniform(float lo, float hi) {
        return std::uniform_real_distribution<float>(lo, hi)(rng);
    }

    double mass_scale() const noexcept {
        return std::clamp(static_cast<double>(weight_kg) / 80.0, 0.65, 1.60);
    }

    double effective_torque_scale() const noexcept {
        return std::max(0.35, 1.0 - static_cast<double>(fatigue) * static_cast<double>(fatigue_torque_drop));
    }

    double effective_delay_sec() const noexcept {
        const double ms = reaction_delay_ms + fatigue * fatigue_delay_increase_ms;
        return std::clamp(ms * 0.001, 0.05, static_cast<double>(kMaxDelaySteps - 1) * kControlDt);
    }

    void update_tactical_ai() noexcept {
        if (!has_ball) {
            const double bx = data->qpos[0], by = data->qpos[1];
            target_xy[0] = bx; target_xy[1] = by;
            const double dx = bx - data->qpos[7];
            const double dy = by - data->qpos[8];
            const double n = std::sqrt(dx * dx + dy * dy);
            if (n > 1e-4) { gaze_dir_xy[0] = dx / n; gaze_dir_xy[1] = dy / n; }
            throw_intent = 0.0;
            relax_level = 0.1;
            return;
        }
        const int elapsed = step_count - catch_step;
        if (elapsed < 35) {
            constexpr double inv_n = 1.0 / 0.9962429422585637;
            gaze_dir_xy[0] = 0.3 * inv_n;
            gaze_dir_xy[1] = 0.95 * inv_n;
            throw_intent = std::clamp(elapsed / 60.0, 0.0, 0.5);
            relax_level = 0.15;
        } else if (elapsed < 80) {
            const double dx = throw_target_xy[0] - data->qpos[7];
            const double dy = throw_target_xy[1] - data->qpos[8];
            const double n = std::max(std::sqrt(dx * dx + dy * dy), 1e-4);
            gaze_dir_xy[0] = dx / n; gaze_dir_xy[1] = dy / n;
            target_xy[0] = data->qpos[7]; target_xy[1] = data->qpos[8];
            const double t = (elapsed - 35) / 45.0;
            if (cancel_throw) {
                throw_intent = std::max(0.0, 0.55 * (1.0 - t));
                relax_level = 0.2 + 0.5 * t;
            } else {
                throw_intent = std::clamp(0.5 + 0.5 * t, 0.0, 1.0);
                relax_level = 0.05;
            }
        } else {
            throw_intent = cancel_throw ? 0.0 : 1.0;
            relax_level = cancel_throw ? 0.65 : 0.35;
        }
    }

    void sample_future_loco_vel(double ref_vx, double ref_vy, double out_xy[2]) {
        const double prev_spd = std::sqrt(ref_vx * ref_vx + ref_vy * ref_vy);
        if (task_mode == 2) {
            // v8 Baserunning: explosive sprint, banked base-rounding curve, leadoff shuffle, and base-stop braking
            const float u = uniform(0.0f, 1.0f);
            if (prev_spd > 1.5 && u < 0.12f) {
                out_xy[0] = 0.0; out_xy[1] = 0.0;  // Hard brake at the bag
            } else if (u < 0.22f) {
                out_xy[0] = static_cast<double>(uniform(-0.10f, 0.30f));
                const double side = (uniform(0.0f, 1.0f) < 0.5f) ? 1.0 : -1.0;
                out_xy[1] = side * static_cast<double>(uniform(0.45f, 0.95f));  // Leadoff shuffle
            } else if (u < 0.50f) {
                out_xy[0] = static_cast<double>(uniform(2.0f, 3.6f));
                const double side = (uniform(0.0f, 1.0f) < 0.5f) ? 1.0 : -1.0;
                out_xy[1] = side * static_cast<double>(uniform(0.45f, 0.90f));  // Banked base-rounding curve
            } else {
                out_xy[0] = static_cast<double>(uniform(2.1f, 4.2f));
                out_xy[1] = static_cast<double>(uniform(-0.35f, 0.35f));        // Full sprint
            }
            return;
        }
        // v9.1 Omnidirectional Athletic Locomotion:
        //   Covers Run->Backpedal reversal, L<->R lateral shuffle reversal, hard-brake stops, and walk/jog/run!
        const float u = uniform(0.0f, 1.0f);
        if (std::abs(ref_vy) > 0.35 && std::abs(ref_vx) < 0.35 && u < 0.35f) {
            // Direct Left <-> Right lateral shuffle reversal (infield agility!)
            out_xy[0] = static_cast<double>(uniform(-0.10f, 0.20f));
            const double rev_side = (ref_vy >= 0.0) ? -1.0 : 1.0;
            out_xy[1] = rev_side * static_cast<double>(uniform(0.45f, 1.00f));
        } else if (ref_vx > 0.55 && u < 0.22f) {
            // Direct Forward Run -> Backpedal reversal (outfield/infield retreat!)
            out_xy[0] = -static_cast<double>(uniform(0.45f, 1.05f));
            out_xy[1] = static_cast<double>(uniform(-0.25f, 0.25f));
        } else if ((prev_spd > 0.70 && u < 0.40f) || u < 0.20f) {
            out_xy[0] = 0.0; out_xy[1] = 0.0;
        } else if (prev_spd > 0.25 && u < 0.52f) {
            out_xy[0] = static_cast<double>(uniform(0.35f, 1.30f));
            const double sign_flip = (ref_vy >= 0.0) ? -1.0 : 1.0;
            out_xy[1] = sign_flip * static_cast<double>(uniform(0.30f, 0.65f));
        } else if (u < 0.66f) {
            // Pure lateral athletic shuffle (infield shading / leadoff)
            out_xy[0] = static_cast<double>(uniform(-0.15f, 0.25f));
            const double side = (uniform(0.0f, 1.0f) < 0.5f) ? 1.0 : -1.0;
            out_xy[1] = side * static_cast<double>(uniform(0.40f, 1.05f));
        } else if (u < 0.78f) {
            // Athletic backpedal (outfield/infield retreat while facing play)
            out_xy[0] = -static_cast<double>(uniform(0.35f, 1.15f));
            out_xy[1] = static_cast<double>(uniform(-0.35f, 0.35f));
        } else {
            // Forward walk / jog / athletic run continuum
            out_xy[0] = static_cast<double>(uniform(0.35f, 2.35f));
            out_xy[1] = static_cast<double>(uniform(-0.55f, 0.55f));
        }
    }

    void sample_locomotion_cmd(bool is_reset = false) {
        if (task_mode == 2) {
            if (is_reset) sample_future_loco_vel(0.0, 0.0, cmd_vel_xy);
            else { cmd_vel_xy[0] = next_cmd_vel_xy[0]; cmd_vel_xy[1] = next_cmd_vel_xy[1]; }
            sample_future_loco_vel(cmd_vel_xy[0], cmd_vel_xy[1], next_cmd_vel_xy);
            relax_level = 0.0;
            gaze_dir_xy[0] = 1.0; gaze_dir_xy[1] = 0.0;
            throw_intent = 0.0;
            next_cmd_step = step_count + static_cast<int>(uniform(180.0f, 320.0f));
            return;
        }
        if (task_mode == 3) {
            float r = uniform(0.0f, 1.0f);
            umpire_call = (r < 0.45f) ? 0 : ((r < 0.75f) ? 1 : 2);
            cmd_vel_xy[0] = 0.0; cmd_vel_xy[1] = 0.0;
            next_cmd_vel_xy[0] = 0.0; next_cmd_vel_xy[1] = 0.0;
            gaze_dir_xy[0] = static_cast<double>(uniform(0.6f, 1.0f));
            gaze_dir_xy[1] = static_cast<double>(uniform(-0.6f, 0.6f));
            const double gn = std::sqrt(gaze_dir_xy[0] * gaze_dir_xy[0] + gaze_dir_xy[1] * gaze_dir_xy[1]);
            gaze_dir_xy[0] /= gn; gaze_dir_xy[1] /= gn;
            throw_intent = (umpire_call == 1) ? 1.0 : ((umpire_call == 2) ? 0.5 : 0.0);
            relax_level = (umpire_call == 0) ? 0.4 : 0.05;
            next_cmd_step = step_count + static_cast<int>(uniform(120.0f, 220.0f));
            return;
        }
        if (is_reset) sample_future_loco_vel(0.0, 0.0, cmd_vel_xy);
        else { cmd_vel_xy[0] = next_cmd_vel_xy[0]; cmd_vel_xy[1] = next_cmd_vel_xy[1]; }
        sample_future_loco_vel(cmd_vel_xy[0], cmd_vel_xy[1], next_cmd_vel_xy);
        const double spd = std::sqrt(cmd_vel_xy[0] * cmd_vel_xy[0] + cmd_vel_xy[1] * cmd_vel_xy[1]);
        relax_level = (spd <= 0.15) ? 0.5 : 0.05;
        gaze_dir_xy[0] = 1.0; gaze_dir_xy[1] = 0.0;
        throw_intent = 0.0;
        next_cmd_step = step_count + static_cast<int>(uniform(120.0f, 220.0f));
    }

    std::array<double, kCmdDim> pack_raw_cmd() const noexcept {
        if (task_mode == 1 || task_mode == 2 || task_mode == 3) {
            const double cmd_spd = std::sqrt(cmd_vel_xy[0] * cmd_vel_xy[0] + cmd_vel_xy[1] * cmd_vel_xy[1]);
            double p_sin = 0.0, p_cos = 0.0;
            if (cmd_spd > 0.15) {
                p_sin = std::sin(gait_phase);
                p_cos = std::cos(gait_phase);
            }
            // APA Lookahead Preview: +0.35s for locomotion, +0.50s for high-speed baserunning bag approach!
            const int preview_steps = (task_mode == 2) ? 50 : 35;
            const bool preview_active = (next_cmd_step - step_count) <= preview_steps;
            const double fvx = preview_active ? next_cmd_vel_xy[0] : cmd_vel_xy[0];
            const double fvy = preview_active ? next_cmd_vel_xy[1] : cmd_vel_xy[1];
            return {
                p_sin, p_cos, 0.0,
                0.0, 0.0, 0.0,
                cmd_vel_xy[0], cmd_vel_xy[1],
                gaze_dir_xy[0], gaze_dir_xy[1],
                throw_intent, relax_level,
                fvx, fvy
            };
        }
        if (task_mode == 4) {
            const double t_rel = std::clamp((step_count - 40) / 90.0, 0.0, 1.0);
            return {t_rel, has_ball ? 1.0 : 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, throw_intent, relax_level, 0.0, 0.0};
        }
        const double* ppos = data->qpos + 7;
        const double* pquat = data->qpos + 10;
        const double* pvel = data->qvel + 6;
        const double* bpos = data->qpos;
        const double* bvel = data->qvel;

        double brpx, brpy, brpz, brvx, brvy, brvz, tx, ty, tz, gx, gy, gz;
        quat_rotate_inv(pquat, bpos[0] - ppos[0], bpos[1] - ppos[1], bpos[2] - ppos[2], brpx, brpy, brpz);
        quat_rotate_inv(pquat, bvel[0] - pvel[0], bvel[1] - pvel[1], bvel[2] - pvel[2], brvx, brvy, brvz);
        if (task_mode == 5) {
            return {brpx, brpy, brpz, brvx * 0.1, brvy * 0.1, brvz * 0.1,
                    strike_zone_pos[0], strike_zone_pos[1], 1.0, 0.0, throw_intent, relax_level, 0.0, 0.0};
        }
        if (task_mode == 6) {
            return {brpx, brpy, brpz, brvx * 0.1, brvy * 0.1, brvz * 0.1,
                    0.0, 0.0, 1.0, 0.0, throw_intent, relax_level, 0.0, 0.0};
        }
        quat_rotate_inv(pquat, target_xy[0] - ppos[0], target_xy[1] - ppos[1], 0.0, tx, ty, tz);
        quat_rotate_inv(pquat, gaze_dir_xy[0], gaze_dir_xy[1], 0.0, gx, gy, gz);
        const double gn = std::sqrt(gx * gx + gy * gy);
        if (gn > 1e-6) { gx /= gn; gy /= gn; }
        // APA preview for fielding: ball predicted XY in +0.35s
        const double pred_tx = std::clamp(tx + brvx * 0.35, -10.0, 10.0);
        const double pred_ty = std::clamp(ty + brvy * 0.35, -10.0, 10.0);
        return {
            brpx, brpy, brpz,
            brvx * 0.1, brvy * 0.1, brvz * 0.1,
            std::clamp(tx, -10.0, 10.0), std::clamp(ty, -10.0, 10.0),
            gx, gy,
            throw_intent, relax_level,
            pred_tx, pred_ty
        };
    }

    void write_obs(float* out) const noexcept {
        const double* ppos = data->qpos + 7;
        const double* pquat = data->qpos + 10;
        double pgx, pgy, pgz, lvx, lvy, lvz, avx, avy, avz;
        quat_rotate_inv(pquat, 0.0, 0.0, -1.0, pgx, pgy, pgz);
        quat_rotate_inv(pquat, data->qvel[6], data->qvel[7], data->qvel[8], lvx, lvy, lvz);
        quat_rotate_inv(pquat, data->qvel[9], data->qvel[10], data->qvel[11], avx, avy, avz);

        int idx = 0;
        out[idx++] = static_cast<float>(ppos[2]);
        out[idx++] = static_cast<float>(pgx);
        out[idx++] = static_cast<float>(pgy);
        out[idx++] = static_cast<float>(pgz);
        out[idx++] = static_cast<float>(lvx);
        out[idx++] = static_cast<float>(lvy);
        out[idx++] = static_cast<float>(lvz);
        out[idx++] = static_cast<float>(avx);
        out[idx++] = static_cast<float>(avy);
        out[idx++] = static_cast<float>(avz);

        for (int j = 0; j < kJointDof; ++j) out[idx++] = static_cast<float>(data->qpos[14 + j]);
        for (int j = 0; j < kJointDof; ++j) out[idx++] = static_cast<float>(data->qvel[12 + j] * 0.1);

        const int delay_steps = std::clamp(
            static_cast<int>(std::lround(effective_delay_sec() / kControlDt)),
            0, kMaxDelaySteps - 1);
        const int slot = (buf_head - delay_steps + kMaxDelaySteps) % kMaxDelaySteps;
        const auto& dcmd = cmd_buf[static_cast<size_t>(slot)];
        for (int c = 0; c < kCmdDim; ++c) out[idx++] = static_cast<float>(dcmd[static_cast<size_t>(c)]);

        out[idx++] = has_ball ? 1.0f : 0.0f;
        for (int s = 0; s < 16; ++s) out[idx++] = spec_vec[static_cast<size_t>(s)];
        out[idx++] = fatigue;
        out[idx++] = static_cast<float>(effective_torque_scale());
        out[idx++] = static_cast<float>(effective_delay_sec());
        // Append 7 current muscle stiffness/activation tones (proprioceptive tension feedback)
        for (int g = 0; g < kToneGroups; ++g) out[idx++] = static_cast<float>(muscle_tone[static_cast<size_t>(g)]);
    }

    void write_priv(float* out) const noexcept {
        // v10 Privileged zero-delay physics state (24 dims, fed ONLY to GPU Critic, zero C++ runtime cost!)
        const auto raw_c = pack_raw_cmd();
        int idx = 0;
        for (int c = 0; c < kCmdDim; ++c) out[idx++] = static_cast<float>(raw_c[static_cast<size_t>(c)]);
        const double rf_z = data->site_xpos[r_foot_site * 3 + 2];
        const double lf_z = data->site_xpos[l_foot_site * 3 + 2];
        const double rtz  = data->site_xpos[r_toe_site * 3 + 2];
        const double ltz  = data->site_xpos[l_toe_site * 3 + 2];
        out[idx++] = static_cast<float>(rf_z);
        out[idx++] = static_cast<float>(lf_z);
        out[idx++] = static_cast<float>(rtz);
        out[idx++] = static_cast<float>(ltz);
        out[idx++] = (rf_z < 0.022 || rtz < 0.018) ? 1.0f : 0.0f;
        out[idx++] = (lf_z < 0.022 || ltz < 0.018) ? 1.0f : 0.0f;
        double lvx, lvy, lvz, avx, avy, avz;
        quat_rotate_inv(data->qpos + 10, data->qvel[6], data->qvel[7], data->qvel[8], lvx, lvy, lvz);
        quat_rotate_inv(data->qpos + 10, data->qvel[9], data->qvel[10], data->qvel[11], avx, avy, avz);
        const double cam_yaw = 0.30 * (data->qvel[12 + 18] - data->qvel[12 + 25])
                             + 0.25 * (data->qvel[12 + 8]  - data->qvel[12 + 13])
                             + 0.55 * avz;
        out[idx++] = static_cast<float>(lvz);
        out[idx++] = static_cast<float>(avz);
        out[idx++] = static_cast<float>(cam_yaw);
        const double cue = (drop_grace_steps > 0)
            ? (static_cast<double>(drop_grace_steps) / 55.0)
            : -std::clamp(static_cast<double>(next_cmd_step - step_count) / 100.0, 0.0, 1.0);
        out[idx++] = static_cast<float>(cue);
    }

    void reset(const MjApi& api, float* obs_out) {
        api.resetData(model, data);
        const auto& init_q = (task_mode == 6) ? kCatcherQpos : kReadyQpos;
        for (int j = 0; j < kJointDof; ++j) {
            data->qpos[14 + j] = init_q[static_cast<size_t>(j)] + uniform(-0.015f, 0.015f);
        }
        api.forward(model, data);
        const double min_z = std::min({
            data->site_xpos[r_foot_site * 3 + 2],
            data->site_xpos[l_foot_site * 3 + 2],
            data->site_xpos[r_toe_site * 3 + 2],
            data->site_xpos[l_toe_site * 3 + 2]
        });
        data->qpos[9] -= (min_z - 0.002);

        // 26% compliant drop-landing drills in locomotion: drop from 0.12..0.30m under pure gravity
        // with 55-step elastic squat grace window for ultra-soft human toe->ankle->knee->hip absorption!
        drop_grace_steps = 0;
        if (task_mode == 1 && uniform(0.0f, 1.0f) < 0.26f) {
            data->qpos[9] += static_cast<double>(uniform(0.12f, 0.30f));
            data->qvel[6] = (uniform(0.0f, 1.0f) < 0.50f) ? 0.0 : static_cast<double>(uniform(0.0f, 0.7f));
            drop_grace_steps = 55;
        } else if (task_mode == 2 && uniform(0.0f, 1.0f) < 0.30f) {
            // Cross-module transition start: already in athletic stride (locomotion -> baserunning)
            data->qvel[6] = static_cast<double>(uniform(0.8f, 2.2f));
            data->qvel[7] = static_cast<double>(uniform(-0.25f, 0.25f));
        } else if (task_mode == 0 && uniform(0.0f, 1.0f) < 0.40f) {
            // v8 Cross-module transition start: omnidirectional in-motion fielder (charge, backpedal, lateral shuffle)
            data->qvel[6] = static_cast<double>(uniform(-0.45f, 1.05f));
            data->qvel[7] = static_cast<double>(uniform(-0.60f, 0.60f));
        }

        step_count = 0;
        catch_step = -1;
        gait_phase = 0.0;
        has_ball = false;
        ball_thrown = false;
        ever_caught = false;
        swung = false;
        ep_return = 0.0;
        filt_act.fill(0.0);
        prev_act.fill(0.0);
        prev2_act.fill(0.0);
        muscle_tone.fill(0.95);
        prev_vz = data->qvel[8];
        prev_rf_xy[0] = data->site_xpos[r_foot_site * 3 + 0];
        prev_rf_xy[1] = data->site_xpos[r_foot_site * 3 + 1];
        prev_lf_xy[0] = data->site_xpos[l_foot_site * 3 + 0];
        prev_lf_xy[1] = data->site_xpos[l_foot_site * 3 + 1];

        if (task_mode == 1 || task_mode == 2 || task_mode == 3) {
            data->qpos[0] = 20.0; data->qpos[1] = 20.0; data->qpos[2] = 0.05;
            data->qpos[3] = 1.0; data->qpos[4] = 0.0; data->qpos[5] = 0.0; data->qpos[6] = 0.0;
            for (int k = 0; k < 6; ++k) data->qvel[k] = 0.0;
            fatigue = uniform(0.0f, 0.65f);
            sample_locomotion_cmd(true);
        } else if (task_mode == 4) {
            fatigue = uniform(0.0f, 0.70f);
            has_ball = true; ever_caught = true;
            throw_intent = 0.0; relax_level = 0.15;
            api.forward(model, data);
            const double* hpos = data->site_xpos + r_hand_site * 3;
            data->qpos[0] = hpos[0]; data->qpos[1] = hpos[1]; data->qpos[2] = hpos[2];
            for (int k = 0; k < 6; ++k) data->qvel[k] = 0.0;
        } else if (task_mode == 5) {
            // v8 Full Strike-Zone Batting Coverage (high/low/inside/outside)
            fatigue = uniform(0.0f, 0.65f);
            throw_intent = 1.0; relax_level = 0.05;
            strike_zone_pos[0] = 0.45;
            strike_zone_pos[1] = static_cast<double>(uniform(-0.24f, 0.24f));
            strike_zone_pos[2] = static_cast<double>(uniform(0.66f, 1.20f));
            const double bx0 = 5.0;
            const double vx0 = -static_cast<double>(uniform(6.0f, 9.2f));
            const double t_arr = (bx0 - strike_zone_pos[0]) / (-vx0);
            const double bz0 = 1.15;
            const double vz0 = (strike_zone_pos[2] - bz0 + 0.5 * 9.81 * t_arr * t_arr) / t_arr;
            data->qpos[0] = bx0; data->qpos[1] = strike_zone_pos[1]; data->qpos[2] = bz0;
            data->qpos[3] = 1.0; data->qpos[4] = 0.0; data->qpos[5] = 0.0; data->qpos[6] = 0.0;
            data->qvel[0] = vx0; data->qvel[1] = 0.0; data->qvel[2] = vz0;
        } else if (task_mode == 6) {
            // v8 Catching: 75% strike-zone framing + 25% low dirt-pitch blocking
            fatigue = uniform(0.0f, 0.70f);
            cancel_throw = (uniform(0.0f, 1.0f) < 0.50f);
            throw_intent = 0.0; relax_level = 0.10;
            const double bx0 = 4.5;
            const double vx0 = -static_cast<double>(uniform(5.0f, 8.2f));
            const double t_arr = (bx0 - 0.38) / (-vx0);
            const double target_y = static_cast<double>(uniform(-0.32f, 0.32f));
            const bool low_dirt = (uniform(0.0f, 1.0f) < 0.25f);
            const double target_z = low_dirt
                ? static_cast<double>(uniform(0.26f, 0.52f))
                : static_cast<double>(uniform(0.56f, 1.04f));
            const double bz0 = 1.10;
            const double vz0 = (target_z - bz0 + 0.5 * 9.81 * t_arr * t_arr) / t_arr;
            data->qpos[0] = bx0; data->qpos[1] = target_y; data->qpos[2] = bz0;
            data->qpos[3] = 1.0; data->qpos[4] = 0.0; data->qpos[5] = 0.0; data->qpos[6] = 0.0;
            data->qvel[0] = vx0; data->qvel[1] = 0.0; data->qvel[2] = vz0;
        } else {
            // v8 Full-Play Fielding Variety: 35% low grounders, 40% chest line drives, 25% high pop-ups
            const float play_u = uniform(0.0f, 1.0f);
            const double bx0 = static_cast<double>(uniform(2.6f, 3.9f));
            const double by0 = static_cast<double>(uniform(-0.60f, 0.60f));
            double bz0 = 0.85;
            double vx0 = -static_cast<double>(uniform(2.2f, 3.1f));
            double target_y = static_cast<double>(uniform(-0.48f, 0.48f));
            double target_z = 0.90;
            if (play_u < 0.35f) {
                // Low grounder / short-hop requiring athletic knee/hip bend
                bz0 = 0.32;
                target_z = static_cast<double>(uniform(0.24f, 0.56f));
            } else if (play_u < 0.75f) {
                // Chest-high line drive
                bz0 = 0.90;
                target_z = static_cast<double>(uniform(0.68f, 1.18f));
            } else {
                // High pop-up / fly ball (slower horizontal speed, high arc)
                bz0 = 1.45;
                vx0 = -static_cast<double>(uniform(1.8f, 2.5f));
                target_z = static_cast<double>(uniform(1.18f, 1.50f));
            }
            const double t_arr = (bx0 - 0.35) / (-vx0);
            const double vy0 = (target_y - by0) / t_arr;
            const double vz0 = (target_z - bz0 + 0.5 * 9.81 * t_arr * t_arr) / t_arr;
            data->qpos[0] = bx0; data->qpos[1] = by0; data->qpos[2] = bz0;
            data->qpos[3] = 1.0; data->qpos[4] = 0.0; data->qpos[5] = 0.0; data->qpos[6] = 0.0;
            data->qvel[0] = vx0; data->qvel[1] = vy0; data->qvel[2] = vz0;
            fatigue = uniform(0.0f, 0.70f);
            cancel_throw = (uniform(0.0f, 1.0f) < 0.35f);
            throw_target_xy[0] = uniform(8.0f, 18.0f);
            throw_target_xy[1] = uniform(-6.0f, 6.0f);
        }

        api.forward(model, data);
        if (task_mode == 0) update_tactical_ai();
        const auto init_cmd = pack_raw_cmd();
        for (auto& slot : cmd_buf) slot = init_cmd;
        buf_head = 0;
        write_obs(cur_obs.data());
        write_priv(cur_priv.data());
        has_cur_obs = true;
        std::memcpy(obs_out, cur_obs.data(), kObsDim * sizeof(float));
    }

    void step(const MjApi& api, const float* act_in, int max_steps,
              float* obs_out, float& rew_out, uint8_t& done_out, float* info4_out) {
        std::array<double, kJointDof> act{};
        for (int j = 0; j < kJointDof; ++j) {
            const double raw_a = std::clamp(static_cast<double>(act_in[j]), -1.0, 1.0);
            filt_act[static_cast<size_t>(j)] =
                kActEmaAlpha * raw_a + (1.0 - kActEmaAlpha) * filt_act[static_cast<size_t>(j)];
            act[static_cast<size_t>(j)] = filt_act[static_cast<size_t>(j)];
        }
        // Asymmetric neuromuscular activation/deactivation for the 7 muscle-group stiffness tones
        // v7 range [0.42..1.54] gives ultra-soft 1.4-2.0g footstrikes without stand-to-walk buckling!
        double tone_basal = 0.0;
        for (int g = 0; g < kToneGroups; ++g) {
            const double raw_s = std::clamp(static_cast<double>(act_in[kJointDof + g]), -1.0, 1.0);
            const double tgt_tone = std::clamp(0.98 + 0.56 * raw_s, 0.42, 1.54);
            const double cur_tone = muscle_tone[static_cast<size_t>(g)];
            const double alpha = (tgt_tone >= cur_tone) ? kToneAlphaAct : kToneAlphaDeact;
            muscle_tone[static_cast<size_t>(g)] = cur_tone + alpha * (tgt_tone - cur_tone);
            tone_basal += muscle_tone[static_cast<size_t>(g)] * muscle_tone[static_cast<size_t>(g)];
        }
        const double t_scale = effective_torque_scale();
        const double m_scale = mass_scale();

        double conc_work_sum = 0.0;
        double ecc_work_sum = 0.0;
        for (int s = 0; s < kPhysicsSubsteps; ++s) {
            std::array<double, kJointDof> tau_arr{};
            for (int j = 0; j < kJointDof; ++j) {
                const int g = kJointToToneGroup[static_cast<size_t>(j)];
                const double tone = muscle_tone[static_cast<size_t>(g)];
                const double q_tgt = kReadyQpos[static_cast<size_t>(j)]
                                   + act[static_cast<size_t>(j)] * kActionAngleScale[static_cast<size_t>(j)];
                const double kp = kJointKp[static_cast<size_t>(j)] * m_scale * tone;
                const double kd = kJointKd[static_cast<size_t>(j)] * m_scale * std::sqrt(tone);
                tau_arr[static_cast<size_t>(j)] = kp * (q_tgt - data->qpos[14 + j]) - kd * data->qvel[12 + j];
            }
            // Biarticular Muscle Coupling (Hamstrings hip_y<->knee & Gastrocnemius knee<->ankle_y)
            // Transfers impact shock & push-off elastic energy across adjacent leg joints!
            constexpr int leg_bases[2] = {18, 25};
            constexpr int hk_groups[2] = {3, 5};
            constexpr int at_groups[2] = {4, 6};
            for (int side = 0; side < 2; ++side) {
                const int b = leg_bases[side];  // hip_y=b+0, knee=b+3, ankle_y=b+4
                const double t_hk = muscle_tone[static_cast<size_t>(hk_groups[side])];
                const double t_at = muscle_tone[static_cast<size_t>(at_groups[side])];
                const double dq_hip = data->qpos[14 + b] - kReadyQpos[static_cast<size_t>(b)];
                const double dq_kn  = data->qpos[14 + b + 3] - kReadyQpos[static_cast<size_t>(b + 3)];
                const double dq_an  = data->qpos[14 + b + 4] - kReadyQpos[static_cast<size_t>(b + 4)];
                const double qv_hip = data->qvel[12 + b];
                const double qv_kn  = data->qvel[12 + b + 3];
                const double qv_an  = data->qvel[12 + b + 4];
                // Hamstrings: hip extension + knee flexion coupling
                const double tau_ham = (20.0 * m_scale * t_hk) * (dq_hip - dq_kn)
                                     + (1.8 * m_scale * std::sqrt(t_hk)) * (qv_hip - qv_kn);
                tau_arr[static_cast<size_t>(b)]     -= tau_ham;
                tau_arr[static_cast<size_t>(b + 3)] += tau_ham;
                // Gastrocnemius: knee flexion + ankle plantarflexion coupling
                const double tau_gas = (16.0 * m_scale * t_at) * (dq_kn + dq_an)
                                     + (1.5 * m_scale * std::sqrt(t_at)) * (qv_kn + qv_an);
                tau_arr[static_cast<size_t>(b + 3)] -= tau_gas;
                tau_arr[static_cast<size_t>(b + 4)] -= tau_gas;
            }
            for (int j = 0; j < kJointDof; ++j) {
                const double qv = data->qvel[12 + j];
                const double tau_des = tau_arr[static_cast<size_t>(j)];
                const double fv = hill_fv_multiplier(tau_des, qv, kJointVmax[static_cast<size_t>(j)]);
                const double max_ctrl = t_scale * fv;
                const double ctrl_u = std::clamp(tau_des / gears[static_cast<size_t>(j)], -max_ctrl, max_ctrl);
                data->ctrl[j] = ctrl_u;
                const double pwr = (ctrl_u * gears[static_cast<size_t>(j)]) * qv;
                if (pwr >= 0.0) conc_work_sum += pwr;
                else ecc_work_sum += (-pwr);
            }
            api.step(model, data);
        }
        ++step_count;

        // Asymmetric physiological metabolic fatigue update (eccentric work costs ~0.35x of concentric)
        const double metab_rate = (conc_work_sum + 0.35 * ecc_work_sum) / (kPhysicsSubsteps * kJointDof * 120.0);
        const double f_gain = (metab_rate * 0.0022 + 0.00015 * (tone_basal / kToneGroups)) * fatigue_rate / stamina_capacity;
        const double f_rec = 0.0008 * relax_level * fatigue_recovery_rate;
        fatigue = static_cast<float>(std::clamp(static_cast<double>(fatigue) + f_gain - f_rec, 0.0, 1.0));

        // Common smoothness, jerk, metabolic & impact-shock terms
        double act_sq = 0.0, smooth_sq = 0.0, jerk_sq = 0.0;
        for (int j = 0; j < kJointDof; ++j) {
            const double a = act[static_cast<size_t>(j)];
            const double p1 = prev_act[static_cast<size_t>(j)];
            const double p2 = prev2_act[static_cast<size_t>(j)];
            act_sq += a * a;
            smooth_sq += (a - p1) * (a - p1);
            jerk_sq += (a - 2.0 * p1 + p2) * (a - 2.0 * p1 + p2);
            prev2_act[static_cast<size_t>(j)] = p1;
            prev_act[static_cast<size_t>(j)] = a;
        }
        // Impact shock penalty: strongly penalize abrupt upward pelvis acceleration spikes (hard stiff landings)
        const double cur_vz = data->qvel[8];
        const double impact_dvz = std::max(0.0, cur_vz - prev_vz);
        prev_vz = cur_vz;
        if (drop_grace_steps > 0) --drop_grace_steps;
        const double excess_shock = std::max(0.0, impact_dvz - 0.12);
        const double shock_pen = 0.35 * impact_dvz * impact_dvz + 0.90 * excess_shock * excess_shock;

        // Anti-foot-skating penalty: planted feet (z < 0.018m) must stay firmly anchored on turf
        const double rfx = data->site_xpos[r_foot_site * 3 + 0], rfy = data->site_xpos[r_foot_site * 3 + 1];
        const double lfx = data->site_xpos[l_foot_site * 3 + 0], lfy = data->site_xpos[l_foot_site * 3 + 1];
        const double rf_z = data->site_xpos[r_foot_site * 3 + 2], lf_z = data->site_xpos[l_foot_site * 3 + 2];
        double slip_sq = 0.0;
        if (rf_z < 0.018) {
            const double vx = (rfx - prev_rf_xy[0]) / kControlDt, vy = (rfy - prev_rf_xy[1]) / kControlDt;
            slip_sq += vx * vx + vy * vy;
        }
        if (lf_z < 0.018) {
            const double vx = (lfx - prev_lf_xy[0]) / kControlDt, vy = (lfy - prev_lf_xy[1]) / kControlDt;
            slip_sq += vx * vx + vy * vy;
        }
        prev_rf_xy[0] = rfx; prev_rf_xy[1] = rfy;
        prev_lf_xy[0] = lfx; prev_lf_xy[1] = lfy;
        const double skate_pen = 0.08 * std::min(slip_sq, 6.0);

        const double e_pen = (0.015 + 0.04 * relax_level) * (act_sq / kJointDof)
                           + 0.015 * metab_rate
                           + (0.005 + 0.015 * relax_level) * (tone_basal / kToneGroups);
        const double s_pen = 0.05 * (smooth_sq / kJointDof) + 0.03 * (jerk_sq / kJointDof) + shock_pen + skate_pen;

        bool finite = true;
        for (int k = 0; k < model->nq; ++k) {
            if (!std::isfinite(data->qpos[k])) { finite = false; break; }
        }

        const double pz = data->qpos[9];
        double pgx, pgy, pgz, lvx, lvy, lvz, avx, avy, avz;
        quat_rotate_inv(data->qpos + 10, 0.0, 0.0, -1.0, pgx, pgy, pgz);
        quat_rotate_inv(data->qpos + 10, data->qvel[6], data->qvel[7], data->qvel[8], lvx, lvy, lvz);
        quat_rotate_inv(data->qpos + 10, data->qvel[9], data->qvel[10], data->qvel[11], avx, avy, avz);

        // Head world-frame stabilization & gaze alignment
        const double* gmat = data->site_xmat + gaze_site * 9;
        const double head_up_z = gmat[8];      // 1.0 = head perfectly level horizontally
        const double head_fwd_x = gmat[0], head_fwd_y = gmat[3];
        const double hfn = std::max(std::sqrt(head_fwd_x * head_fwd_x + head_fwd_y * head_fwd_y), 1e-6);
        const double gaze_align = std::max(0.0, (head_fwd_x * gaze_dir_xy[0] + head_fwd_y * gaze_dir_xy[1]) / hfn);
        const double head_stab_g = std::exp(-10.0 * (1.0 - std::clamp(head_up_z, -1.0, 1.0))) * (0.4 + 0.6 * gaze_align);

        // --- TASK 1 & 2: LOCOMOTION & BASERUNNING ---
        if (task_mode == 1 || task_mode == 2) {
            if (step_count >= next_cmd_step) sample_locomotion_cmd();
            const double cmd_spd_pre = std::sqrt(cmd_vel_xy[0] * cmd_vel_xy[0] + cmd_vel_xy[1] * cmd_vel_xy[1]);
            if (cmd_spd_pre > 0.15) {
                // v10 Froude speed-adaptive continuous gait frequency (no discontinuous phase jumps!)
                const double gait_freq = 1.10 + 0.30 * std::clamp(cmd_spd_pre, 0.0, 3.5);
                gait_phase = std::fmod(gait_phase + 2.0 * 3.141592653589793 * gait_freq * kControlDt, 2.0 * 3.141592653589793);
            }
            buf_head = (buf_head + 1) % kMaxDelaySteps;
            cmd_buf[static_cast<size_t>(buf_head)] = pack_raw_cmd();

            const double dvx = lvx - cmd_vel_xy[0];
            const double dvy = lvy - cmd_vel_xy[1];
            const double vel_err2 = dvx * dvx + dvy * dvy;
            const double cmd_spd = cmd_spd_pre;

            const double tgt_z = (task_mode == 2 ? 0.83 : 0.86) * (height_m / 1.80) * leg_length_ratio;
            // During drop-landing grace window, allow deep elastic knee-hip squat without height penalty!
            const double z_err = (drop_grace_steps > 0 && pz < tgt_z) ? 0.0 : (pz - tgt_z);
            const double posture_gate = std::exp(-10.0 * (pgx * pgx + pgy * pgy))
                                      * std::exp(-14.0 * z_err * z_err);
            const double vel_track = std::exp((task_mode == 2 ? -0.8 : -2.2) * vel_err2);

            // Heel-to-Toe & alternating stride biomechanics + anti-scissor foot spacing
            const double rx = data->site_xpos[r_foot_site * 3 + 0] - data->qpos[7];
            const double lx = data->site_xpos[l_foot_site * 3 + 0] - data->qpos[7];
            const double ry = data->site_xpos[r_foot_site * 3 + 1] - data->qpos[8];
            const double ly = data->site_xpos[l_foot_site * 3 + 1] - data->qpos[8];
            const double rz = data->site_xpos[r_foot_site * 3 + 2];
            const double lz = data->site_xpos[l_foot_site * 3 + 2];
            const double rtz = data->site_xpos[r_toe_site * 3 + 2];
            const double ltz = data->site_xpos[l_toe_site * 3 + 2];
            // Toe joint angles (index 24 = r_toe_y, 31 = l_toe_y): negative = dorsiflexion during push-off
            const double r_toe_q = data->qpos[14 + 24];
            const double l_toe_q = data->qpos[14 + 31];
            // Healthy lateral foot spacing (ly - ry ≈ 0.22m; suppresses scissoring or wide waddle)
            const double foot_sep = ly - ry;
            const double foot_sep_g = std::exp(-14.0 * (foot_sep - 0.22) * (foot_sep - 0.22));

            double gait_r = 0.0;
            if (cmd_spd > 0.15) {
                const double phase = std::sin(gait_phase);
                const double tgt_lift = (task_mode == 2) ? 0.14 : 0.095;
                // Omnidirectional stride projection along command direction (supports forward, backpedal, lateral shuffle!)
                const double ux = cmd_vel_xy[0] / cmd_spd;
                const double uy = cmd_vel_xy[1] / cmd_spd;
                const double r_proj = rx * ux + ry * uy;
                const double l_proj = lx * ux + ly * uy;
                if (phase >= 0.0) {
                    const double swing_r = std::exp(-95.0 * (rz - tgt_lift) * (rz - tgt_lift));
                    const double stance_l = std::exp(-160.0 * ltz * ltz);
                    const double toe_push = std::exp(-3.5 * (l_toe_q - (-0.30)) * (l_toe_q - (-0.30)));
                    const double stride_r = std::clamp((r_proj - l_proj) * 1.6, -0.3, 0.8);
                    gait_r = 1.0 * swing_r * stance_l + 0.55 * toe_push + 0.55 * stride_r + 0.25 * foot_sep_g;
                } else {
                    const double swing_l = std::exp(-95.0 * (lz - tgt_lift) * (lz - tgt_lift));
                    const double stance_r = std::exp(-160.0 * rtz * rtz);
                    const double toe_push = std::exp(-3.5 * (r_toe_q - (-0.30)) * (r_toe_q - (-0.30)));
                    const double stride_l = std::clamp((l_proj - r_proj) * 1.6, -0.3, 0.8);
                    gait_r = 1.0 * swing_l * stance_r + 0.55 * toe_push + 0.55 * stride_l + 0.25 * foot_sep_g;
                }
            } else {
                // Crisp athletic stand: both heels & toes planted, zero joint velocity
                double qv_sq = 0.0;
                for (int j = 0; j < kJointDof; ++j) qv_sq += data->qvel[12 + j] * data->qvel[12 + j];
                const double still_j = std::exp(-0.30 * (qv_sq / kJointDof));
                const double flat_feet = std::exp(-150.0 * (rz * rz + lz * lz + rtz * rtz + ltz * ltz));
                gait_r = 1.4 * flat_feet * still_j * (0.5 + 0.5 * foot_sep_g);
            }

            // Pre-landing feed-forward extension & compliance cue when airborne:
            // extend ankles/toes toward ground & soften leg stiffness before impact!
            double air_prep_r = 0.0;
            if (rz > 0.035 && lz > 0.035) {
                const double r_ank = data->qpos[14 + 22], l_ank = data->qpos[14 + 29];
                const double ext_q = std::exp(-4.5 * ((r_ank - 0.28) * (r_ank - 0.28) + (l_ank - 0.28) * (l_ank - 0.28)));
                const double leg_tone_avg = 0.25 * (muscle_tone[3] + muscle_tone[4] + muscle_tone[5] + muscle_tone[6]);
                const double soft_q = std::exp(-4.0 * (leg_tone_avg - 0.45) * (leg_tone_avg - 0.45));
                air_prep_r = 0.75 * ext_q + 0.45 * soft_q;
            }

            // Velocity-proportional natural athletic torso lean (forward when running forward, slight upright/forward brace on backpedal)
            const double des_lean = 0.04 + std::clamp(cmd_vel_xy[0] * 0.075, -0.04, 0.22);
            const double des_bank = (task_mode == 2) ? std::clamp(-cmd_vel_xy[1] * 0.22, -0.14, 0.14) : 0.0;
            const double abd_z = data->qpos[14 + 0];
            const double abd_y = data->qpos[14 + 1] - des_lean * 0.55;
            const double abd_x = data->qpos[14 + 2] - des_bank * 0.55;
            const double ch_z  = data->qpos[14 + 3];
            const double ch_y  = data->qpos[14 + 4] - des_lean * 0.45;
            const double ch_x  = data->qpos[14 + 5] - des_bank * 0.45;
            const double neck_y = data->qpos[14 + 6];
            const double neck_p = data->qpos[14 + 7] + des_lean * 0.6;
            const double torso_err2 = abd_z * abd_z + 2.2 * abd_y * abd_y + 1.6 * abd_x * abd_x
                                    + 0.8 * ch_z * ch_z + 2.0 * ch_y * ch_y + 1.5 * ch_x * ch_x
                                    + neck_y * neck_y + 2.5 * neck_p * neck_p;
            const double torso_g = std::exp(-2.6 * torso_err2);

            // Dynamic athletic contralateral arm swing (r_arm 8..12, l_arm 13..17)
            const double arm_amp = std::clamp(0.18 + 0.16 * cmd_spd, 0.0, 0.65);
            const double des_elb = (cmd_spd > 0.15) ? -1.15 : -0.58;
            double r_sh_tgt = -0.18, l_sh_tgt = -0.18;
            if (cmd_spd > 0.15) {
                const double phase = std::sin(gait_phase);
                r_sh_tgt = -0.15 + arm_amp * phase;
                l_sh_tgt = -0.15 - arm_amp * phase;
            }
            const double arm_err2 =
                (data->qpos[14 + 8]  - r_sh_tgt) * (data->qpos[14 + 8]  - r_sh_tgt) +
                (data->qpos[14 + 9]  - (-0.12))  * (data->qpos[14 + 9]  - (-0.12)) +
                data->qpos[14 + 10] * data->qpos[14 + 10] +
                0.6 * (data->qpos[14 + 11] - des_elb) * (data->qpos[14 + 11] - des_elb) +
                (data->qpos[14 + 13] - l_sh_tgt) * (data->qpos[14 + 13] - l_sh_tgt) +
                (data->qpos[14 + 14] - 0.12)     * (data->qpos[14 + 14] - 0.12) +
                data->qpos[14 + 15] * data->qpos[14 + 15] +
                0.6 * (data->qpos[14 + 16] - des_elb) * (data->qpos[14 + 16] - des_elb);
            const double arm_g = std::exp(-1.5 * arm_err2);
            const double form_mult = 0.30 + 0.30 * torso_g + 0.20 * arm_g + 0.20 * head_stab_g;

            double stand_pose_r = 0.0;
            if (cmd_spd <= 0.15) {
                double leg_err2 = 0.0;
                for (int j = 18; j < kJointDof; ++j) {
                    const double dj = data->qpos[14 + j] - kReadyQpos[static_cast<size_t>(j)];
                    leg_err2 += dj * dj;
                }
                stand_pose_r = 1.0 * std::exp(-2.0 * leg_err2) * form_mult;
            }

            // Suppress penguin-like roll wobble, excessive vertical bounce, and excess Centroidal Angular Momentum (CAM)
            const double angvel_pen = 0.20 * (avx * avx + avy * avy + 0.4 * avz * avz);
            const double vz_pen = 0.22 * (lvz * lvz);
            const double cam_yaw = 0.30 * (data->qvel[12 + 18] - data->qvel[12 + 25])
                                 + 0.25 * (data->qvel[12 + 8]  - data->qvel[12 + 13])
                                 + 0.55 * avz;
            const double cam_pen = 0.06 * std::min(cam_yaw * cam_yaw, 16.0);

            double reward = (3.8 * vel_track + 1.2 * gait_r + stand_pose_r + air_prep_r) * posture_gate * form_mult
                          - angvel_pen - vz_pen - cam_pen - e_pen - s_pen;
            reward = std::max(0.0, reward);

            const bool fallen = (pz < 0.54 * tgt_z) || (-pgz < (task_mode == 2 ? 0.76 : 0.82)) || !finite;
            if (fallen) reward -= 8.0;
            const bool done = fallen || (step_count >= max_steps);
            ep_return += reward;
            rew_out = static_cast<float>(reward);
            done_out = done ? 1 : 0;
            if (done) {
                info4_out[0] = static_cast<float>(step_count);
                info4_out[1] = static_cast<float>(ep_return);
                info4_out[2] = static_cast<float>(std::sqrt(vel_err2));
                info4_out[3] = fallen ? 0.0f : 1.0f;
                reset(api, obs_out);
            } else {
                info4_out[0] = 0.0f; info4_out[1] = 0.0f; info4_out[2] = 0.0f; info4_out[3] = 0.0f;
                write_obs(cur_obs.data());
                write_priv(cur_priv.data());
                has_cur_obs = true;
                std::memcpy(obs_out, cur_obs.data(), kObsDim * sizeof(float));
            }
            return;
        }

        // --- TASK 3: UMPIRE ---
        if (task_mode == 3) {
            if (step_count >= next_cmd_step) sample_locomotion_cmd();
            buf_head = (buf_head + 1) % kMaxDelaySteps;
            cmd_buf[static_cast<size_t>(buf_head)] = pack_raw_cmd();
            const double tgt_z = 0.86 * (height_m / 1.80) * leg_length_ratio;
            const double posture_gate = std::exp(-12.0 * (pgx * pgx + pgy * pgy))
                                      * std::exp(-16.0 * (pz - tgt_z) * (pz - tgt_z));
            double r_shy = -0.15, r_shx = -0.12, r_elb = -0.55;
            double l_shy = -0.15, l_shx =  0.12, l_elb = -0.55;
            if (umpire_call == 1) { r_shy = -1.35; r_shx = -0.25; r_elb = -0.95; }
            else if (umpire_call == 2) { r_shy = -0.40; r_shx = -1.25; r_elb = -0.15; l_shy = -0.40; l_shx = 1.25; l_elb = -0.15; }
            const double pose_err2 =
                (data->qpos[14 + 8]  - r_shy) * (data->qpos[14 + 8]  - r_shy) +
                (data->qpos[14 + 9]  - r_shx) * (data->qpos[14 + 9]  - r_shx) +
                (data->qpos[14 + 11] - r_elb) * (data->qpos[14 + 11] - r_elb) +
                (data->qpos[14 + 13] - l_shy) * (data->qpos[14 + 13] - l_shy) +
                (data->qpos[14 + 14] - l_shx) * (data->qpos[14 + 14] - l_shx) +
                (data->qpos[14 + 16] - l_elb) * (data->qpos[14 + 16] - l_elb);
            const double call_r = 2.6 * std::exp(-1.2 * pose_err2);
            const double still_r = 1.2 * std::exp(-3.0 * (lvx * lvx + lvy * lvy));
            double reward = std::max(0.0, (call_r + still_r + 1.0 * head_stab_g) * posture_gate - e_pen - s_pen);
            const bool fallen = (pz < 0.65 * tgt_z) || (-pgz < 0.82) || !finite;
            if (fallen) reward -= 8.0;
            const bool done = fallen || (step_count >= max_steps);
            ep_return += reward; rew_out = static_cast<float>(reward); done_out = done ? 1 : 0;
            if (done) {
                info4_out[0] = static_cast<float>(step_count); info4_out[1] = static_cast<float>(ep_return);
                info4_out[2] = static_cast<float>(std::sqrt(pose_err2)); info4_out[3] = fallen ? 0.0f : 1.0f;
                reset(api, obs_out);
            } else {
                info4_out[0] = 0.0f; info4_out[1] = 0.0f; info4_out[2] = 0.0f; info4_out[3] = 0.0f;
                write_obs(cur_obs.data()); write_priv(cur_priv.data()); has_cur_obs = true; std::memcpy(obs_out, cur_obs.data(), kObsDim * sizeof(float));
            }
            return;
        }

        // --- TASK 4: PITCHING ---
        if (task_mode == 4) {
            throw_intent = std::clamp((step_count - 40) / 80.0, 0.0, 1.0);
            relax_level = ball_thrown ? 0.35 : 0.05;
            const double* hpos = data->site_xpos + r_hand_site * 3;
            double release_bonus = 0.0;
            if (has_ball && !ball_thrown) {
                data->qpos[0] = hpos[0]; data->qpos[1] = hpos[1]; data->qpos[2] = hpos[2];
                for (int k = 0; k < 6; ++k) data->qvel[k] = 0.0;
                if (step_count >= 120) {
                    ball_thrown = true; has_ball = false;
                    // X-Factor kinetic chain: lumbar + thorax + shoulder + wrist snap!
                    const double fwd_twist = std::max(0.0, -data->qvel[12 + 0])
                                           + std::max(0.0, -data->qvel[12 + 3])
                                           + std::max(0.0, -data->qvel[12 + 8])
                                           + 0.35 * std::max(0.0, -data->qvel[12 + 12]);
                    const double spd = (25.0 + 1.6 * std::clamp(fwd_twist, 0.0, 8.0)) * arm_strength * t_scale;
                    data->qvel[0] = spd; data->qvel[1] = uniform(-0.6f, 0.6f); data->qvel[2] = 0.5;
                    release_bonus = 25.0 + 2.8 * std::clamp(fwd_twist, 0.0, 8.0);
                }
            }
            buf_head = (buf_head + 1) % kMaxDelaySteps;
            cmd_buf[static_cast<size_t>(buf_head)] = pack_raw_cmd();
            const double tgt_z = 0.84 * (height_m / 1.80) * leg_length_ratio;
            const double posture_gate = std::exp(-8.0 * (pgx * pgx + pgy * pgy)) * std::exp(-10.0 * (pz - tgt_z) * (pz - tgt_z));
            double phase_r = 0.0;
            if (step_count < 60) {
                const double lz = data->site_xpos[l_foot_site * 3 + 2];
                const double r_hip_yaw = data->qpos[14 + 20];
                const double x_factor = data->qpos[14 + 0] + data->qpos[14 + 3];
                phase_r = 1.8 * std::exp(-22.0 * (lz - 0.24) * (lz - 0.24))
                        + 1.0 * std::exp(-2.0 * (x_factor - 0.55) * (x_factor - 0.55))
                        + 0.5 * std::exp(-4.0 * (r_hip_yaw - (-0.22)) * (r_hip_yaw - (-0.22)));
            } else if (step_count < 120) {
                const double r_toe_q = data->qpos[14 + 24];
                const double toe_drive = std::exp(-3.5 * (r_toe_q - (-0.30)) * (r_toe_q - (-0.30)));
                // v8 Front-leg brace at stride foot contact (step >= 90)
                const double lf_z = data->site_xpos[l_foot_site * 3 + 2];
                const double front_brace = (step_count >= 90)
                    ? (0.50 * std::exp(-120.0 * lf_z * lf_z) * std::exp(-3.0 * (data->qpos[14 + 28] - 0.35) * (data->qpos[14 + 28] - 0.35)))
                    : 0.0;
                phase_r = 1.1 * std::clamp(data->qvel[6], 0.0, 2.2)
                        + 0.50 * std::clamp(-data->qvel[12 + 0], 0.0, 6.0)
                        + 0.50 * std::clamp(-data->qvel[12 + 3], 0.0, 6.0)
                        + 0.45 * std::clamp(-data->qvel[12 + 8], 0.0, 6.5)
                        + 0.25 * std::clamp(-data->qvel[12 + 12], 0.0, 8.0)
                        + 0.45 * toe_drive + front_brace;
            } else {
                phase_r = 1.8 * std::exp(-1.5 * (data->qvel[6] * data->qvel[6] + data->qvel[7] * data->qvel[7]));
            }
            double reward = std::max(0.0, (0.6 + phase_r + 0.6 * head_stab_g) * posture_gate + release_bonus - e_pen - s_pen);
            const bool fallen = (pz < 0.62 * tgt_z) || (-pgz < 0.72) || !finite;
            if (fallen) reward -= 8.0;
            const bool done = fallen || (step_count >= 240);
            ep_return += reward; rew_out = static_cast<float>(reward); done_out = done ? 1 : 0;
            if (done) {
                info4_out[0] = static_cast<float>(step_count); info4_out[1] = static_cast<float>(ep_return);
                info4_out[2] = ball_thrown ? 1.0f : 0.0f; info4_out[3] = fallen ? 0.0f : 1.0f;
                reset(api, obs_out);
            } else {
                info4_out[0] = 0.0f; info4_out[1] = 0.0f; info4_out[2] = 0.0f; info4_out[3] = 0.0f;
                write_obs(cur_obs.data()); write_priv(cur_priv.data()); has_cur_obs = true; std::memcpy(obs_out, cur_obs.data(), kObsDim * sizeof(float));
            }
            return;
        }

        // --- TASK 5: BATTING ---
        if (task_mode == 5) {
            buf_head = (buf_head + 1) % kMaxDelaySteps;
            cmd_buf[static_cast<size_t>(buf_head)] = pack_raw_cmd();
            const double tgt_z = 0.84 * (height_m / 1.80) * leg_length_ratio;
            const double posture_gate = std::exp(-8.0 * (pgx * pgx + pgy * pgy)) * std::exp(-10.0 * (pz - tgt_z) * (pz - tgt_z));
            const double* bpos = data->qpos;
            const double* hpos = data->site_xpos + r_hand_site * 3;
            const double ball_dx = bpos[0] - data->qpos[7];
            double contact_bonus = 0.0, swing_r = 0.0;
            if (swung) {
                // Balanced follow-through after solid contact (always beats hovering near the ball)
                swing_r = 3.5 * std::exp(-1.2 * (data->qvel[6] * data->qvel[6] + data->qvel[7] * data->qvel[7]));
            } else if (ball_dx > 1.6) {
                const double r_hip_yaw = data->qpos[14 + 20];
                const double x_coil = data->qpos[14 + 0] + data->qpos[14 + 3];
                swing_r = 1.6 * std::exp(-2.2 * (x_coil - (-0.55)) * (x_coil - (-0.55)))
                        + 0.5 * std::exp(-4.0 * (r_hip_yaw - 0.20) * (r_hip_yaw - 0.20));
            } else if (ball_dx > -0.7) {
                // v8 Kinetic-chain bat speed: lumbar + thorax + wrist snap!
                const double rot_vel = std::clamp(
                    data->qvel[12 + 0] + 0.85 * data->qvel[12 + 3] + 0.25 * std::max(0.0, data->qvel[12 + 12]),
                    0.0, 9.5);
                // Physical bat barrel sweet-spot (from bat_barrel_site when present)
                double sx = hpos[0] + 0.28, sy = hpos[1], sz = hpos[2];
                if (bat_barrel_site >= 0) {
                    const double* bp = data->site_xpos + bat_barrel_site * 3;
                    sx = bp[0]; sy = bp[1]; sz = bp[2];
                }
                const double dx = sx - bpos[0], dy = sy - bpos[1], dz = sz - bpos[2];
                const double d_hb = std::sqrt(dx * dx + dy * dy + dz * dz);
                swing_r = 0.65 * rot_vel + 2.6 * std::exp(-2.5 * d_hb);
                if (!swung && d_hb < 0.50 && rot_vel > 1.1) {
                    swung = true;
                    data->qvel[0] = (20.0 + 2.5 * rot_vel) * arm_strength * t_scale;
                    data->qvel[1] = uniform(-4.0f, 4.0f); data->qvel[2] = uniform(5.0f, 11.0f);
                    contact_bonus = 75.0;
                }
            } else {
                swing_r = 1.6 * std::exp(-1.5 * (data->qvel[6] * data->qvel[6] + data->qvel[7] * data->qvel[7]));
            }
            double reward = std::max(0.0, (0.6 + swing_r + 0.6 * head_stab_g) * posture_gate + contact_bonus - e_pen - s_pen);
            const bool fallen = (pz < 0.62 * tgt_z) || (-pgz < 0.72) || !finite;
            if (fallen) reward -= 8.0;
            const bool done = fallen || (step_count >= 220);
            ep_return += reward; rew_out = static_cast<float>(reward); done_out = done ? 1 : 0;
            if (done) {
                info4_out[0] = static_cast<float>(step_count); info4_out[1] = static_cast<float>(ep_return);
                info4_out[2] = swung ? 1.0f : 0.0f; info4_out[3] = fallen ? 0.0f : 1.0f;
                reset(api, obs_out);
            } else {
                info4_out[0] = 0.0f; info4_out[1] = 0.0f; info4_out[2] = 0.0f; info4_out[3] = 0.0f;
                write_obs(cur_obs.data()); write_priv(cur_priv.data()); has_cur_obs = true; std::memcpy(obs_out, cur_obs.data(), kObsDim * sizeof(float));
            }
            return;
        }

        // --- TASK 6: CATCHING ---
        if (task_mode == 6) {
            const double* gpos = data->site_xpos + glove_site * 3;
            const double* hpos = data->site_xpos + r_hand_site * 3;
            double* bpos = data->qpos;
            double catch_bonus = 0.0;
            if (!has_ball && !ball_thrown) {
                const double dx = gpos[0] - bpos[0], dy = gpos[1] - bpos[1], dz = gpos[2] - bpos[2];
                if (std::sqrt(dx * dx + dy * dy + dz * dz) < 0.32 * (0.9 + 0.15 * grip_strength)) {
                    has_ball = true; ever_caught = true; catch_step = step_count; catch_bonus = 40.0;
                }
            }
            if (has_ball && !ball_thrown) {
                const int el = step_count - catch_step;
                throw_intent = cancel_throw ? 0.0 : std::clamp(el / 60.0, 0.0, 1.0);
                const double blend = std::clamp(throw_intent * 1.6, 0.0, 1.0);
                bpos[0] = (1.0 - blend) * gpos[0] + blend * hpos[0];
                bpos[1] = (1.0 - blend) * gpos[1] + blend * hpos[1];
                bpos[2] = (1.0 - blend) * gpos[2] + blend * hpos[2];
                for (int k = 0; k < 6; ++k) data->qvel[k] = 0.0;
                if (!cancel_throw && throw_intent >= 0.92) {
                    ball_thrown = true; has_ball = false;
                    data->qvel[0] = 22.0 * arm_strength * t_scale; data->qvel[1] = 0.0; data->qvel[2] = 2.5;
                    catch_bonus += 20.0;
                }
            }
            buf_head = (buf_head + 1) % kMaxDelaySteps;
            cmd_buf[static_cast<size_t>(buf_head)] = pack_raw_cmd();
            const double base_cz = (!has_ball && bpos[2] < 0.55) ? 0.62 : 0.68;
            const double crouch_z = (has_ball && !cancel_throw ? 0.82 : base_cz) * (height_m / 1.80) * leg_length_ratio;
            const double posture_gate = std::exp(-8.0 * (pgx * pgx + pgy * pgy)) * std::exp(-10.0 * (pz - crouch_z) * (pz - crouch_z));
            const double dx = gpos[0] - bpos[0], dy = gpos[1] - bpos[1], dz = gpos[2] - bpos[2];
            const double reach_r = has_ball ? 1.8 : 3.2 * std::exp(-3.0 * std::sqrt(dx * dx + dy * dy + dz * dz));
            double reward = std::max(0.0, (0.7 + reach_r + 0.6 * head_stab_g) * posture_gate + catch_bonus - e_pen - s_pen);
            const bool fallen = (pz < 0.45) || (-pgz < 0.72) || !finite;
            if (fallen) reward -= 8.0;
            const bool done = fallen || (step_count >= 240);
            ep_return += reward; rew_out = static_cast<float>(reward); done_out = done ? 1 : 0;
            if (done) {
                info4_out[0] = static_cast<float>(step_count); info4_out[1] = static_cast<float>(ep_return);
                info4_out[2] = ever_caught ? 1.0f : 0.0f; info4_out[3] = fallen ? 0.0f : 1.0f;
                reset(api, obs_out);
            } else {
                info4_out[0] = 0.0f; info4_out[1] = 0.0f; info4_out[2] = 0.0f; info4_out[3] = 0.0f;
                write_obs(cur_obs.data()); write_priv(cur_priv.data()); has_cur_obs = true; std::memcpy(obs_out, cur_obs.data(), kObsDim * sizeof(float));
            }
            return;
        }

        // --- TASK 0: FIELDING ---
        const double* gpos = data->site_xpos + glove_site * 3;
        const double* hpos = data->site_xpos + r_hand_site * 3;
        double* bpos = data->qpos;
        double catch_bonus = 0.0, throw_bonus = 0.0;
        if (!has_ball && !ball_thrown) {
            const double dx = gpos[0] - bpos[0], dy = gpos[1] - bpos[1], dz = gpos[2] - bpos[2];
            if (std::sqrt(dx * dx + dy * dy + dz * dz) < 0.30 * (0.9 + 0.15 * grip_strength)) {
                has_ball = true; ever_caught = true; catch_step = step_count; catch_bonus = 50.0;
            }
        }
        if (has_ball && !ball_thrown) {
            const double blend = std::clamp(throw_intent * 1.6, 0.0, 1.0);
            bpos[0] = (1.0 - blend) * gpos[0] + blend * hpos[0];
            bpos[1] = (1.0 - blend) * gpos[1] + blend * hpos[1];
            bpos[2] = (1.0 - blend) * gpos[2] + blend * hpos[2];
            for (int k = 0; k < 6; ++k) data->qvel[k] = 0.0;
            if (!cancel_throw && throw_intent >= 0.92) {
                ball_thrown = true; has_ball = false;
                const double dx = throw_target_xy[0] - hpos[0], dy = throw_target_xy[1] - hpos[1];
                const double dn = std::max(std::sqrt(dx * dx + dy * dy), 1e-4);
                const double spd = 18.0 * arm_strength * t_scale;
                data->qvel[0] = (dx / dn) * spd; data->qvel[1] = (dy / dn) * spd; data->qvel[2] = 3.2;
                throw_bonus = 35.0;
            }
        }
        if ((step_count % 5) == 0) update_tactical_ai();
        buf_head = (buf_head + 1) % kMaxDelaySteps;
        cmd_buf[static_cast<size_t>(buf_head)] = pack_raw_cmd();

        const double tgt_z = 0.82 * (height_m / 1.80) * leg_length_ratio;
        const double posture_gate = std::exp(-8.0 * (pgx * pgx + pgy * pgy)) * std::exp(-10.0 * (pz - tgt_z) * (pz - tgt_z));
        double track_r = 0.0, vel_r = 0.0, reach_r = 0.0;
        if (!has_ball && !ball_thrown) {
            const double dx = bpos[0] - data->qpos[7], dy = bpos[1] - data->qpos[8];
            const double dxy = std::sqrt(dx * dx + dy * dy);
            track_r = std::exp(-0.7 * dxy);
            if (dxy > 0.15) vel_r = 0.80 * std::clamp((data->qvel[6] * dx + data->qvel[7] * dy) / dxy, -1.0, 3.0);
            else vel_r = 0.55;
            const double gx = gpos[0] - bpos[0], gy = gpos[1] - bpos[1], gz = gpos[2] - bpos[2];
            reach_r = std::exp(-3.0 * std::sqrt(gx * gx + gy * gy + gz * gz));
        } else {
            track_r = 1.5;
            vel_r = 0.5 * std::exp(-0.6 * std::sqrt(data->qvel[6] * data->qvel[6] + data->qvel[7] * data->qvel[7]));
            // v8 Throwing kinetic-chain follow-through when actively throwing
            double throw_whip = 0.0;
            if (has_ball && !cancel_throw && throw_intent > 0.35) {
                throw_whip = 0.25 * std::clamp(-data->qvel[12 + 0] - data->qvel[12 + 3], 0.0, 6.0)
                           + 0.20 * std::clamp(-data->qvel[12 + 8], 0.0, 6.0);
            }
            reach_r = 1.6 + throw_whip;
        }
        double reward = std::max(0.0, (1.4 * track_r + vel_r + 3.2 * reach_r + 0.9 * head_stab_g) * posture_gate
                                    + catch_bonus + throw_bonus - e_pen - s_pen);
        const bool fallen = (pz < 0.62 * tgt_z) || (-pgz < 0.72) || !finite;
        if (fallen) reward -= 8.0;
        const bool play_over = (ball_thrown && step_count >= catch_step + 140)
                            || (!ever_caught && bpos[0] < -2.2 && step_count > 160);
        const bool done = fallen || play_over || (step_count >= max_steps);
        ep_return += reward; rew_out = static_cast<float>(reward); done_out = done ? 1 : 0;
        if (done) {
            info4_out[0] = static_cast<float>(step_count); info4_out[1] = static_cast<float>(ep_return);
            info4_out[2] = ever_caught ? 1.0f : 0.0f; info4_out[3] = ball_thrown ? 1.0f : 0.0f;
            reset(api, obs_out);
        } else {
            info4_out[0] = 0.0f; info4_out[1] = 0.0f; info4_out[2] = 0.0f; info4_out[3] = 0.0f;
            write_obs(cur_obs.data()); has_cur_obs = true; std::memcpy(obs_out, cur_obs.data(), kObsDim * sizeof(float));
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
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    int c = 0;
    for (; c + 15 < n; c += 16) {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c), _mm256_loadu_ps(b + c), sum0);
        sum1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c + 8), _mm256_loadu_ps(b + c + 8), sum1);
    }
    for (; c + 7 < n; c += 8) {
        sum0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + c), _mm256_loadu_ps(b + c), sum0);
    }
    sum0 = _mm256_add_ps(sum0, sum1);
    __m128 lo = _mm256_castps256_ps128(sum0);
    __m128 hi = _mm256_extractf128_ps(sum0, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float acc = _mm_cvtss_f32(s);
    for (; c < n; ++c) acc += a[c] * b[c];
    return acc;
}

inline void mlp_forward_actor_only(
    const RolloutWeights& w,
    const float* raw_obs,
    float* norm_obs_out,
    float* mean_out) noexcept
{
    for (int i = 0; i < kObsDim; ++i) {
        norm_obs_out[i] = std::clamp((raw_obs[i] - w.obs_mean[i]) * w.obs_inv_std[i], -10.0f, 10.0f);
    }
    alignas(32) float h1[kMaxHidden];
    alignas(32) float h2[kMaxHidden];
    const int d1 = std::min(w.h1, kMaxHidden);
    const int d2 = std::min(w.h2, kMaxHidden);

    for (int r = 0; r < d1; ++r) h1[r] = std::tanh(w.ab0[r] + dot_avx2(w.aw0 + r * kObsDim, norm_obs_out, kObsDim));
    for (int r = 0; r < d2; ++r) h2[r] = std::tanh(w.ab1[r] + dot_avx2(w.aw1 + r * d1, h1, d1));
    for (int r = 0; r < kActDim; ++r) mean_out[r] = w.ab2[r] + dot_avx2(w.aw2 + r * d2, h2, d2);
}

struct FastVecEnvContext {
    MjApi api;
    PersistentPool pool;
    std::vector<SingleEnv> envs;
    int max_steps = 500;

    FastVecEnvContext(int num_envs, int num_threads, int max_s)
        : pool(num_threads), envs(static_cast<size_t>(num_envs)), max_steps(max_s) {}

    ~FastVecEnvContext() {
        for (auto& e : envs) {
            if (e.data) api.deleteData(e.data);
            if (e.model) api.deleteModel(e.model);
        }
    }
};

}  // namespace

extern "C" {

__declspec(dllexport) void* fve_create(
    const char* mujoco_dll_path,
    int num_envs,
    int num_threads,
    const char** xml_paths,
    const float* spec_features_16,
    const float* player_params_11,
    int max_steps,
    int task_mode,
    uint32_t seed)
{
    auto* ctx = new FastVecEnvContext(num_envs, num_threads, max_steps);
    if (!ctx->api.load(mujoco_dll_path)) { delete ctx; return nullptr; }

    char err[1024] = {};
    for (int i = 0; i < num_envs; ++i) {
        auto& e = ctx->envs[static_cast<size_t>(i)];
        e.task_mode = task_mode;
        e.rng.seed(seed + static_cast<uint32_t>(i) * 1009u + 17u);
        e.model = ctx->api.loadXML(xml_paths[i], nullptr, err, sizeof(err));
        if (!e.model) { delete ctx; return nullptr; }
        e.data = ctx->api.makeData(e.model);
        e.glove_site      = ctx->api.name2id(e.model, mjOBJ_SITE, "glove_site");
        e.r_hand_site     = ctx->api.name2id(e.model, mjOBJ_SITE, "r_hand_site");
        e.bat_barrel_site = ctx->api.name2id(e.model, mjOBJ_SITE, "bat_barrel_site");
        e.gaze_site       = ctx->api.name2id(e.model, mjOBJ_SITE, "gaze_site");
        e.r_foot_site = ctx->api.name2id(e.model, mjOBJ_SITE, "r_foot_site");
        e.l_foot_site = ctx->api.name2id(e.model, mjOBJ_SITE, "l_foot_site");
        e.r_toe_site  = ctx->api.name2id(e.model, mjOBJ_SITE, "r_toe_site");
        e.l_toe_site  = ctx->api.name2id(e.model, mjOBJ_SITE, "l_toe_site");
        for (int j = 0; j < kJointDof; ++j) e.gears[static_cast<size_t>(j)] = e.model->actuator_gear[j * 6];
        std::memcpy(e.spec_vec.data(), spec_features_16 + static_cast<size_t>(i) * 16, 16 * sizeof(float));
        const float* p = player_params_11 + static_cast<size_t>(i) * 11;
        e.height_m                  = p[0];
        e.weight_kg                 = p[1];
        e.leg_length_ratio          = p[2];
        e.arm_strength              = p[3];
        e.grip_strength             = p[4];
        e.reaction_delay_ms         = p[5];
        e.fatigue_rate              = p[6];
        e.fatigue_recovery_rate     = p[7];
        e.stamina_capacity          = p[8];
        e.fatigue_torque_drop       = p[9];
        e.fatigue_delay_increase_ms = p[10];
    }
    return ctx;
}

__declspec(dllexport) void fve_reset_all(void* handle, float* obs_out) {
    auto* ctx = static_cast<FastVecEnvContext*>(handle);
    const int n = static_cast<int>(ctx->envs.size());
    ctx->pool.run([ctx, n, obs_out](int tid, int nw) {
        const int beg = (n * tid) / nw;
        const int end = (n * (tid + 1)) / nw;
        for (int i = beg; i < end; ++i) {
            ctx->envs[static_cast<size_t>(i)].reset(ctx->api, obs_out + static_cast<size_t>(i) * kObsDim);
        }
    });
}

__declspec(dllexport) void fve_step_batch(
    void* handle, const float* actions_in, float* obs_out,
    float* rew_out, uint8_t* done_out, float* info4_out)
{
    auto* ctx = static_cast<FastVecEnvContext*>(handle);
    const int n = static_cast<int>(ctx->envs.size());
    ctx->pool.run([ctx, n, actions_in, obs_out, rew_out, done_out, info4_out](int tid, int nw) {
        const int beg = (n * tid) / nw;
        const int end = (n * (tid + 1)) / nw;
        for (int i = beg; i < end; ++i) {
            ctx->envs[static_cast<size_t>(i)].step(
                ctx->api, actions_in + static_cast<size_t>(i) * kActDim, ctx->max_steps,
                obs_out + static_cast<size_t>(i) * kObsDim, rew_out[i], done_out[i],
                info4_out + static_cast<size_t>(i) * 4);
        }
    });
}

__declspec(dllexport) void fve_collect_rollout(
    void* handle, const RolloutWeights* weights, int rollout_steps,
    float* raw_obs_out, float* norm_obs_out, float* priv_obs_out,
    float* act_out, float* logp_out,
    float* rew_out, uint8_t* done_out,
    float* next_raw_obs_out, float* next_priv_obs_out, float* info4_out)
{
    auto* ctx = static_cast<FastVecEnvContext*>(handle);
    const int n = static_cast<int>(ctx->envs.size());
    const RolloutWeights w = *weights;

    float std_arr[kActDim];
    float log_std_sum = 0.0f;
    for (int j = 0; j < kActDim; ++j) {
        const float ls = std::clamp(w.log_std[j], -3.0f, 0.5f);
        std_arr[j] = std::exp(ls);
        log_std_sum += ls;
    }
    constexpr float kHalfLog2Pi = 0.9189385332f;
    const float logp_const = -kActDim * kHalfLog2Pi - log_std_sum;

    ctx->pool.run([&](int tid, int nw) {
        const int beg = (n * tid) / nw;
        const int end = (n * (tid + 1)) / nw;
        float tmp_next_obs[kObsDim];
        float mean[kActDim];

        for (int i = beg; i < end; ++i) {
            auto& env = ctx->envs[static_cast<size_t>(i)];
            std::normal_distribution<float> normal01(0.0f, 1.0f);
            if (!env.has_cur_obs) env.reset(ctx->api, tmp_next_obs);

            for (int t = 0; t < rollout_steps; ++t) {
                const size_t tn = static_cast<size_t>(t) * n + i;
                float* r_obs_ptr = raw_obs_out + tn * kObsDim;
                float* n_obs_ptr = norm_obs_out + tn * kObsDim;
                float* p_obs_ptr = priv_obs_out + tn * kPrivDim;
                float* a_ptr = act_out + tn * kActDim;

                std::memcpy(r_obs_ptr, env.cur_obs.data(), kObsDim * sizeof(float));
                std::memcpy(p_obs_ptr, env.cur_priv.data(), kPrivDim * sizeof(float));
                mlp_forward_actor_only(w, env.cur_obs.data(), n_obs_ptr, mean);

                float quad = 0.0f;
                for (int j = 0; j < kActDim; ++j) {
                    const float z = normal01(env.rng);
                    a_ptr[j] = mean[j] + std_arr[j] * z;
                    quad += z * z;
                }
                logp_out[tn] = logp_const - 0.5f * quad;

                env.step(ctx->api, a_ptr, ctx->max_steps, tmp_next_obs,
                         rew_out[tn], done_out[tn], info4_out + tn * 4);
            }
            std::memcpy(next_raw_obs_out + static_cast<size_t>(i) * kObsDim, env.cur_obs.data(), kObsDim * sizeof(float));
            std::memcpy(next_priv_obs_out + static_cast<size_t>(i) * kPrivDim, env.cur_priv.data(), kPrivDim * sizeof(float));
        }
    });
}

__declspec(dllexport) void fve_destroy(void* handle) {
    delete static_cast<FastVecEnvContext*>(handle);
}

}  // extern "C"
