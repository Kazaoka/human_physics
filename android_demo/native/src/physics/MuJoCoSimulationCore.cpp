#include "physics/MuJoCoSimulationCore.h"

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
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>

namespace hpd {

namespace {

constexpr float kControlDt = 0.02f;
constexpr float kPhysicsDt = 0.005f;
constexpr int kPhysicsSubsteps = 4;
constexpr float kMuscleAlpha = 0.125f;

// Exact ACT_SCALE from phc_motion_sim/train/eval_amp.py
constexpr float kActScale[33] = {
    1.0f, 1.1f, 0.75f, 1.0f, 0.95f, 0.70f, 1.3f, 0.9f, 0.75f,
    2.8f, 2.5f, 2.0f, 2.6f, 1.3f, 2.8f, 2.5f, 2.0f, 2.6f, 1.3f,
    2.2f, 1.1f, 1.0f, 2.6f, 1.1f, 0.65f, 1.0f,
    2.2f, 1.1f, 1.0f, 2.6f, 1.1f, 0.65f, 1.0f,
};

// Exact bone & site names matching phc_humanoid.xml
const char* kBoneNames[kBoneCount] = {
    "pelvis", "abdomen", "chest", "head",
    "r_upper_arm", "r_forearm", "r_hand",
    "l_upper_arm", "l_forearm", "l_hand",
    "r_thigh", "r_shin", "r_foot",
    "l_thigh", "l_shin", "l_foot",
};

const char* kSiteNames[10] = {
    "head_site", "chest_site",
    "r_elbow_site", "r_hand_site",
    "l_elbow_site", "l_hand_site",
    "r_knee_site", "r_foot_site",
    "l_knee_site", "l_foot_site",
};

// Right-handed basis change:
//   MuJoCo world: (+X fwd, +Y left, +Z up)
//   Vulkan world: (+Z fwd, +X left, +Y up)
//   C = [[0,1,0],[0,0,1],[1,0,0]], det(C) = +1
inline Vec3 M2V(double mx, double my, double mz) {
    return {static_cast<float>(my), static_cast<float>(mz), static_cast<float>(mx)};
}
inline Vec3 V2M(const Vec3& v) {
    return {v.z, v.x, v.y};
}

Mat4 MuJoCoBodyToVulkanMat4(const double xpos[3], const double xmat[9]) {
    // R_v = C * R_m * C^T
    // Row 0 of C = row 1 of R_m; Row 1 of C = row 2 of R_m; Row 2 of C = row 0 of R_m
    // Same permutation on columns!
    const int p[3] = {1, 2, 0};
    Mat4 out = Mat4::identity();
    for (int col = 0; col < 3; ++col) {
        for (int row = 0; row < 3; ++row) {
            out.m[col * 4 + row] = static_cast<float>(xmat[p[row] * 3 + p[col]]);
        }
    }
    out.m[12] = static_cast<float>(xpos[1]);
    out.m[13] = static_cast<float>(xpos[2]);
    out.m[14] = static_cast<float>(xpos[0]);
    return out;
}

void QuatToMat3(const double q[4], double m[9]) {
    const double w = q[0], x = q[1], y = q[2], z = q[3];
    m[0] = 1.0 - 2.0 * (y * y + z * z);
    m[1] = 2.0 * (x * y - z * w);
    m[2] = 2.0 * (x * z + y * w);
    m[3] = 2.0 * (x * y + z * w);
    m[4] = 1.0 - 2.0 * (x * x + z * z);
    m[5] = 2.0 * (y * z - x * w);
    m[6] = 2.0 * (x * z - y * w);
    m[7] = 2.0 * (y * z + x * w);
    m[8] = 1.0 - 2.0 * (x * x + y * y);
}

void QuatRotate(const double q[4], const double v[3], double out[3]) {
    const double qw = q[0], qx = q[1], qy = q[2], qz = q[3];
    const double tx = 2.0 * (qy * v[2] - qz * v[1]);
    const double ty = 2.0 * (qz * v[0] - qx * v[2]);
    const double tz = 2.0 * (qx * v[1] - qy * v[0]);
    out[0] = v[0] + qw * tx + (qy * tz - qz * ty);
    out[1] = v[1] + qw * ty + (qz * tx - qx * tz);
    out[2] = v[2] + qw * tz + (qx * ty - qy * tx);
}

inline void W2H(double ch, double sh, const double v[3], float* out) {
    out[0] = static_cast<float>(ch * v[0] + sh * v[1]);
    out[1] = static_cast<float>(-sh * v[0] + ch * v[1]);
    out[2] = static_cast<float>(v[2]);
}

float WrapAngle(float a) {
    while (a > kPi) a -= 2.0f * kPi;
    while (a < -kPi) a += 2.0f * kPi;
    return a;
}

struct BodyArchetype {
    float heightScale;
    float widthScale;
    float r, g, b;
};

// 6 verified human body archetypes (42 kg Petite .. 90 kg Tall & Broad; 6/6 walk, run, & get-up verified in MuJoCo 4.1.0)
constexpr BodyArchetype kArchetypes[6] = {
    {1.00f, 1.00f, 0.30f, 0.50f, 0.78f}, // Standard (steel blue)
    {1.10f, 0.88f, 0.32f, 0.72f, 0.52f}, // Tall & Lean (sage green)
    {0.88f, 0.88f, 0.82f, 0.44f, 0.48f}, // Petite (coral rose)
    {1.04f, 1.08f, 0.84f, 0.64f, 0.28f}, // Athletic (warm amber)
    {0.92f, 1.18f, 0.58f, 0.44f, 0.80f}, // Stocky (slate violet)
    {1.10f, 1.15f, 0.26f, 0.68f, 0.74f}, // Tall & Broad (teal)
};

std::string BuildAgentXmlBody(int idx) {
    const BodyArchetype& ar = kArchetypes[idx % 6];
    const double hS = ar.heightScale;
    const double wS = ar.widthScale;
    const double rS = 0.5 * (hS + wS);
    const double fS = hS * hS * wS * wS; // proportional damping/armature scaling

    char p[16];
    std::snprintf(p, sizeof(p), "a%d_", idx);
    std::ostringstream ss;
    // Spread 32 spawn slots cleanly on a grid (parked far away when inactive)
    const double px = 60.0 + (idx % 8) * 4.0;
    const double py = 60.0 + (idx / 8) * 4.0;
    const double pz = 0.95 * hS;
    const double dampPelvis = 2.0 * fS;
    const double dampChest  = 1.8 * fS;
    const double dampNeck   = 1.0 * fS;
    const double dampSh     = 0.8 * fS;
    const double dampShZ    = 0.6 * fS;
    const double dampElb    = 0.5 * fS;
    const double dampWrist  = 0.4 * fS;
    const double dampHipY   = 1.5 * fS;
    const double dampHipX   = 1.2 * fS;
    const double dampHipZ   = 1.0 * fS;
    const double dampKnee   = 1.0 * fS;
    const double dampAnkY   = 0.6 * fS;
    const double dampAnkX   = 0.5 * fS;
    const double dampToe    = 0.35 * fS;
    const double armJoint   = 0.015 * fS;

    ss.precision(4);
    ss << std::fixed;
    ss << "<body name='" << p << "pelvis' pos='" << px << " " << py << " " << pz << "' sleep='init'>\n"
       << "  <freejoint name='" << p << "root'/>\n"
       << "  <geom type='capsule' fromto='0 " << (-0.095*wS) << " 0 0 " << (0.095*wS) << " 0' size='" << (0.088*wS) << "' density='1050'/>\n"
       << "  <site name='" << p << "pelvis_site' pos='0 0 0' size='0.02'/>\n"
       << "  <body name='" << p << "abdomen' pos='0 0 " << (0.10*hS) << "'>\n"
       << "    <joint name='" << p << "abdomen_z' type='hinge' axis='0 0 1' range='-55 55' armature='" << armJoint << "' damping='" << dampPelvis << "'/>\n"
       << "    <joint name='" << p << "abdomen_y' type='hinge' axis='0 1 0' range='-45 65' armature='" << armJoint << "' damping='" << dampPelvis << "'/>\n"
       << "    <joint name='" << p << "abdomen_x' type='hinge' axis='1 0 0' range='-40 40' armature='" << armJoint << "' damping='" << dampPelvis << "'/>\n"
       << "    <geom type='capsule' fromto='0 0 " << (0.01*hS) << " 0 0 " << (0.15*hS) << "' size='" << (0.092*wS) << "' density='1000'/>\n"
       << "    <body name='" << p << "chest' pos='0 0 " << (0.17*hS) << "'>\n"
       << "      <joint name='" << p << "chest_z' type='hinge' axis='0 0 1' range='-55 55' armature='" << armJoint << "' damping='" << dampChest << "'/>\n"
       << "      <joint name='" << p << "chest_y' type='hinge' axis='0 1 0' range='-35 55' armature='" << armJoint << "' damping='" << dampChest << "'/>\n"
       << "      <joint name='" << p << "chest_x' type='hinge' axis='1 0 0' range='-35 35' armature='" << armJoint << "' damping='" << dampChest << "'/>\n"
       << "      <geom type='capsule' fromto='0 " << (-0.105*wS) << " " << (0.13*hS) << " 0 " << (0.105*wS) << " " << (0.13*hS) << "' size='" << (0.102*wS) << "' density='1000'/>\n"
       << "      <site name='" << p << "chest_site' pos='0 0 " << (0.14*hS) << "' size='0.02'/>\n"
       << "      <body name='" << p << "head' pos='0 0 " << (0.27*hS) << "'>\n"
       << "        <joint name='" << p << "neck_z' type='hinge' axis='0 0 1' range='-75 75' armature='" << armJoint << "' damping='" << dampNeck << "'/>\n"
       << "        <joint name='" << p << "neck_y' type='hinge' axis='0 1 0' range='-50 50' armature='" << armJoint << "' damping='" << dampNeck << "'/>\n"
       << "        <joint name='" << p << "neck_x' type='hinge' axis='1 0 0' range='-40 40' armature='" << armJoint << "' damping='" << dampNeck << "'/>\n"
       << "        <geom type='sphere' pos='0 0 " << (0.10*hS) << "' size='" << (0.095*rS) << "' density='1050'/>\n"
       << "        <site name='" << p << "head_site' pos='0 0 " << (0.10*hS) << "' size='0.02'/>\n"
       << "      </body>\n"
       << "      <body name='" << p << "r_upper_arm' pos='0 " << (-0.195*wS) << " " << (0.19*hS) << "'>\n"
       << "        <joint name='" << p << "r_shoulder_y' type='hinge' axis='0 1 0' range='-175 95' armature='" << armJoint << "' damping='" << dampSh << "'/>\n"
       << "        <joint name='" << p << "r_shoulder_x' type='hinge' axis='1 0 0' range='-165 55' armature='" << armJoint << "' damping='" << dampSh << "'/>\n"
       << "        <joint name='" << p << "r_shoulder_z' type='hinge' axis='0 0 1' range='-115 115' armature='" << armJoint << "' damping='" << dampShZ << "'/>\n"
       << "        <geom type='capsule' fromto='0 0 0 0 0 " << (-0.29*hS) << "' size='" << (0.044*wS) << "' density='1000'/>\n"
       << "        <body name='" << p << "r_forearm' pos='0 0 " << (-0.30*hS) << "'>\n"
       << "          <joint name='" << p << "r_elbow' type='hinge' axis='0 1 0' range='-150 5' armature='" << armJoint << "' damping='" << dampElb << "'/>\n"
       << "          <site name='" << p << "r_elbow_site' pos='0 0 0' size='0.018'/>\n"
       << "          <geom type='capsule' fromto='0 0 0 0 0 " << (-0.25*hS) << "' size='" << (0.036*wS) << "' density='1000'/>\n"
       << "          <body name='" << p << "r_hand' pos='0 0 " << (-0.26*hS) << "'>\n"
       << "            <joint name='" << p << "r_wrist_y' type='hinge' axis='0 1 0' range='-75 75' armature='" << armJoint << "' damping='" << dampWrist << "'/>\n"
       << "            <geom type='sphere' pos='0 0 " << (-0.04*hS) << "' size='" << (0.042*rS) << "' density='1000'/>\n"
       << "            <site name='" << p << "r_hand_site' pos='0 0 " << (-0.05*hS) << "' size='0.02'/>\n"
       << "          </body>\n"
       << "        </body>\n"
       << "      </body>\n"
       << "      <body name='" << p << "l_upper_arm' pos='0 " << (0.195*wS) << " " << (0.19*hS) << "'>\n"
       << "        <joint name='" << p << "l_shoulder_y' type='hinge' axis='0 1 0' range='-175 95' armature='" << armJoint << "' damping='" << dampSh << "'/>\n"
       << "        <joint name='" << p << "l_shoulder_x' type='hinge' axis='1 0 0' range='-55 165' armature='" << armJoint << "' damping='" << dampSh << "'/>\n"
       << "        <joint name='" << p << "l_shoulder_z' type='hinge' axis='0 0 1' range='-115 115' armature='" << armJoint << "' damping='" << dampShZ << "'/>\n"
       << "        <geom type='capsule' fromto='0 0 0 0 0 " << (-0.29*hS) << "' size='" << (0.044*wS) << "' density='1000'/>\n"
       << "        <body name='" << p << "l_forearm' pos='0 0 " << (-0.30*hS) << "'>\n"
       << "          <joint name='" << p << "l_elbow' type='hinge' axis='0 1 0' range='-150 5' armature='" << armJoint << "' damping='" << dampElb << "'/>\n"
       << "          <site name='" << p << "l_elbow_site' pos='0 0 0' size='0.018'/>\n"
       << "          <geom type='capsule' fromto='0 0 0 0 0 " << (-0.25*hS) << "' size='" << (0.036*wS) << "' density='1000'/>\n"
       << "          <body name='" << p << "l_hand' pos='0 0 " << (-0.26*hS) << "'>\n"
       << "            <joint name='" << p << "l_wrist_y' type='hinge' axis='0 1 0' range='-75 75' armature='" << armJoint << "' damping='" << dampWrist << "'/>\n"
       << "            <geom type='sphere' pos='0 0 " << (-0.04*hS) << "' size='" << (0.042*rS) << "' density='1000'/>\n"
       << "            <site name='" << p << "l_hand_site' pos='0 0 " << (-0.05*hS) << "' size='0.02'/>\n"
       << "          </body>\n"
       << "        </body>\n"
       << "      </body>\n"
       << "    </body>\n"
       << "  </body>\n"
       << "  <body name='" << p << "r_thigh' pos='0 " << (-0.105*wS) << " " << (-0.04*hS) << "'>\n"
       << "    <joint name='" << p << "r_hip_y' type='hinge' axis='0 1 0' range='-130 55' armature='" << armJoint << "' damping='" << dampHipY << "'/>\n"
       << "    <joint name='" << p << "r_hip_x' type='hinge' axis='1 0 0' range='-65 40' armature='" << armJoint << "' damping='" << dampHipX << "'/>\n"
       << "    <joint name='" << p << "r_hip_z' type='hinge' axis='0 0 1' range='-55 55' armature='" << armJoint << "' damping='" << dampHipZ << "'/>\n"
       << "    <geom type='capsule' fromto='0 0 0 0 0 " << (-0.41*hS) << "' size='" << (0.068*wS) << "' density='1050'/>\n"
       << "    <body name='" << p << "r_shin' pos='0 0 " << (-0.42*hS) << "'>\n"
       << "      <joint name='" << p << "r_knee' type='hinge' axis='0 1 0' range='-3 150' armature='" << armJoint << "' damping='" << dampKnee << "'/>\n"
       << "      <site name='" << p << "r_knee_site' pos='0 0 0' size='0.018'/>\n"
       << "      <geom type='capsule' fromto='0 0 0 0 0 " << (-0.40*hS) << "' size='" << (0.050*wS) << "' density='1050'/>\n"
       << "      <body name='" << p << "r_foot' pos='0 0 " << (-0.41*hS) << "'>\n"
       << "        <joint name='" << p << "r_ankle_y' type='hinge' axis='0 1 0' range='-55 65' armature='" << armJoint << "' damping='" << dampAnkY << "'/>\n"
       << "        <joint name='" << p << "r_ankle_x' type='hinge' axis='1 0 0' range='-35 35' armature='" << armJoint << "' damping='" << dampAnkX << "'/>\n"
       << "        <geom type='box' pos='" << (0.035*hS) << " 0 " << (-0.026*hS) << "' size='" << (0.082*hS) << " " << (0.044*wS) << " " << (0.024*hS) << "' density='1100' solref='0.018 0.90' solimp='0.88 0.96 0.005'/>\n"
       << "        <site name='" << p << "r_foot_site' pos='" << (0.035*hS) << " 0 " << (-0.048*hS) << "' size='0.018'/>\n"
       << "        <body name='" << p << "r_toe' pos='" << (0.117*hS) << " 0 " << (-0.026*hS) << "'>\n"
       << "          <joint name='" << p << "r_toe_y' type='hinge' axis='0 1 0' range='-65 30' armature='" << armJoint << "' damping='" << dampToe << "'/>\n"
       << "          <geom type='box' pos='" << (0.032*hS) << " 0 0' size='" << (0.034*hS) << " " << (0.042*wS) << " " << (0.018*hS) << "' density='1000' solref='0.018 0.90' solimp='0.88 0.96 0.005'/>\n"
       << "        </body>\n"
       << "      </body>\n"
       << "    </body>\n"
       << "  </body>\n"
       << "  <body name='" << p << "l_thigh' pos='0 " << (0.105*wS) << " " << (-0.04*hS) << "'>\n"
       << "    <joint name='" << p << "l_hip_y' type='hinge' axis='0 1 0' range='-130 55' armature='" << armJoint << "' damping='" << dampHipY << "'/>\n"
       << "    <joint name='" << p << "l_hip_x' type='hinge' axis='1 0 0' range='-40 65' armature='" << armJoint << "' damping='" << dampHipX << "'/>\n"
       << "    <joint name='" << p << "l_hip_z' type='hinge' axis='0 0 1' range='-55 55' armature='" << armJoint << "' damping='" << dampHipZ << "'/>\n"
       << "    <geom type='capsule' fromto='0 0 0 0 0 " << (-0.41*hS) << "' size='" << (0.068*wS) << "' density='1050'/>\n"
       << "    <body name='" << p << "l_shin' pos='0 0 " << (-0.42*hS) << "'>\n"
       << "      <joint name='" << p << "l_knee' type='hinge' axis='0 1 0' range='-3 150' armature='" << armJoint << "' damping='" << dampKnee << "'/>\n"
       << "      <site name='" << p << "l_knee_site' pos='0 0 0' size='0.018'/>\n"
       << "      <geom type='capsule' fromto='0 0 0 0 0 " << (-0.40*hS) << "' size='" << (0.050*wS) << "' density='1050'/>\n"
       << "      <body name='" << p << "l_foot' pos='0 0 " << (-0.41*hS) << "'>\n"
       << "        <joint name='" << p << "l_ankle_y' type='hinge' axis='0 1 0' range='-55 65' armature='" << armJoint << "' damping='" << dampAnkY << "'/>\n"
       << "        <joint name='" << p << "l_ankle_x' type='hinge' axis='1 0 0' range='-35 35' armature='" << armJoint << "' damping='" << dampAnkX << "'/>\n"
       << "        <geom type='box' pos='" << (0.035*hS) << " 0 " << (-0.026*hS) << "' size='" << (0.082*hS) << " " << (0.044*wS) << " " << (0.024*hS) << "' density='1100' solref='0.018 0.90' solimp='0.88 0.96 0.005'/>\n"
       << "        <site name='" << p << "l_foot_site' pos='" << (0.035*hS) << " 0 " << (-0.048*hS) << "' size='0.018'/>\n"
       << "        <body name='" << p << "l_toe' pos='" << (0.117*hS) << " 0 " << (-0.026*hS) << "'>\n"
       << "          <joint name='" << p << "l_toe_y' type='hinge' axis='0 1 0' range='-65 30' armature='" << armJoint << "' damping='" << dampToe << "'/>\n"
       << "          <geom type='box' pos='" << (0.032*hS) << " 0 0' size='" << (0.034*hS) << " " << (0.042*wS) << " " << (0.018*hS) << "' density='1000' solref='0.018 0.90' solimp='0.88 0.96 0.005'/>\n"
       << "        </body>\n"
       << "      </body>\n"
       << "    </body>\n"
       << "  </body>\n"
       << "</body>\n";
    return ss.str();
}

std::string BuildAgentXmlActuators(int idx) {
    const BodyArchetype& ar = kArchetypes[idx % 6];
    const double fS = static_cast<double>(ar.heightScale) * ar.heightScale * ar.widthScale * ar.widthScale;
    char p[16];
    std::snprintf(p, sizeof(p), "a%d_", idx);
    struct ActSpec { const char* j; int kp; float kv; int f; };
    const ActSpec specs[33] = {
        {"abdomen_z",150,15.0f,160},{"abdomen_y",180,18.0f,200},{"abdomen_x",150,15.0f,160},
        {"chest_z",130,13.0f,140},{"chest_y",150,15.0f,160},{"chest_x",130,13.0f,140},
        {"neck_z",35,3.5f,45},{"neck_y",35,3.5f,45},{"neck_x",28,2.8f,35},
        {"r_shoulder_y",75,7.5f,115},{"r_shoulder_x",75,7.5f,115},{"r_shoulder_z",60,6.0f,90},{"r_elbow",60,6.0f,85},{"r_wrist_y",20,2.0f,30},
        {"l_shoulder_y",75,7.5f,115},{"l_shoulder_x",75,7.5f,115},{"l_shoulder_z",60,6.0f,90},{"l_elbow",60,6.0f,85},{"l_wrist_y",20,2.0f,30},
        {"r_hip_y",200,20.0f,260},{"r_hip_x",150,15.0f,190},{"r_hip_z",110,11.0f,130},{"r_knee",180,18.0f,230},{"r_ankle_y",120,12.0f,160},{"r_ankle_x",60,6.0f,75},{"r_toe_y",22,2.2f,35},
        {"l_hip_y",200,20.0f,260},{"l_hip_x",150,15.0f,190},{"l_hip_z",110,11.0f,130},{"l_knee",180,18.0f,230},{"l_ankle_y",120,12.0f,160},{"l_ankle_x",60,6.0f,75},{"l_toe_y",22,2.2f,35},
    };
    std::ostringstream ss;
    ss.precision(2);
    ss << std::fixed;
    for (const auto& s : specs) {
        const double kp = s.kp * fS;
        const double kv = s.kv * fS;
        const double fr = s.f * fS;
        ss << "<position joint='" << p << s.j << "' kp='" << kp << "' kv='" << kv
           << "' forcelimited='true' forcerange='-" << fr << " " << fr << "'/>\n";
    }
    return ss.str();
}

} // namespace

#ifdef __ANDROID__
MuJoCoSimulationCore::MuJoCoSimulationCore(AAssetManager* assets) {
    if (assets) {
        ampPolicy_.LoadFromAsset(assets, "policies/amp_policy.bin", "AMPW");
        runPolicy_.LoadFromAsset(assets, "policies/run_policy.bin", "AMPW");
        sprintPolicy_.LoadFromAsset(assets, "policies/sprint_policy.bin", "AMPW");
        stopPolicy_.LoadFromAsset(assets, "policies/stop_policy.bin", "AMPW");
        narrowPolicy_.LoadFromAsset(assets, "policies/narrow_policy.bin", "AMPW");
        idlePolicy_.LoadFromAsset(assets, "policies/idle_policy.bin", "AMPW");
        recoveryPolicy_.LoadFromAsset(assets, "policies/recovery_policy.bin", "AMPW");
        impactPolicy_.LoadFromAsset(assets, "policies/impact_policy.bin", "AMPW");
        jumpPolicy_.LoadFromAsset(assets, "policies/jump_policy.bin", "AMPW");
        getupPolicy_.LoadFromAsset(assets, "policies/getup_policy.bin", "GETW");
        getupCrispPolicy_.LoadFromAsset(assets, "policies/getup_policy_crisp.bin", "GETW");
        getupSubduedPolicy_.LoadFromAsset(assets, "policies/getup_policy_subdued.bin", "GETW");
    }
    InitSceneAndStartupAgents();
}
#endif

MuJoCoSimulationCore::MuJoCoSimulationCore(const std::string& assetDir) {
    const std::string base = (!assetDir.empty() && (assetDir.back() == '/' || assetDir.back() == '\\'))
                                 ? assetDir
                                 : (assetDir + "/");
    ampPolicy_.LoadFromFile(base + "policies/amp_policy.bin", "AMPW");
    runPolicy_.LoadFromFile(base + "policies/run_policy.bin", "AMPW");
    sprintPolicy_.LoadFromFile(base + "policies/sprint_policy.bin", "AMPW");
    stopPolicy_.LoadFromFile(base + "policies/stop_policy.bin", "AMPW");
    narrowPolicy_.LoadFromFile(base + "policies/narrow_policy.bin", "AMPW");
    idlePolicy_.LoadFromFile(base + "policies/idle_policy.bin", "AMPW");
    recoveryPolicy_.LoadFromFile(base + "policies/recovery_policy.bin", "AMPW");
    impactPolicy_.LoadFromFile(base + "policies/impact_policy.bin", "AMPW");
    jumpPolicy_.LoadFromFile(base + "policies/jump_policy.bin", "AMPW");
    getupPolicy_.LoadFromFile(base + "policies/getup_policy.bin", "GETW");
    getupCrispPolicy_.LoadFromFile(base + "policies/getup_policy_crisp.bin", "GETW");
    getupSubduedPolicy_.LoadFromFile(base + "policies/getup_policy_subdued.bin", "GETW");
    InitSceneAndStartupAgents();
}

void MuJoCoSimulationCore::InitSceneAndStartupAgents() {
    if (!BuildMultiAgentScene()) {
        HPD_LOGE("MuJoCoSimulationCore: BuildMultiAgentScene FAILED");
        return;
    }
    // Activate 3 agents at startup with 3 distinct heights & builds!
    ResetAgentPose(agents_[0],  0.35f, -1.05f, 0.922f * agents_[0].heightScale, 0.25f);
    ResetAgentPose(agents_[1], -0.35f,  0.00f, 0.922f * agents_[1].heightScale, 0.0f);
    ResetAgentPose(agents_[2],  0.45f,  1.05f, 0.922f * agents_[2].heightScale, -0.25f);
    // Stagger initial look directions so they feel alive immediately
    agents_[0].lookYawOffset =  0.62f; agents_[0].lookYawSmooth =  0.35f; agents_[0].lookTimer = 1.4f;
    agents_[1].lookYawOffset = -0.58f; agents_[1].lookYawSmooth = -0.30f; agents_[1].lookTimer = 2.0f;
    agents_[2].lookYawOffset =  0.20f; agents_[2].lookYawSmooth =  0.05f; agents_[2].lookTimer = 1.1f;
    for (int i = 3; i < kMaxAgents; ++i) ParkAgent(agents_[i], i);
    for (int i = 0; i < kMaxBalls; ++i) ParkBall(balls_[i], i);
    // Update xpos/xquat to match parked qpos BEFORE sleeping so mj_kinematics1 sees zero mismatch!
    mj_forward(m_, d_);
    for (int i = 3; i < kMaxAgents; ++i) SleepTree(agents_[i].treeId);
    for (int i = 0; i < kMaxBalls; ++i) SleepTree(balls_[i].treeId);
    SyncSleepArrays();
    HPD_LOGI("MuJoCo 4.1.0 initialized! nq=%ld nv=%ld nu=%ld ngeom=%ld (active=3/%d, awake=%ld/%ld nv_awake=%ld/%ld enbl=%d)",
             static_cast<long>(m_->nq), static_cast<long>(m_->nv),
             static_cast<long>(m_->nu), static_cast<long>(m_->ngeom), kMaxAgents,
             static_cast<long>(d_->ntree_awake), static_cast<long>(m_->ntree),
             static_cast<long>(d_->nv_awake), static_cast<long>(m_->nv),
             (m_->opt.enableflags & mjENBL_SLEEP) ? 1 : 0);
}

MuJoCoSimulationCore::~MuJoCoSimulationCore() {
    if (d_) { mj_deleteData(d_); d_ = nullptr; }
    if (m_) { mj_deleteModel(m_); m_ = nullptr; }
}

float MuJoCoSimulationCore::NextRand01() {
    rngState_ ^= rngState_ << 13;
    rngState_ ^= rngState_ >> 17;
    rngState_ ^= rngState_ << 5;
    return static_cast<float>(rngState_ & 0x00FFFFFFu) / static_cast<float>(0x01000000u);
}

void MuJoCoSimulationCore::EmitEvent(const Vec3& pos, const Vec3& normal, float impulse, int type) {
    if (pendingEvents_.size() < 256) pendingEvents_.push_back({pos, normal, impulse, type});
}

bool MuJoCoSimulationCore::BuildMultiAgentScene() {
    std::ostringstream xml;
    xml << "<mujoco model='hpd_multi'>\n"
        << "<compiler angle='degree' inertiafromgeom='true'/>\n"
        << "<option timestep='0.005' integrator='implicitfast' iterations='32' solver='Newton' tolerance='1e-5' gravity='0 0 -9.81'><flag sleep='enable'/></option>\n"
        << "<default>\n"
        << "  <joint armature='0.015' damping='0.8' limited='true'/>\n"
        << "  <geom conaffinity='1' condim='3' friction='1.0 0.01 0.001' margin='0.001'/>\n"
        << "  <position ctrllimited='false'/>\n"
        << "</default>\n"
        << "<worldbody>\n"
        << "  <geom name='floor' type='plane' size='40 40 0.1' condim='3' priority='1' friction='1.0 0.01 0.001'/>\n";
    for (int i = 0; i < kMaxAgents; ++i) xml << BuildAgentXmlBody(i);
    for (int i = 0; i < kMaxBalls; ++i) {
        xml << "  <body name='ball" << i << "' pos='" << (40.0 + i * 2.0) << " 40 0.5' sleep='init'>\n"
            << "    <freejoint name='ball" << i << "_j'/>\n"
            << "    <geom type='sphere' size='0.145' mass='3.2' condim='3' friction='0.8 0.01 0.001' solref='0.015 0.65'/>\n"
            << "  </body>\n";
    }
    xml << "</worldbody>\n<actuator>\n";
    for (int i = 0; i < kMaxAgents; ++i) xml << BuildAgentXmlActuators(i);
    xml << "</actuator>\n</mujoco>\n";

    const std::string xmlStr = xml.str();
    mjVFS vfs;
    mj_defaultVFS(&vfs);
    mj_addBufferVFS(&vfs, "scene.xml", xmlStr.data(), static_cast<int>(xmlStr.size()));
    char err[512]{};
    m_ = mj_loadXML("scene.xml", &vfs, err, sizeof(err));
    mj_deleteVFS(&vfs);
    if (!m_) {
        HPD_LOGE("mj_loadXML error: %s", err);
        return false;
    }
    d_ = mj_makeData(m_);

    agents_.resize(kMaxAgents);
    for (int i = 0; i < kMaxAgents; ++i) {
        AgentSlot& a = agents_[i];
        a.id = i + 1;
        a.qposAdr = i * 40;
        a.qvelAdr = i * 39;
        a.actAdr = i * 33;
        const BodyArchetype& ar = kArchetypes[i % 6];
        a.heightScale = ar.heightScale;
        a.widthScale = ar.widthScale;
        a.shirtColor = {ar.r, ar.g, ar.b};
        a.render.id = a.id;
        a.render.heightScale = ar.heightScale;
        a.render.widthScale = ar.widthScale;
        a.render.archetypeIndex = i % 6;
        a.render.shirtColor = a.shirtColor;
        a.render.boneTransforms.assign(kBoneCount, Mat4::identity());
        a.render.muscleActivations.assign(kBoneCount, 0.1f);
        char nameBuf[64];
        for (int b = 0; b < kBoneCount; ++b) {
            std::snprintf(nameBuf, sizeof(nameBuf), "a%d_%s", i, kBoneNames[b]);
            a.bodyIds[b] = mj_name2id(m_, mjOBJ_BODY, nameBuf);
        }
        for (int s = 0; s < kKpSites; ++s) {
            std::snprintf(nameBuf, sizeof(nameBuf), "a%d_%s", i, kSiteNames[s]);
            a.siteIds[s] = mj_name2id(m_, mjOBJ_SITE, nameBuf);
        }
        for (int j = 0; j < kActDim; ++j) {
            a.maxForce[j] = static_cast<float>(std::fabs(m_->actuator_forcerange[(a.actAdr + j) * 2 + 1]));
        }
        // Collect all geom IDs in this agent's entire subtree (including r_toe/l_toe)
        // so ParkAgent can disable contacts completely (eliminating phantom ncon!).
        a.geomIds.clear();
        const int rootBid = a.bodyIds[0];
        a.treeId = (rootBid >= 0) ? m_->body_treeid[rootBid] : -1;
        for (int b = 0; b < m_->nbody; ++b) {
            if (m_->body_rootid[b] == rootBid) {
                const int gadr = m_->body_geomadr[b];
                const int gnum = m_->body_geomnum[b];
                for (int g = gadr; g < gadr + gnum; ++g) {
                    a.geomIds.push_back(g);
                }
            }
        }
    }

    balls_.resize(kMaxBalls);
    for (int i = 0; i < kMaxBalls; ++i) {
        balls_[i].id = i + 1;
        balls_[i].qposAdr = kMaxAgents * 40 + i * 7;
        balls_[i].qvelAdr = kMaxAgents * 39 + i * 6;
        char bname[32];
        std::snprintf(bname, sizeof(bname), "ball%d", i);
        const int bid = mj_name2id(m_, mjOBJ_BODY, bname);
        if (bid >= 0 && m_->body_geomnum[bid] > 0) {
            balls_[i].geomId = m_->body_geomadr[bid];
            balls_[i].treeId = m_->body_treeid[bid];
        }
    }
    return true;
}

void MuJoCoSimulationCore::WakeTree(int treeId, bool neverSleep) {
    if (!m_ || !d_ || treeId < 0 || treeId >= m_->ntree) return;
    if (neverSleep) {
        m_->tree_sleep_policy[treeId] = mjSLEEP_NEVER;
    }
    constexpr int kAwakeVal = -(1 + mjMINAWAKE);
    if (d_->tree_asleep[treeId] >= 0) {
        // Safely unwind the full cyclic island list so no dangling sleep cycle remains
        int cur = treeId;
        for (int guard = 0; guard < m_->ntree && cur >= 0; ++guard) {
            const int nxt = d_->tree_asleep[cur];
            d_->tree_asleep[cur] = kAwakeVal;
            if (nxt == treeId) break;
            cur = nxt;
        }
    } else {
        d_->tree_asleep[treeId] = kAwakeVal;
    }
}

void MuJoCoSimulationCore::SleepTree(int treeId) {
    if (!m_ || !d_ || treeId < 0 || treeId >= m_->ntree) return;
    m_->tree_sleep_policy[treeId] = mjSLEEP_ALLOWED;
    // Parked trees have zero contacts, zero qvel, zero forces -> safe 1-tree self-cycle!
    const int dadr = m_->tree_dofadr[treeId];
    const int dnum = m_->tree_dofnum[treeId];
    const int badr = m_->tree_bodyadr[treeId];
    const int bnum = m_->tree_bodynum[treeId];
    if (dnum > 0) {
        std::memset(d_->qvel + dadr, 0, static_cast<size_t>(dnum) * sizeof(mjtNum));
        std::memset(d_->qacc + dadr, 0, static_cast<size_t>(dnum) * sizeof(mjtNum));
        std::memset(d_->qfrc_applied + dadr, 0, static_cast<size_t>(dnum) * sizeof(mjtNum));
        std::memset(d_->cdof_dot + 6 * dadr, 0, static_cast<size_t>(6 * dnum) * sizeof(mjtNum));
    }
    if (bnum > 0) {
        std::memset(d_->xfrc_applied + 6 * badr, 0, static_cast<size_t>(6 * bnum) * sizeof(mjtNum));
        std::memset(d_->cvel + 6 * badr, 0, static_cast<size_t>(6 * bnum) * sizeof(mjtNum));
    }
    if (d_->tree_asleep[treeId] >= 0) {
        // Already in a sleep cycle -> unwind first so no neighbor points at us before self-cycling
        WakeTree(treeId, false);
    }
    d_->tree_asleep[treeId] = treeId;
    d_->tree_awake[treeId] = 0;
}

void MuJoCoSimulationCore::SyncSleepArrays() {
    if (!m_ || !d_ || !(m_->opt.enableflags & mjENBL_SLEEP)) return;
    const int ntree = m_->ntree;
    const int nbody = m_->nbody;
    const int nv = m_->nv;
    int ntreeAwake = 0;
    for (int i = 0; i < ntree; ++i) {
        d_->tree_awake[i] = (d_->tree_asleep[i] < 0) ? 1 : 0;
        ntreeAwake += d_->tree_awake[i];
    }
    d_->ntree_awake = ntreeAwake;
    int nbodyAwake = 0;
    int nparentAwake = 0;
    for (int i = 0; i < nbody; ++i) {
        const int tid = m_->body_treeid[i];
        if (tid < 0) {
            d_->body_awake[i] = (m_->body_mocapid[m_->body_rootid[i]] >= 0) ? mjS_AWAKE : mjS_STATIC;
        } else {
            d_->body_awake[i] = d_->tree_awake[tid] ? mjS_AWAKE : mjS_ASLEEP;
        }
        if (d_->body_awake[i] != mjS_ASLEEP) d_->body_awake_ind[nbodyAwake++] = i;
        if (i && d_->body_awake[m_->body_parentid[i]] != mjS_ASLEEP) d_->parent_awake_ind[nparentAwake++] = i;
    }
    d_->nbody_awake = nbodyAwake;
    d_->nparent_awake = nparentAwake;
    int nvAwake = 0;
    for (int i = 0; i < nv; ++i) {
        const int bid = m_->dof_bodyid[i];
        if (m_->body_treeid[bid] >= 0 && d_->body_awake[bid] == mjS_AWAKE) {
            d_->dof_awake_ind[nvAwake++] = i;
        }
    }
    d_->nv_awake = nvAwake;
}

void MuJoCoSimulationCore::ResetAgentPose(AgentSlot& a, float x, float y, float z, float yaw) {
    a.active = true;
    WakeTree(a.treeId, true);
    a.inGetup = false;
    a.getupVariant = 0;
    a.getupRetryCount = 0;
    a.getupTimer = 0.0f;
    a.getupSwitchCount = 0;
    a.getupYawShift = 0.0f;
    a.gatherActive = false;
    a.gatherTimer = 0.0f;
    a.useRunPolicy = false;
    a.useSprintPolicy = false;
    a.runRampTimer = 0.0f;
    a.wideStanceHold = 0.0f;
    a.sprintDecelTimer = 0.0f;
    a.jogDecelTimer = 0.0f;
    a.narrowPhase = 0;
    a.narrowTimer = 0.0f;
    a.narrowCalmTimer = 0.0f;
    a.narrowCooldown = 0.0f;
    a.narrowPrevSwLatValid = false;
    a.apaPending = false;
    a.apaTimer = 0.0f;
    a.apaDur = 0.20f;
    a.behavior = AgentBehaviorState::IDLE_LOOK_AROUND;
    a.stateTimer = 4.5f + NextRand01() * 4.0f;
    a.stumbleTimer = 0.0f;
    a.settleTimer = 1.0f;
    a.lookTimer = 1.0f + NextRand01() * 2.2f;
    a.lookYawOffset = (NextRand01() - 0.5f) * 1.1f;
    a.lookPitchOffset = (NextRand01() - 0.5f) * 0.25f;
    a.lookYawSmooth = 0.0f;
    a.lookPitchSmooth = 0.0f;
    a.targetSpeed = 1.25f + 0.55f * NextRand01();
    a.targetYaw = yaw;
    a.walkPivoting = false;
    a.walkRamp = 0.0f;
    a.shufRightAir = false;
    a.shufLeftAir = false;
    a.shufLastX = x;
    a.shufLastY = y;
    a.shufLastTime = -10.0f;
    a.shufStreak = 0;
    a.shufEscalate = false;
    a.jumping = false;
    a.jumpHadAir = false;
    a.jumpStyle = 0;
    a.jumpTimer = 0.0f;
    a.jumpCooldown = 1.5f;
    a.jumpCmdSpeed = 1.5f;
    a.jumpTargetYaw = yaw;
    a.jumpObstacleId = -1;
    a.wanderGoalX = (NextRand01() - 0.5f) * 3.0f;
    a.wanderGoalY = (NextRand01() - 0.5f) * 3.0f;
    a.wanderTimer = 2.0f + NextRand01() * 3.0f;

    // Re-enable collisions for this active agent
    for (int g : a.geomIds) {
        m_->geom_contype[g] = 1;
        m_->geom_conaffinity[g] = 1;
    }

    std::memset(&d_->qpos[a.qposAdr], 0, 40 * sizeof(mjtNum));
    std::memset(&d_->qvel[a.qvelAdr], 0, 39 * sizeof(mjtNum));
    std::memset(&d_->ctrl[a.actAdr], 0, 33 * sizeof(mjtNum));
    std::memset(a.prevAct, 0, sizeof(a.prevAct));
    std::memset(a.filtAct, 0, sizeof(a.filtAct));

    d_->qpos[a.qposAdr + 0] = x;
    d_->qpos[a.qposAdr + 1] = y;
    d_->qpos[a.qposAdr + 2] = z;
    d_->qpos[a.qposAdr + 3] = std::cos(0.5f * yaw);
    d_->qpos[a.qposAdr + 6] = std::sin(0.5f * yaw);
    // Natural symmetric quiet-standing initial pose (zero forward velocity!)
    d_->qpos[a.qposAdr + 7 + 19] = -0.02; // r_hip_y
    d_->qpos[a.qposAdr + 7 + 26] = -0.02; // l_hip_y
    d_->qpos[a.qposAdr + 7 + 20] = -0.03; // r_hip_x
    d_->qpos[a.qposAdr + 7 + 27] =  0.03; // l_hip_x
    d_->qpos[a.qposAdr + 7 + 22] =  0.04; // r_knee
    d_->qpos[a.qposAdr + 7 + 29] =  0.04; // l_knee
}

void MuJoCoSimulationCore::ParkAgent(AgentSlot& a, int slotIdx) {
    a.active = false;
    // Disable collisions completely so parked agents generate ZERO contacts!
    for (int g : a.geomIds) {
        m_->geom_contype[g] = 0;
        m_->geom_conaffinity[g] = 0;
    }
    std::memset(&d_->qpos[a.qposAdr], 0, 40 * sizeof(mjtNum));
    std::memset(&d_->qvel[a.qvelAdr], 0, 39 * sizeof(mjtNum));
    std::memset(&d_->ctrl[a.actAdr], 0, 33 * sizeof(mjtNum));
    d_->qpos[a.qposAdr + 0] = 60.0 + (slotIdx % 8) * 4.0;
    d_->qpos[a.qposAdr + 1] = 60.0 + (slotIdx / 8) * 4.0;
    d_->qpos[a.qposAdr + 2] = 200.0;
    d_->qpos[a.qposAdr + 3] = 1.0;
    WakeTree(a.treeId, false); // keep awake until caller runs mj_kinematics + SleepTree!
}

void MuJoCoSimulationCore::ParkBall(BallSlot& b, int slotIdx) {
    b.active = false;
    b.life = 0.0f;
    if (b.geomId >= 0) {
        m_->geom_contype[b.geomId] = 0;
        m_->geom_conaffinity[b.geomId] = 0;
    }
    std::memset(&d_->qvel[b.qvelAdr], 0, 6 * sizeof(mjtNum));
    d_->qpos[b.qposAdr + 0] = 45.0 + slotIdx * 2.0;
    d_->qpos[b.qposAdr + 1] = 45.0;
    d_->qpos[b.qposAdr + 2] = 200.0;
    d_->qpos[b.qposAdr + 3] = 1.0;
    d_->qpos[b.qposAdr + 4] = 0.0;
    d_->qpos[b.qposAdr + 5] = 0.0;
    d_->qpos[b.qposAdr + 6] = 0.0;
    WakeTree(b.treeId, false); // keep awake until caller runs mj_kinematics + SleepTree!
}

void MuJoCoSimulationCore::SpawnAgent(Vec3 position) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!m_ || !d_) return;
    for (int i = 0; i < kMaxAgents; ++i) {
        auto& a = agents_[i];
        if (!a.active) {
            Vec3 mp = V2M(position);
            // If spawning near origin (e.g. [+] button), pick a clear spot on a spiral ring
            // so newly spawned agents stand cleanly instead of piling onto (0, 0).
            if (std::hypot(mp.x, mp.y) < 0.15f) {
                bool found = false;
                for (int attempt = 0; attempt < 48; ++attempt) {
                    const float angle = (attempt * 2.3999632f) + (i * 0.7f);
                    const float radius = 0.90f + 0.38f * std::sqrt(static_cast<float>(attempt));
                    const float cx = std::cos(angle) * radius;
                    const float cy = std::sin(angle) * radius;
                    bool clear = true;
                    for (const auto& other : agents_) {
                        if (!other.active) continue;
                        if (std::hypot(cx - static_cast<float>(d_->qpos[other.qposAdr + 0]),
                                       cy - static_cast<float>(d_->qpos[other.qposAdr + 1])) < 0.92f) {
                            clear = false;
                            break;
                        }
                    }
                    if (clear) {
                        mp.x = cx;
                        mp.y = cy;
                        mp.z = 0.95f * a.heightScale;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    mp.x = (NextRand01() - 0.5f) * 3.6f;
                    mp.y = (NextRand01() - 0.5f) * 3.6f;
                    mp.z = 0.95f * a.heightScale;
                }
            }
            const float spawnZ = std::max(0.922f * a.heightScale, mp.z);
            ResetAgentPose(a, mp.x, mp.y, spawnZ, NextRand01() * 2.0f * kPi - kPi);
            SyncSleepArrays();
            mj_forward(m_, d_);
            HPD_LOGI("MuJoCo spawned agent %d at (%.2f, %.2f, %.2f)", a.id, mp.x, mp.y, spawnZ);
            return;
        }
    }
}

void MuJoCoSimulationCore::RemoveLastAgent() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!m_ || !d_) return;
    int activeCount = 0;
    for (const auto& a : agents_) if (a.active) activeCount++;
    if (activeCount <= 1) return;
    for (int i = kMaxAgents - 1; i >= 0; --i) {
        if (agents_[i].active) {
            ParkAgent(agents_[i], i);
            SyncSleepArrays();
            mj_kinematics(m_, d_);
            SleepTree(agents_[i].treeId);
            SyncSleepArrays();
            mj_forward(m_, d_);
            return;
        }
    }
}

void MuJoCoSimulationCore::SetGlobalTarget(Vec3 worldPos) {
    std::lock_guard<std::mutex> lock(mutex_);
    // Keep ground-tap target inside the tighter visible camera stage (radius <= 2.50 m)
    float tx = worldPos.x;
    float tz = worldPos.z;
    const float r = std::hypot(tx, tz);
    constexpr float kMaxTargetRadius = 2.50f;
    if (r > kMaxTargetRadius) {
        const float s = kMaxTargetRadius / r;
        tx *= s;
        tz *= s;
    }
    targetActive_ = true;
    targetPos_ = {tx, 0.0f, tz};
    targetPulse_ = 0.0f;
    // Trigger 3-stage eye-head-trunk orienting sequence on the target receiver!
    for (auto& a : agents_) {
        if (!a.active) continue;
        if (lockedAgentId_ < 0 || a.id == lockedAgentId_) {
            const Vec3 mg = V2M(targetPos_);
            const float gx = mg.x - static_cast<float>(d_->qpos[a.qposAdr + 0]);
            const float gy = mg.y - static_cast<float>(d_->qpos[a.qposAdr + 1]);
            if (std::hypot(gx, gy) > 0.35f) {
                a.orientGoalYaw = std::atan2(gy, gx);
                a.orientActive = true;
                a.orientTimer = 0.0f;
                a.orientSpeedRamp = 0.0f;
                a.walkPivoting = true;
                a.walkRamp = 0.0f;
            }
        }
    }
}

void MuJoCoSimulationCore::ClearTarget() {
    std::lock_guard<std::mutex> lock(mutex_);
    targetActive_ = false;
}

void MuJoCoSimulationCore::SetLockedAgent(int agentId) {
    std::lock_guard<std::mutex> lock(mutex_);
    lockedAgentId_ = agentId;
}

void MuJoCoSimulationCore::ThrowBallAtAgent(int targetAgentId, Vec3 spawnPos, Vec3 initialVelocity) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!m_ || !d_) return;
    (void)targetAgentId;
    for (int i = 0; i < kMaxBalls; ++i) {
        if (!balls_[i].active) {
            auto& b = balls_[i];
            b.active = true;
            b.id = nextBallId_++;
            b.life = 10.0f;
            WakeTree(b.treeId, true);
            SyncSleepArrays();
            if (b.geomId >= 0) {
                m_->geom_contype[b.geomId] = 1;
                m_->geom_conaffinity[b.geomId] = 1;
            }
            const Vec3 mp = V2M(spawnPos);
            const Vec3 mv = V2M(initialVelocity);
            d_->qpos[b.qposAdr + 0] = mp.x;
            d_->qpos[b.qposAdr + 1] = mp.y;
            d_->qpos[b.qposAdr + 2] = mp.z;
            d_->qpos[b.qposAdr + 3] = 1.0;
            d_->qpos[b.qposAdr + 4] = 0.0;
            d_->qpos[b.qposAdr + 5] = 0.0;
            d_->qpos[b.qposAdr + 6] = 0.0;
            d_->qvel[b.qvelAdr + 0] = mv.x;
            d_->qvel[b.qvelAdr + 1] = mv.y;
            d_->qvel[b.qvelAdr + 2] = mv.z;
            d_->qvel[b.qvelAdr + 3] = NextRand01() * 12.0 - 6.0;
            d_->qvel[b.qvelAdr + 4] = NextRand01() * 12.0 - 6.0;
            d_->qvel[b.qvelAdr + 5] = NextRand01() * 12.0 - 6.0;
            EmitEvent(spawnPos, initialVelocity.normalized({0.0f, 1.0f, 0.0f}), 0.8f, kParticleSpark);
            return;
        }
    }
    // LRU recycling when all 48 balls are active so throws never silently drop!
    int oldestIdx = 0;
    for (int i = 1; i < kMaxBalls; ++i) {
        if (balls_[i].life < balls_[oldestIdx].life) oldestIdx = i;
    }
    {
        auto& b = balls_[oldestIdx];
        b.active = true;
        b.id = nextBallId_++;
        b.life = 10.0f;
        WakeTree(b.treeId, true);
        const Vec3 mp = V2M(spawnPos);
        const Vec3 mv = V2M(initialVelocity);
        d_->qpos[b.qposAdr + 0] = mp.x; d_->qpos[b.qposAdr + 1] = mp.y; d_->qpos[b.qposAdr + 2] = mp.z;
        d_->qpos[b.qposAdr + 3] = 1.0;  d_->qpos[b.qposAdr + 4] = 0.0;  d_->qpos[b.qposAdr + 5] = 0.0; d_->qpos[b.qposAdr + 6] = 0.0;
        d_->qvel[b.qvelAdr + 0] = mv.x; d_->qvel[b.qvelAdr + 1] = mv.y; d_->qvel[b.qvelAdr + 2] = mv.z;
        d_->qvel[b.qvelAdr + 3] = NextRand01() * 12.0 - 6.0;
        d_->qvel[b.qvelAdr + 4] = NextRand01() * 12.0 - 6.0;
        d_->qvel[b.qvelAdr + 5] = NextRand01() * 12.0 - 6.0;
        EmitEvent(spawnPos, initialVelocity.normalized({0.0f, 1.0f, 0.0f}), 0.8f, kParticleSpark);
    }
}

void MuJoCoSimulationCore::TriggerFloorImpulse(Vec3 worldImpulse) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!m_ || !d_) return;
    // Additive stacking on elastic 3-axis spring-floor (supports rapid 1/2/3-tap rhythms!)
    floorVel_ += worldImpulse * 0.085f;
    // Apply opposite inertial velocity kick directly to every active MuJoCo agent's root DOF
    const Vec3 mi = V2M(worldImpulse);
    for (auto& a : agents_) {
        if (!a.active) continue;
        d_->qvel[a.qvelAdr + 0] -= mi.x * 0.085;
        d_->qvel[a.qvelAdr + 1] -= mi.y * 0.085;
        d_->qvel[a.qvelAdr + 2] += std::fabs(mi.z) * 0.065;
        if (worldImpulse.length() > 1.5f) {
            a.hardImpact = true;
            a.hardImpactTimer = 0.70f;
            a.narrowPhase = 0;
            a.apaTimer = 0.0f;
            a.apaPending = false;
            a.behavior = AgentBehaviorState::STUMBLE;
            a.stumbleTimer = 0.45f;
        }
    }
    EmitEvent({0.0f, 0.04f, 0.0f}, {0.0f, 1.0f, 0.0f}, clampf(worldImpulse.length() * 0.16f, 0.6f, 2.5f), kParticleDust);
    HPD_LOGI("TriggerFloorImpulse world=(%.2f, %.2f, %.2f)", worldImpulse.x, worldImpulse.y, worldImpulse.z);
}

void MuJoCoSimulationCore::TriggerEarthquake(float intensity) {
    const float c = clampf(intensity, 0.0f, 1.0f);
    TriggerFloorImpulse({(NextRand01() - 0.5f) * 14.0f * c, 9.0f * c, (NextRand01() - 0.5f) * 14.0f * c});
}

void MuJoCoSimulationCore::SetFloorFriction(float friction) {
    std::lock_guard<std::mutex> lock(mutex_);
    floorFriction_ = clampf(friction, 0.03f, 2.0f);
    if (m_) {
        m_->geom_friction[0] = floorFriction_;
    }
}

void MuJoCoSimulationCore::SetGravityVector(Vec3 gravity) {
    std::lock_guard<std::mutex> lock(mutex_);
    baseGravity_ = gravity;
}

void MuJoCoSimulationCore::GatherAllToCenter() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!m_ || !d_) return;
    targetActive_ = false;
    int activeCount = 0;
    for (const auto& a : agents_) if (a.active) activeCount++;
    int slot = 0;
    for (auto& a : agents_) {
        if (!a.active) continue;
        float gx = 0.0f, gy = 0.0f;
        if (activeCount > 1) {
            if (slot < 6) {
                const int ringN = std::min(activeCount, 6);
                const float ang = (2.0f * kPi * slot) / ringN;
                const float rad = (ringN == 2) ? 0.62f : 0.88f;
                gx = std::cos(ang) * rad;
                gy = std::sin(ang) * rad;
            } else if (slot < 18) {
                const int ringN = std::min(activeCount - 6, 12);
                const float ang = (2.0f * kPi * (slot - 6)) / ringN + 0.25f;
                gx = std::cos(ang) * 1.48f;
                gy = std::sin(ang) * 1.48f;
            } else {
                const int ringN = std::max(1, activeCount - 18);
                const float ang = (2.0f * kPi * (slot - 18)) / ringN + 0.12f;
                gx = std::cos(ang) * 2.05f;
                gy = std::sin(ang) * 2.05f;
            }
        }
        slot++;
        a.gatherActive = true;
        a.gatherGoalX = gx;
        a.gatherGoalY = gy;
        a.gatherTimer = 15.0f;
        a.runRampTimer = 0.0f;
        a.walkPivoting = true;
        a.walkRamp = 0.0f;
        if (!a.inGetup) {
            const float curX = static_cast<float>(d_->qpos[a.qposAdr + 0]);
            const float curY = static_cast<float>(d_->qpos[a.qposAdr + 1]);
            if (std::hypot(gx - curX, gy - curY) > 0.35f) {
                a.orientGoalYaw = std::atan2(gy - curY, gx - curX);
                a.orientActive = true;
                a.orientTimer = 0.0f;
                a.orientSpeedRamp = 0.0f;
                if (a.behavior == AgentBehaviorState::IDLE_LOOK_AROUND) {
                    a.useSprintPolicy = (locoMode_ == 2 && sprintPolicy_.IsLoaded());
                    a.useRunPolicy = (locoMode_ == 1 && runPolicy_.IsLoaded());
                }
            }
        }
    }
    HPD_LOGI("GatherAllToCenter triggered for %d active agents (runMode=%d)", activeCount, runMode_ ? 1 : 0);
}

void MuJoCoSimulationCore::SetRunMode(bool enabled) {
    SetLocomotionMode(enabled ? 1 : 0);
}

void MuJoCoSimulationCore::TriggerJump(int agentId, int style) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!m_ || !d_ || !jumpPolicy_.IsLoaded()) return;

    AgentSlot* target = nullptr;
    const int wantedId = (agentId >= 0) ? agentId : lockedAgentId_;
    if (wantedId >= 0) {
        for (auto& a : agents_) {
            if (a.active && a.id == wantedId) { target = &a; break; }
        }
    }
    if (!target) {
        for (auto& a : agents_) {
            if (a.active && !a.inGetup) { target = &a; break; }
        }
    }
    if (!target || target->inGetup) return;

    const double* pq = &d_->qpos[target->qposAdr];
    const double* pv = &d_->qvel[target->qvelAdr];
    double rot[9];
    QuatToMat3(&pq[3], rot);
    if (rot[8] < 0.58 || pq[2] < 0.52 * target->heightScale) return;

    const float curBodyYaw = static_cast<float>(std::atan2(rot[3], rot[0]));
    const float hSpd = static_cast<float>(std::hypot(pv[0], pv[1]));
    int chosen = style;
    if (chosen < 0 || chosen > 4) {
        if (hSpd > 0.85f || (locoMode_ > 0 && target->behavior != AgentBehaviorState::IDLE_LOOK_AROUND)) {
            chosen = 0; // HURDLE when moving
        } else {
            chosen = 1 + (autoJumpCycle_++ % 4); // Cycle VERTICAL -> TUCK -> BROAD -> SPIN180
        }
    }

    WakeTree(target->treeId, true);
    target->jumping = true;
    target->jumpHadAir = false;
    target->jumpStyle = chosen;
    target->jumpTimer = 0.0f;
    target->jumpCooldown = 0.8f;
    target->orientActive = false;
    target->apaPending = false;
    target->apaTimer = 0.0f;
    target->narrowPhase = 0;
    target->wideStanceHold = 0.0f;
    target->hardImpact = false;
    target->postGetup = false;
    target->shufStreak = 0;
    target->shufEscalate = false;
    if (chosen == 0) {
        target->jumpCmdSpeed = clampf(std::max(hSpd, 1.35f), 1.15f, 3.80f);
        target->jumpTargetYaw = curBodyYaw;
    } else if (chosen == 3) {
        target->jumpCmdSpeed = 1.20f; // BROAD forward jump
        target->jumpTargetYaw = curBodyYaw;
    } else if (chosen == 4) {
        target->jumpCmdSpeed = 0.0f;  // SPIN180 upright turn-twist jump
        target->jumpTargetYaw = WrapAngle(curBodyYaw + 3.14159265f);
    } else {
        target->jumpCmdSpeed = 0.0f;  // VERTICAL / TUCK
        target->jumpTargetYaw = curBodyYaw;
    }
    HPD_LOGI("TriggerJump a%d style=%d hSpd=%.2f cmdSpd=%.2f",
             target->id, chosen, hSpd, target->jumpCmdSpeed);
}

void MuJoCoSimulationCore::SetLocomotionMode(int mode) {
    std::lock_guard<std::mutex> lock(mutex_);
    const int clamped = (mode <= 0) ? 0 : ((mode >= 2 && sprintPolicy_.IsLoaded()) ? 2 : 1);
    if (locoMode_ == clamped) return;
    locoMode_ = clamped;
    runMode_ = (locoMode_ > 0);
    for (auto& a : agents_) {
        if (!a.active || a.inGetup) continue;
        a.runRampTimer = 0.0f;
        if (locoMode_ == 2) {
            a.useSprintPolicy = true;
            a.useRunPolicy = false;
            a.hardImpact = false;
            a.postGetup = false;
            a.sprintDecelTimer = 0.0f;
            a.jogDecelTimer = 0.0f;
            a.narrowPhase = 0;
            a.apaPending = false;
            a.apaTimer = 0.0f;
            a.wideStanceHold = 0.0f;
            a.shufStreak = 0;
            a.shufEscalate = false;
            a.behavior = AgentBehaviorState::WANDER_SLOW;
            a.stateTimer = 8.0f;
            a.orientActive = false;
        } else if (locoMode_ == 1) {
            a.useSprintPolicy = false;
            if (runPolicy_.IsLoaded()) a.useRunPolicy = true;
            a.hardImpact = false;
            a.postGetup = false;
            a.sprintDecelTimer = 0.0f;
            a.jogDecelTimer = 0.0f;
            a.narrowPhase = 0;
            a.apaPending = false;
            a.apaTimer = 0.0f;
            a.wideStanceHold = 0.0f;
            a.shufStreak = 0;
            a.shufEscalate = false;
            a.behavior = AgentBehaviorState::WANDER_SLOW;
            a.stateTimer = 8.0f;
            a.orientActive = false;
        } else {
            // Decelerate smoothly: 0.50s sprint decel or 0.30s jog pre-decel -> stopPolicy_ -> IDLE!
            a.narrowPhase = 0;
            a.apaPending = false;
            a.apaTimer = 0.0f;
            if (a.behavior == AgentBehaviorState::WANDER_SLOW ||
                a.behavior == AgentBehaviorState::SOCIAL_AVOIDANCE ||
                a.behavior == AgentBehaviorState::MOVE_TO_USER_TARGET) {
                double rM[9];
                QuatToMat3(&d_->qpos[a.qposAdr + 3], rM);
                const float cYaw = static_cast<float>(std::atan2(rM[3], rM[0]));
                const float cSpd = static_cast<float>(std::hypot(d_->qvel[a.qvelAdr + 0], d_->qvel[a.qvelAdr + 1]));
                BeginCalmStop(a, cYaw, cSpd, -1.0f, 1.4f);
            } else {
                a.useRunPolicy = false;
                a.useSprintPolicy = false;
                a.sprintDecelTimer = 0.0f;
                a.jogDecelTimer = 0.0f;
            }
        }
    }
    HPD_LOGI("LocomotionMode set to %d (0=Walk 1=Jog 2=Sprint)", locoMode_);
}

void MuJoCoSimulationCore::OnResume() {
    std::lock_guard<std::mutex> lock(mutex_);
    stepAccum_ = 0.0f;
    floorDisp_ = {};
    floorVel_ = {};
    quakeOffsetY_ = 0.0f;
    quakeIntensity_ = 0.0f;
    quakeTimer_ = 0.0f;
    lastLogTime_ = static_cast<float>(simTime_);
    HPD_LOGI("MuJoCoSimulationCore::OnResume clock/floor reset at simTime=%.2fs", simTime_);
}

void MuJoCoSimulationCore::BeginCalmStop(AgentSlot& a, float curBodyYaw, float curSpd,
                                         float stateTimerSec, float settleSec) {
    a.behavior = AgentBehaviorState::STUMBLE;
    a.hardImpact = false;
    a.postGetup = false;
    a.wideStanceHold = 0.0f;
    a.apaPending = false;
    a.apaTimer = 0.0f;
    a.narrowPhase = 0;
    a.narrowTimer = 0.0f;
    a.narrowCalmTimer = 0.0f;
    a.sprintDecelTimer = a.useSprintPolicy ? 0.50f : 0.0f;
    a.jogDecelTimer = (!a.useSprintPolicy && a.useRunPolicy) ? 0.14f : 0.0f;
    a.stumbleTimer = a.useSprintPolicy ? 0.78f : (a.jogDecelTimer > 0.0f ? 0.35f : 0.25f);
    if (stateTimerSec > 0.0f) a.stateTimer = stateTimerSec;
    a.settleTimer = settleSec;
    a.orientActive = false;
    if (a.jogDecelTimer <= 0.0f && !a.useSprintPolicy) a.useRunPolicy = false;
    if (a.sprintDecelTimer <= 0.0f) a.useSprintPolicy = false;
    // Choose diverse athletic stopping style for stop_v6 (obs[148] + check-stop yaw):
    //   0.0 = Crisp-Plant, 0.5 = Deep-Knee Lunge Brake, 1.0 = Dynamic Quarter-Turn Check-Stop
    const float u = NextRand01();
    if (curSpd < 1.05f && a.sprintDecelTimer <= 0.0f && a.jogDecelTimer <= 0.0f) {
        a.stopStyle = (u < 0.68f) ? 0.0f : 0.5f;
        a.stopYawGoal = curBodyYaw;
    } else if (u < 0.30f) {
        a.stopStyle = 0.0f;
        a.stopYawGoal = curBodyYaw;
    } else if (u < 0.68f) {
        a.stopStyle = 0.5f;
        a.stopYawGoal = curBodyYaw;
    } else {
        a.stopStyle = 1.0f;
        const float dir = (NextRand01() < 0.5f) ? 1.0f : -1.0f;
        a.stopYawGoal = WrapAngle(curBodyYaw + dir * (0.48f + 0.12f * NextRand01()));
    }
}

void MuJoCoSimulationCore::RunAgentPolicy(AgentSlot& a) {
    const double* pq = &d_->qpos[a.qposAdr];
    const double* pv = &d_->qvel[a.qvelAdr];
    double rot[9];
    QuatToMat3(&pq[3], rot);
    const double upZ = rot[8];
    const double pz = pq[2];

    const AgentBehaviorState prevBehavior = a.behavior;
    // Physical state transitions (FALLEN / GETTING_UP / STUMBLE <-> IDLE_LOOK_AROUND)
    // Measured COM-to-foot-midpoint error needed for both transition gating & IDLE balance
    const int pelvisBid = a.bodyIds[0];
    const double* com = &d_->subtree_com[pelvisBid * 3];
    const double* rfPos = &d_->site_xpos[a.siteIds[7] * 3];
    const double* lfPos = &d_->site_xpos[a.siteIds[9] * 3];
    const double hLen = std::hypot(rot[0], rot[3]);
    const double ch = (hLen > 1e-6) ? (rot[0] / hLen) : 1.0;
    const double sh = (hLen > 1e-6) ? (rot[3] / hLen) : 0.0;
    const double comDx = com[0] - 0.5 * (rfPos[0] + lfPos[0]);
    const double comDy = com[1] - 0.5 * (rfPos[1] + lfPos[1]);
    const double eFwd = comDx * ch + comDy * sh; // exact zero-bias equilibrium matching unified_settle_r1!
    const double eLat = -comDx * sh + comDy * ch;
    const double vFwd = pv[0] * ch + pv[1] * sh;
    const double vLat = -pv[0] * sh + pv[1] * ch;
    const double pTilt = rot[2] * ch + rot[5] * sh;
    const double rTilt = -rot[2] * sh + rot[5] * ch;
    const double footLat = std::fabs(-(rfPos[0] - lfPos[0]) * sh + (rfPos[1] - lfPos[1]) * ch);
    const double footFwd = std::fabs( (rfPos[0] - lfPos[0]) * ch + (rfPos[1] - lfPos[1]) * sh);

    const float hS = a.heightScale;
    const float wS = a.widthScale;
    const float invH = 1.0f / std::max(0.5f, hS);
    const double latScale = 1.0 + 0.35 * (static_cast<double>(wS) - 1.0);
    const double eFwdN = eFwd * invH;
    const double eLatN = eLat * invH;
    const double vFwdN = vFwd * invH;
    const double vLatN = vLat * invH;

    if (!a.inGetup && (upZ < 0.55 || pz < 0.52 * hS)) {
        a.inGetup = true;
        a.hardImpact = false;
        a.postGetup = false;
        a.wideStanceHold = 0.0f;
        a.jogDecelTimer = 0.0f;
        a.sprintDecelTimer = 0.0f;
        a.narrowPhase = 0;
        a.narrowTimer = 0.0f;
        a.narrowCooldown = 0.0f;
        a.narrowPrevSwLatValid = false;
        a.apaPending = false;
        a.apaTimer = 0.0f;
        a.shufStreak = 0;
        a.shufEscalate = false;
        a.jumping = false;
        a.jumpHadAir = false;
        a.jumpStyle = 0;
        a.jumpTimer = 0.0f;
        a.jumpCooldown = 4.0f;
        a.jumpObstacleId = -1;
        a.gatherActive = false;
        a.getupTimer = 0.0f;
        a.getupSwitchCount = 0;
        a.getupYawShift = 0.0f;
        a.behavior = AgentBehaviorState::FALLEN;
        // Diverse pure-physics get-up per fall: 45% calm_v5, 25% crisp_r90, 30% subdued_v6
        // On consecutive re-fall, automatically fall back to 50/50 calm_v5/crisp_r90 for guaranteed recovery!
        if (a.getupRetryCount >= 1) {
            a.getupVariant = (NextRand01() < 0.5f) ? 0 : 1;
        } else {
            const float u = NextRand01();
            if (u < 0.45f) a.getupVariant = 0;
            else if (u < 0.70f) a.getupVariant = 1;
            else a.getupVariant = 2;
        }
        a.getupRetryCount++;
    } else if (a.inGetup && upZ > 0.86 && pz > 0.82 * hS) {
        a.inGetup = false;
        a.getupTimer = 0.0f;
        a.getupSwitchCount = 0;
        a.getupYawShift = 0.0f;
        // Post-getup wide split: recovery_r3 recoveryPolicy_ -> 24/24 exits, 32/32 kicks, 0.26s settle!
        a.hardImpact = true;
        a.postGetup = true;
        a.wideStanceHold = 0.0f;
        a.narrowPhase = 0;
        a.narrowTimer = 0.0f;
        a.narrowCalmTimer = 0.0f;
        a.narrowCooldown = 0.55f;
        a.narrowPrevSwLatValid = false;
        a.jogDecelTimer = 0.0f;
        a.sprintDecelTimer = 0.0f;
        a.hardImpactTimer = 1.60f;
        a.behavior = AgentBehaviorState::STUMBLE;
        a.stumbleTimer = 0.25f;
        a.shufStreak = 0;
        a.shufEscalate = false;
        a.settleTimer = 1.6f;
    } else if (a.inGetup) {
        a.getupTimer += kControlDt;
        // Stuck get-up rescue: if unable to stand after 4.0s, switch to a DIFFERENT policy variant
        // and shift target roll yaw (pure physics — zero external force!) instead of looping endlessly.
        if (a.getupTimer >= 4.0f) {
            const int prevVar = a.getupVariant;
            a.getupSwitchCount++;
            if (a.getupSwitchCount >= 4) {
                a.getupVariant = 1; // crisp_r90 highest recovery authority after prolonged struggle
            } else {
                a.getupVariant = (a.getupVariant + 1) % 3;
            }
            constexpr float kYawShifts[4] = {0.0f, 1.5708f, 3.14159f, -1.5708f};
            a.getupYawShift = kYawShifts[a.getupSwitchCount % 4];
            for (int j = 0; j < kActDim; ++j) {
                a.prevAct[j] *= 0.25f;
                a.filtAct[j] *= 0.25f;
            }
            a.getupTimer = 0.0f;
            HPD_LOGI("GetUp stuck switch a%d: var %d->%d yawShift=%.0fd (#%d)",
                     a.id, prevVar, a.getupVariant, a.getupYawShift * 57.2958f, a.getupSwitchCount);
        }
        a.behavior = (pz > 0.36 * hS || upZ > 0.45) ? AgentBehaviorState::GETTING_UP : AgentBehaviorState::FALLEN;
    }
    if (a.jumpCooldown > 0.0f) a.jumpCooldown = std::max(0.0f, a.jumpCooldown - kControlDt);

    // Track real foot-lift-then-plant steps (<=30cm) during STUMBLE so stop_r4a/recovery_r4a
    // cannot linger in 6-15 step micro-shuffles under pushes, leans, or tilt.
    if (a.behavior == AgentBehaviorState::STUMBLE && !a.inGetup && a.narrowPhase == 0) {
        const float rz = static_cast<float>(rfPos[2]);
        const float lz = static_cast<float>(lfPos[2]);
        if (rz > 0.045f) a.shufRightAir = true;
        if (lz > 0.045f) a.shufLeftAir = true;
        auto onPlant = [&](float fx, float fy) {
            const float nowT = static_cast<float>(simTime_);
            if (a.shufLastTime > -5.0f && (nowT - a.shufLastTime) >= 0.08f) {
                const float sl = std::hypot(fx - a.shufLastX, fy - a.shufLastY);
                if (sl <= 0.30f) {
                    a.shufStreak++;
                    if (!a.shufEscalate && a.shufStreak >= 2 && impactPolicy_.IsLoaded()) {
                        a.shufEscalate = true;
                        a.hardImpact = true;
                        a.postGetup = false;
                        a.wideStanceHold = 0.0f;
                        HPD_LOGI("Shuffle->impact escalate a%d (streak=%d sl=%.2fm)", a.id, a.shufStreak, sl);
                    }
                } else {
                    a.shufStreak = 0;
                }
            }
            a.shufLastX = fx;
            a.shufLastY = fy;
            a.shufLastTime = nowT;
        };
        if (a.shufRightAir && rz < 0.032f) {
            a.shufRightAir = false;
            onPlant(static_cast<float>(rfPos[0]), static_cast<float>(rfPos[1]));
        }
        if (a.shufLeftAir && lz < 0.032f) {
            a.shufLeftAir = false;
            onPlant(static_cast<float>(lfPos[0]), static_cast<float>(lfPos[1]));
        }
    } else {
        a.shufRightAir = false;
        a.shufLeftAir = false;
        a.shufLastTime = -10.0f;
        a.shufStreak = 0;
    }

    // Active diverse pure-physics jump phase progression (post-apex touchdown exit; outcome 100% pure physics!)
    if (a.jumping && !a.inGetup) {
        a.jumpTimer += kControlDt;
        const float mfz = static_cast<float>(std::min(rfPos[2], lfPos[2]));
        const bool isHurdle = (a.jumpStyle == 0);
        const float airMinT = isHurdle ? 0.30f : 0.28f;
        const float airMinH = (isHurdle ? 0.20f : 0.16f) * hS;
        const float landMaxH = (isHurdle ? 0.06f : 0.055f) * hS;
        const float maxDur = isHurdle ? 1.04f : 1.18f;
        if (a.jumpTimer >= airMinT && mfz > airMinH) a.jumpHadAir = true;
        if ((a.jumpHadAir && mfz < landMaxH) || a.jumpTimer >= maxDur) {
            const bool wasStandingJump = !isHurdle;
            a.jumping = false;
            a.jumpHadAir = false;
            a.jumpStyle = 0;
            a.jumpTimer = 0.0f;
            a.jumpCooldown = wasStandingJump ? 0.9f : (4.5f + NextRand01() * 2.5f);
            const bool runningMode = (locoMode_ > 0) && (a.useRunPolicy || a.useSprintPolicy);
            if (wasStandingJump) {
                if (upZ > 0.85 && std::hypot(pv[0], pv[1]) < 0.75) {
                    a.behavior = AgentBehaviorState::IDLE_LOOK_AROUND;
                    a.stateTimer = 3.0f + NextRand01() * 2.0f;
                    a.settleTimer = 0.0f;
                } else {
                    a.behavior = AgentBehaviorState::STUMBLE;
                    a.hardImpact = (upZ < 0.80);
                    a.postGetup = false;
                    a.shufEscalate = false;
                    a.stumbleTimer = 0.26f;
                    a.settleTimer = 1.2f;
                }
            } else if (!runningMode || upZ < 0.85) {
                a.behavior = AgentBehaviorState::STUMBLE;
                a.hardImpact = true;
                a.postGetup = false;
                a.shufEscalate = false;
                a.stumbleTimer = 0.30f;
                a.settleTimer = 1.4f;
            }
        }
    }

    // Compute otolith gravity vector early so single-step narrow & APA know whether floor is flat
    const Vec3 gM = V2M(baseGravity_);
    const float gNorm = std::max(1e-3f, std::sqrt(gM.x * gM.x + gM.y * gM.y + gM.z * gM.z));
    const float gF = static_cast<float>((gM.x * ch + gM.y * sh) / gNorm);
    const float gL = static_cast<float>((-gM.x * sh + gM.y * ch) / gNorm);
    const float gMag = std::hypot(gF, gL);
    const bool tilted = (gMag > 0.02f);

    if (a.narrowCooldown > 0.0f) a.narrowCooldown = std::max(0.0f, a.narrowCooldown - kControlDt);
    const double chestUpZ_cur = d_->xmat[a.bodyIds[kBoneChest] * 9 + 8];
    if (a.behavior == AgentBehaviorState::STUMBLE && !a.inGetup) {
        a.stumbleTimer -= kControlDt;
        const double hSpd = std::hypot(pv[0], pv[1]);
        const double aSpd = std::hypot(pv[3], pv[4]);
        const bool feetOk = (footLat <= 0.32 * latScale && footFwd <= 0.22 * hS);
        // Hof (2005) Capture Point (XCoM = e + v/sqrt(g/L), omega0 = 3.16): prevents post-getup slow tiptoe sway!
        const double xcomF = eFwdN + vFwdN / 3.16;
        const double xcomL = eLatN + vLatN / 3.16;
        const bool comOk  = (std::fabs(eFwdN) <= 0.08 && std::fabs(eLatN) <= 0.08 &&
                             std::fabs(xcomF) <= 0.090 && std::fabs(xcomL) <= 0.090 &&
                             chestUpZ_cur > (tilted ? 0.905 : 0.945));
        if (a.hardImpact) {
            a.hardImpactTimer -= kControlDt;
            // Keep recoveryPolicy_ active all the way until truly calm IDLE entry!
        }
        // Safety abort / bilateral-dwell exit for single-step wide->narrow (narrowPolicy_ RL + PD fallback)
        const bool bothFeetDown = (rfPos[2] < 0.034 * hS && lfPos[2] < 0.034 * hS);
        if (a.narrowPhase > 0) {
            if (narrowPolicy_.IsLoaded()) {
                a.narrowTimer += kControlDt;
                const bool calmBilat = (a.narrowTimer >= 0.34f && bothFeetDown && feetOk &&
                                        upZ > 0.89 && chestUpZ_cur > 0.945 && pz > 0.82 * hS &&
                                        hSpd < 0.14 && aSpd < 0.85 &&
                                        std::fabs(eFwdN) <= 0.070 && std::fabs(eLatN) <= 0.070 &&
                                        std::fabs(xcomF) <= 0.065 && std::fabs(xcomL) <= 0.065);
                a.narrowCalmTimer = calmBilat ? (a.narrowCalmTimer + kControlDt) : 0.0f;
                if (a.narrowCalmTimer >= 0.30f) {
                    a.narrowPhase = 0;
                    a.narrowTimer = 0.0f;
                    a.narrowCalmTimer = 0.0f;
                    a.narrowCooldown = 1.2f;
                    a.hardImpact = false;
                    a.postGetup = false;
                    a.wideStanceHold = 0.0f;
                    a.shufStreak = 0;
                    a.shufEscalate = false;
                    a.getupRetryCount = 0;
                    a.behavior = AgentBehaviorState::IDLE_LOOK_AROUND;
                    a.stateTimer = runMode_ ? 0.25f : (7.0f + NextRand01() * 5.0f);
                    a.settleTimer = 1.5f;
                    a.crouch = 0.35f;
                    a.useSprintPolicy = (locoMode_ == 2 && sprintPolicy_.IsLoaded());
                    a.useRunPolicy = (locoMode_ == 1 && runPolicy_.IsLoaded());
                } else if (upZ < 0.78 || chestUpZ_cur < 0.88 || pz < 0.68 * hS ||
                           floorFriction_ < 0.40f || tilted || a.narrowTimer >= 2.10f) {
                    a.narrowPhase = 0;
                    a.narrowTimer = 0.0f;
                    a.narrowCalmTimer = 0.0f;
                    a.narrowCooldown = 1.6f;
                    a.hardImpact = true;
                    a.postGetup = true;
                    a.stumbleTimer = 0.25f;
                }
            } else if (upZ < 0.84 || chestUpZ_cur < 0.92 || pz < 0.70 * hS || floorFriction_ < 0.40f || tilted ||
                       aSpd > 2.2 || hSpd > 0.85 || std::fabs(eFwdN) > 0.15 || std::fabs(vFwdN) > 0.45) {
                a.narrowPhase = 0;
                a.narrowTimer = 0.0f;
                a.narrowCalmTimer = 0.0f;
                a.narrowCooldown = 1.6f;
                a.narrowPrevSwLatValid = false;
                a.hardImpact = true;
                a.postGetup = true;
                a.stumbleTimer = 0.30f;
            }
        }
        // Pure-physics unilateral weight-shift -> single lifted step -> bilateral 50/50 wide->narrow trigger!
        // With narrowPolicy_ (v2.14.0), handles BOTH lateral (>0.32*latScale) AND diagonal/fore-aft (>0.20*hS) splits!
        const bool needNarrowRl = (footLat > 0.32 * latScale || footFwd > 0.20 * hS);
        const bool canSingleStep = narrowPolicy_.IsLoaded()
            ? (a.behavior == AgentBehaviorState::STUMBLE && a.narrowPhase == 0 && a.narrowCooldown <= 0.0f &&
               floorFriction_ >= 0.40f && !tilted && bothFeetDown &&
               a.sprintDecelTimer <= 0.0f && a.jogDecelTimer <= 0.0f &&
               needNarrowRl && footLat <= 0.64 * hS && footFwd <= 0.36 * hS &&
               upZ > 0.88 && chestUpZ_cur > 0.945 && pz > 0.80 * hS && hSpd < 0.26 && aSpd < 1.05 &&
               std::fabs(eFwdN) <= 0.12 && std::fabs(eLatN) <= 0.13)
            : (a.narrowPhase == 0 && a.narrowCooldown <= 0.0f && floorFriction_ >= 0.40f && !tilted &&
               footLat > 0.36 * latScale && footLat <= 0.62 * hS && footFwd <= 0.18 * hS &&
               upZ > 0.89 && chestUpZ_cur > 0.955 && pz > 0.80 * hS && hSpd < 0.20 && aSpd < 0.85 &&
               std::fabs(eFwdN) <= 0.09 && std::fabs(eLatN) <= 0.11);
        if (canSingleStep) {
            a.wideStanceHold += kControlDt;
            const float holdReq = narrowPolicy_.IsLoaded() ? 0.04f : 0.14f;
            if (a.wideStanceHold >= holdReq) {
                a.narrowPhase = 1;
                a.narrowTimer = 0.0f;
                a.narrowCalmTimer = 0.0f;
                a.narrowYaw0 = static_cast<float>(std::atan2(sh, ch));
                a.narrowPrevSwLatValid = false;
                // Choose natural stance foot: front foot on fore-aft/diagonal splits, else closer foot to COM
                const double rfProj = rfPos[0] * ch + rfPos[1] * sh;
                const double lfProj = lfPos[0] * ch + lfPos[1] * sh;
                if (footFwd > 0.08 * hS) {
                    a.narrowSide = (lfProj > rfProj) ? 1.0f : -1.0f;
                } else {
                    const double dL = std::hypot(com[0] - lfPos[0], com[1] - lfPos[1]);
                    const double dR = std::hypot(com[0] - rfPos[0], com[1] - rfPos[1]);
                    a.narrowSide = (dL <= dR + 0.01) ? 1.0f : -1.0f;
                }
                a.wideStanceHold = 0.0f;
                a.shufStreak = 0;
                a.shufEscalate = false;
                HPD_LOGI("Single-step wide->narrow a%d (rl=%d fL=%.2f fF=%.2f side=%+.0f)",
                         a.id, narrowPolicy_.IsLoaded() ? 1 : 0, footLat, footFwd, a.narrowSide);
            }
        } else if (a.narrowPhase == 0) {
            // Fallback for extreme splits (>0.60*hS) or ICE: route to recoveryPolicy_
            const bool allowWideHo = (!a.shufEscalate) || (hSpd < 0.12);
            if (!a.postGetup && allowWideHo && !feetOk && upZ > 0.86 && pz > 0.79 * hS &&
                hSpd < 0.25 && aSpd < 1.0 && std::fabs(eFwdN) <= 0.12 && std::fabs(eLatN) <= 0.12) {
                a.wideStanceHold += kControlDt;
                if (a.wideStanceHold >= 0.45f) {
                    a.postGetup = true;
                    a.hardImpact = true;
                    a.wideStanceHold = 0.0f;
                    HPD_LOGI("Wide-stance handoff to recoveryPolicy a%d (fL=%.2f fF=%.2f)", a.id, footLat, footFwd);
                }
            } else {
                a.wideStanceHold = 0.0f;
            }
        }
        // Strict calm-settle exit (requires Capture Point XCoM <= 0.090 & decel timers finished!)
        if (a.narrowPhase == 0 && a.stumbleTimer <= 0.0f && a.sprintDecelTimer <= 0.0f && a.jogDecelTimer <= 0.0f &&
            upZ > 0.89 && pz > 0.82 * hS && hSpd < 0.25 && aSpd < 1.0 && feetOk && comOk) {
            a.hardImpact = false;
            a.postGetup = false;
            a.wideStanceHold = 0.0f;
            a.shufStreak = 0;
            a.shufEscalate = false;
            a.getupRetryCount = 0;
            a.behavior = AgentBehaviorState::IDLE_LOOK_AROUND;
            a.stateTimer = runMode_ ? 0.25f : (7.0f + NextRand01() * 5.0f);
            a.settleTimer = 1.4f;
            a.crouch = 0.5f; // absorb residual COM sway with soft knees/hips before straightening!
            a.useSprintPolicy = (locoMode_ == 2 && sprintPolicy_.IsLoaded());
            a.useRunPolicy = (locoMode_ == 1 && runPolicy_.IsLoaded());
        }
    } else if (!a.jumping && !a.inGetup && (std::hypot(pv[3], pv[4]) > 2.8 || upZ < 0.72)) {
        // Real hard impact (ball hit, heavy collision) -> engage impactPolicy_!
        a.behavior = AgentBehaviorState::STUMBLE;
        a.hardImpact = true;
        a.postGetup = false;
        a.narrowPhase = 0;
        a.apaPending = false;
        a.apaTimer = 0.0f;
        a.wideStanceHold = 0.0f;
        a.jogDecelTimer = 0.0f;
        a.sprintDecelTimer = 0.0f;
        a.shufStreak = 0;
        a.shufEscalate = false;
        a.hardImpactTimer = 0.85f;
        a.stumbleTimer = 0.45f;
    }
    if (a.settleTimer > 0.0f) a.settleTimer = std::max(0.0f, a.settleTimer - kControlDt);

    // 4-State Autonomous Calm Behavior FSM (IDLE_LOOK_AROUND / WANDER_SLOW / SOCIAL_AVOIDANCE / MOVE_TO_USER_TARGET)
    const float curX = static_cast<float>(pq[0]);
    const float curY = static_cast<float>(pq[1]);
    float goalX = curX, goalY = curY;
    float tgtSpd = 0.0f;

    if (!a.inGetup && a.behavior != AgentBehaviorState::STUMBLE) {
        const bool isTargetReceiver = targetActive_ && (lockedAgentId_ < 0 || a.id == lockedAgentId_);
        if (a.gatherActive) {
            a.gatherTimer -= kControlDt;
            a.behavior = AgentBehaviorState::MOVE_TO_USER_TARGET;
            goalX = a.gatherGoalX;
            goalY = a.gatherGoalY;
            const float dist = std::hypot(goalX - curX, goalY - curY);
            const float gatherDone = a.useSprintPolicy ? 0.52f : (a.useRunPolicy ? 0.42f : 0.36f);
            if (dist < gatherDone || a.gatherTimer <= 0.0f) {
                a.gatherActive = false;
                BeginCalmStop(a, static_cast<float>(std::atan2(sh, ch)),
                              static_cast<float>(std::hypot(pv[0], pv[1])),
                              6.5f + NextRand01() * 4.5f, 1.4f);
                tgtSpd = 0.0f;
            } else if (locoMode_ == 2 && sprintPolicy_.IsLoaded()) {
                a.useSprintPolicy = true;
                a.useRunPolicy = false;
                a.runRampTimer = std::min(1.0f, a.runRampTimer + kControlDt * 0.95f);
                tgtSpd = 1.70f + 2.70f * a.runRampTimer;
            } else if (locoMode_ == 1 && runPolicy_.IsLoaded()) {
                a.useSprintPolicy = false;
                a.useRunPolicy = true;
                a.runRampTimer = std::min(1.0f, a.runRampTimer + kControlDt * 1.3f);
                tgtSpd = 1.65f + 0.90f * a.runRampTimer;
            } else {
                tgtSpd = clampf(dist * 1.2f, 1.30f, 1.75f);
            }
        } else if (isTargetReceiver) {
            a.behavior = AgentBehaviorState::MOVE_TO_USER_TARGET;
            const Vec3 mg = V2M(targetPos_);
            goalX = mg.x; goalY = mg.y;
            const float dist = std::hypot(goalX - curX, goalY - curY);
            const float tgtDone = a.useSprintPolicy ? 0.48f : (a.useRunPolicy ? 0.38f : 0.30f);
            if (dist < tgtDone) {
                targetActive_ = false;
                BeginCalmStop(a, static_cast<float>(std::atan2(sh, ch)),
                              static_cast<float>(std::hypot(pv[0], pv[1])),
                              5.5f + NextRand01() * 4.5f, 1.6f);
                tgtSpd = 0.0f;
            } else if (locoMode_ == 2 && sprintPolicy_.IsLoaded()) {
                a.useSprintPolicy = true;
                a.useRunPolicy = false;
                a.runRampTimer = std::min(1.0f, a.runRampTimer + kControlDt * 0.95f);
                tgtSpd = 1.70f + 2.80f * a.runRampTimer;
            } else if (locoMode_ == 1 && runPolicy_.IsLoaded()) {
                a.useSprintPolicy = false;
                a.useRunPolicy = true;
                a.runRampTimer = std::min(1.0f, a.runRampTimer + kControlDt * 1.2f);
                tgtSpd = 1.65f + 1.00f * a.runRampTimer;
            } else {
                tgtSpd = clampf(dist * 1.15f, 0.90f, 1.85f);
            }
        } else if (locoMode_ == 2 && sprintPolicy_.IsLoaded()) {
            // Spacious track lap for full-out sprinting (r=4.2..5.0m keeps centripetal <= 0.45G within mu=1.0!)
            a.useSprintPolicy = true;
            a.useRunPolicy = false;
            a.behavior = AgentBehaviorState::WANDER_SLOW;
            a.runRampTimer = std::min(1.0f, a.runRampTimer + kControlDt * 0.90f);
            const float lapRadius = 4.20f + 0.40f * static_cast<float>(a.id % 3);
            const float curAng = std::atan2(curY, curX);
            const float lookAheadAng = curAng + 0.50f;
            goalX = std::cos(lookAheadAng) * lapRadius;
            goalY = std::sin(lookAheadAng) * lapRadius;
            tgtSpd = (1.70f + (2.10f + 0.25f * static_cast<float>(a.id % 3)) * a.runRampTimer) * hS;
        } else if (locoMode_ == 1 && runPolicy_.IsLoaded()) {
            // Continuous circular jogging/running laps (r=2.65..3.15m); smooth inward spiral if returning from SPR (r>3.8m)!
            a.useSprintPolicy = false;
            a.useRunPolicy = true;
            a.behavior = AgentBehaviorState::WANDER_SLOW;
            a.runRampTimer = std::min(1.0f, a.runRampTimer + kControlDt * 1.1f);
            const float lapRadius = 2.65f + 0.25f * static_cast<float>(a.id % 3);
            const float curR = std::hypot(curX, curY);
            const float targetR = (curR > lapRadius + 0.6f) ? std::max(lapRadius, curR - 1.10f) : lapRadius;
            const float curAng = std::atan2(curY, curX);
            const float lookAheadAng = curAng + 0.52f;
            goalX = std::cos(lookAheadAng) * targetR;
            goalY = std::sin(lookAheadAng) * targetR;
            tgtSpd = 1.75f + (0.50f + 0.20f * static_cast<float>(a.id % 3)) * a.runRampTimer;
        } else {
            a.stateTimer -= kControlDt;
            a.lookTimer -= kControlDt;
            a.breathPhase += kControlDt * 1.45f;
            if (a.lookTimer <= 0.0f) {
                // Occasionally glance left/right/slightly up-down, or return straight ahead
                if (NextRand01() < 0.25f) {
                    a.lookYawOffset = 0.0f;
                    a.lookPitchOffset = 0.0f;
                } else {
                    a.lookYawOffset = (NextRand01() - 0.5f) * 1.65f;   // +/- 47 deg clear gaze
                    a.lookPitchOffset = (NextRand01() - 0.5f) * 0.40f; // +/- 11 deg
                }
                a.lookTimer = 1.4f + NextRand01() * 2.2f;
            }
            a.lookYawSmooth += (a.lookYawOffset - a.lookYawSmooth) * 0.12f;
            a.lookPitchSmooth += (a.lookPitchOffset - a.lookPitchSmooth) * 0.12f;

            if (a.behavior == AgentBehaviorState::MOVE_TO_USER_TARGET) {
                a.behavior = AgentBehaviorState::IDLE_LOOK_AROUND;
                a.stateTimer = 4.5f + NextRand01() * 4.0f;
            }

            if (a.behavior == AgentBehaviorState::IDLE_LOOK_AROUND) {
                tgtSpd = 0.0f;
                a.useRunPolicy = false;
                if (a.stateTimer <= 0.0f) {
                    if (NextRand01() < 0.28f) {
                        a.behavior = AgentBehaviorState::WANDER_SLOW;
                        // Tight visible stage bounds (r <= 1.75 m so nobody wanders out of view!)
                        const float ang = NextRand01() * 2.0f * kPi;
                        const float rad = 0.45f + 1.30f * std::sqrt(NextRand01());
                        a.wanderGoalX = std::cos(ang) * rad;
                        a.wanderGoalY = std::sin(ang) * rad;
                        a.stateTimer = 2.8f + NextRand01() * 2.0f;
                        // Trigger 3-stage eye-head-trunk orienting sequence toward the new wander goal
                        a.orientGoalYaw = std::atan2(a.wanderGoalY - curY, a.wanderGoalX - curX);
                        a.orientActive = true;
                        a.orientTimer = 0.0f;
                        a.orientSpeedRamp = 0.0f;
                        a.walkPivoting = true;
                        a.walkRamp = 0.0f;
                    } else {
                        a.stateTimer = 6.5f + NextRand01() * 5.0f;
                    }
                }
            } else {
                // WANDER_SLOW (brief calm stroll inside tight stage boundary, then ALWAYS stop back to IDLE!)
                const float rFromCenter = std::hypot(curX, curY);
                if (rFromCenter > 2.00f) {
                    a.wanderGoalX = (NextRand01() - 0.5f) * 1.0f;
                    a.wanderGoalY = (NextRand01() - 0.5f) * 1.0f;
                }
                goalX = a.wanderGoalX; goalY = a.wanderGoalY;
                const float d2 = std::hypot(goalX - curX, goalY - curY);
                if (d2 < 0.50f || a.stateTimer <= 0.0f) {
                    // Calm stop via stop_v6 (hardImpact=false) -> bold athletic low-step stop to IDLE!
                    BeginCalmStop(a, static_cast<float>(std::atan2(sh, ch)),
                                  static_cast<float>(std::hypot(pv[0], pv[1])),
                                  7.0f + NextRand01() * 5.0f, 1.6f);
                    tgtSpd = 0.0f;
                } else {
                    // Planned Gait Termination (PGT): smoothly ease pace in final 0.55m before stopping
                    tgtSpd = (d2 < 1.05f) ? clampf(0.62f + (d2 - 0.50f) * 0.51f, 0.62f, 0.90f) : 0.90f;
                }
            }
        }

        // SOCIAL_AVOIDANCE: reduce sharply during Gather (otherwise 1.15m push blasts ring outward!)
        // and soften during Jog/Sprint laps so tight swerves don't trigger choppy stutter steps!
        const float avoidRad = a.gatherActive ? 0.62f : ((locoMode_ > 0) ? 0.85f : 1.15f);
        const float avoidWt  = a.gatherActive ? 0.25f : ((locoMode_ > 0) ? 0.45f : 1.35f);
        float avoidX = 0.0f, avoidY = 0.0f;
        for (const auto& other : agents_) {
            if (!other.active || other.id == a.id) continue;
            const float ox = curX - static_cast<float>(d_->qpos[other.qposAdr + 0]);
            const float oy = curY - static_cast<float>(d_->qpos[other.qposAdr + 1]);
            const float od = std::hypot(ox, oy);
            // Skip repulsion for a fallen person we haven't declined to hurdle yet (or while mid-jump!)
            const bool otherDown = other.inGetup || (static_cast<float>(d_->qpos[other.qposAdr + 2]) < 0.55f * other.heightScale);
            if (otherDown && jumpPolicy_.IsLoaded() && (a.jumping || a.jumpObstacleId != other.id)) continue;
            if (od > 1e-3f && od < avoidRad) {
                const float w = (avoidRad - od) / avoidRad;
                avoidX += (ox / od) * w * avoidWt;
                avoidY += (oy / od) * w * avoidWt;
                if (a.behavior == AgentBehaviorState::WANDER_SLOW && !runMode_) {
                    a.behavior = AgentBehaviorState::SOCIAL_AVOIDANCE;
                }
            }
        }
        goalX += avoidX;
        goalY += avoidY;
    }

    // Tight invisible stage fence: if pushed or drifted outside bounds, steer inward
    // (skip hard (0,0) U-turn during JOG because lap controller above already spirals smoothly inward from SPR!)
    const float rCenter = std::hypot(curX, curY);
    const float fenceR = (locoMode_ == 2) ? 5.60f : ((locoMode_ == 1) ? 5.20f : 2.25f);
    if (rCenter > fenceR && !a.inGetup && a.behavior != AgentBehaviorState::MOVE_TO_USER_TARGET) {
        goalX = 0.0f;
        goalY = 0.0f;
        if (tgtSpd < 0.75f) tgtSpd = 0.90f;
    }

    // Heading angle from MuJoCo body X-axis projected on floor
    const float curBodyYaw = static_cast<float>(std::atan2(sh, ch));

    // Biomechanical 4-stage orienting sequence (Gaze -> Head -> Shoulders/Chest -> Whole-Body Turn & Walk):
    //   Stage 0 (0.00-0.10s): Gaze onset; head begins turning toward target side while body holds calm.
    //   Stage 1 (0.10-0.28s): Head (neck_z) turns up to +/-65 deg toward target; shoulders begin trailing.
    //   Stage 2 (0.24-0.52s): Shoulders/trunk (chest_z + abdomen_z) rotate strongly; pelvis starts turning.
    //   Stage 3 (0.46s+):     Whole-body pelvis turn & walk departure; head/trunk unwind to neutral VOR 0.
    const float rawDesiredYaw = (std::hypot(goalY - curY, goalX - curX) > 0.25f)
                                    ? std::atan2(goalY - curY, goalX - curX)
                                    : a.targetYaw;
    float desiredYaw = a.targetYaw;
    float headLeadYaw = 0.0f;
    float trunkLeadYaw = 0.0f;
    float abdLeadYaw = 0.0f;

    if (a.orientActive && !a.inGetup && a.behavior != AgentBehaviorState::STUMBLE) {
        a.orientTimer += kControlDt;
        const float goalErr = WrapAngle(rawDesiredYaw - curBodyYaw);
        const bool rearTarget = (std::fabs(goalErr) > 1.57f); // > 90 deg behind
        const float t1 = rearTarget ? 0.12f : 0.08f;
        const float t2 = rearTarget ? 0.30f : 0.20f;
        const float t3 = rearTarget ? 0.56f : 0.42f;
        if (a.orientTimer < t1) {
            // Stage 0: Gaze onset (head leads subtly; shoulders/pelvis/feet hold calm!)
            const float u = a.orientTimer / t1;
            headLeadYaw = clampf(goalErr * 0.45f * u, -0.65f, 0.65f);
            trunkLeadYaw = 0.0f;
            abdLeadYaw = 0.0f;
            desiredYaw = a.targetYaw;
            a.orientSpeedRamp = 0.0f;
        } else if (a.orientTimer < t2) {
            // Stage 1: Head turns clearly toward target; shoulders begin following
            const float u = (a.orientTimer - t1) / (t2 - t1);
            headLeadYaw = clampf(goalErr * (0.45f + 0.50f * u), -1.12f, 1.12f); // +/- 64 deg
            trunkLeadYaw = clampf(goalErr * 0.18f * u, -0.22f, 0.22f);
            abdLeadYaw = clampf(goalErr * 0.08f * u, -0.10f, 0.10f);
            desiredYaw = a.targetYaw;
            a.orientSpeedRamp = 0.0f;
        } else if (a.orientTimer < t3) {
            // Stage 2: Shoulders/upper trunk rotate strongly; pelvis starts gentle turn
            const float u = (a.orientTimer - t2) / (t3 - t2);
            headLeadYaw = clampf(goalErr * 0.92f, -1.12f, 1.12f);
            trunkLeadYaw = clampf(goalErr * (0.18f + 0.28f * u), -0.46f, 0.46f);
            abdLeadYaw = clampf(goalErr * (0.08f + 0.16f * u), -0.24f, 0.24f);
            const float maxStep = (rearTarget ? 0.65f : 0.85f) * kControlDt;
            desiredYaw = WrapAngle(a.targetYaw + clampf(WrapAngle(rawDesiredYaw - a.targetYaw), -maxStep, maxStep));
            a.orientSpeedRamp = std::min(0.35f, a.orientSpeedRamp + kControlDt * 1.3f);
        } else {
            // Stage 3: Full body turn & smooth walk departure (head/trunk unwind as pelvis aligns)
            headLeadYaw = clampf(goalErr * 0.82f, -1.00f, 1.00f);
            trunkLeadYaw = clampf(goalErr * 0.30f, -0.34f, 0.34f);
            abdLeadYaw = clampf(goalErr * 0.12f, -0.16f, 0.16f);
            const float maxStep = 1.85f * kControlDt;
            desiredYaw = WrapAngle(a.targetYaw + clampf(WrapAngle(rawDesiredYaw - a.targetYaw), -maxStep, maxStep));
            a.orientSpeedRamp = std::min(1.0f, a.orientSpeedRamp + kControlDt * 2.2f);
            if (std::fabs(goalErr) < 0.22f && a.orientSpeedRamp >= 0.99f) {
                a.orientActive = false;
            }
        }
        tgtSpd *= a.orientSpeedRamp;
    } else {
        const float yawDiff = WrapAngle(rawDesiredYaw - a.targetYaw);
        const float maxYawStep = 1.85f * kControlDt;
        desiredYaw = WrapAngle(a.targetYaw + clampf(yawDiff, -maxYawStep, maxYawStep));
        a.orientSpeedRamp = 1.0f;
    }
    a.orientHeadYaw += (headLeadYaw - a.orientHeadYaw) * 0.22f;
    a.targetYaw = desiredYaw;
    a.render.state = a.behavior;

    float rawAct[33]{};

    // Arm pure-physics 0.20s APA Gait Initiation when transitioning from quiet upright IDLE into forward WALK!
    if (prevBehavior == AgentBehaviorState::IDLE_LOOK_AROUND &&
        (a.behavior == AgentBehaviorState::WANDER_SLOW || a.behavior == AgentBehaviorState::MOVE_TO_USER_TARGET) &&
        !a.useRunPolicy && !a.useSprintPolicy && !a.inGetup) {
        a.apaPending = true;
    } else if (a.behavior == AgentBehaviorState::IDLE_LOOK_AROUND || a.behavior == AgentBehaviorState::STUMBLE ||
               a.useRunPolicy || a.useSprintPolicy || a.inGetup) {
        a.apaPending = false;
        a.apaTimer = 0.0f;
    }

    // Hysteresis guard (wider than STUMBLE exit thresholds -> zero ping-pong!)
    if (a.behavior == AgentBehaviorState::IDLE_LOOK_AROUND && !a.inGetup) {
        const double maxCom = (a.settleTimer > 0.0f) ? 0.22 : 0.18;
        const double maxVel = (a.settleTimer > 0.0f) ? 0.85 : 0.62;
        const double minUp  = ((a.settleTimer > 0.0f) ? 0.82 : 0.84) - (tilted ? std::min(0.06, 0.35 * gMag) : 0.0);
        const double minPz  = (tilted ? 0.72 : 0.76) * hS;
        const bool tooWide  = (footLat > 0.38 * latScale || footFwd > 0.28 * hS);
        // Also guard chest uprightness (~20 deg flat, relaxed slightly under sustained gravity tilt)
        const double chestUpZ = d_->xmat[a.bodyIds[kBoneChest] * 9 + 8];
        const bool chestBad = (chestUpZ < (tilted ? 0.90 : 0.94));
        if (chestBad || upZ < minUp || pz < minPz || std::fabs(eFwdN) > maxCom || std::fabs(eLatN) > maxCom ||
            std::fabs(vFwdN) > maxVel || std::fabs(vLatN) > maxVel || tooWide) {
            a.behavior = AgentBehaviorState::STUMBLE;
            // All IDLE balance breaks (incl. backward drifts & moderate side/back hits)
            // MUST route to omnidirectional recoveryPolicy_ (Suite B: 5/10->10/10, Suite D: 6/16->12/16!)
            a.hardImpact = true;
            a.hardImpactTimer = 0.85f;
            a.stumbleTimer = tooWide ? 0.35f : 0.45f;
        }
    }
    if (a.behavior != prevBehavior) {
        HPD_LOGI("STATE a%d: %d->%d hard=%d up=%.2f pz=%.2f h=%.2f fL=%.2f fF=%.2f eF=%+.2f eL=%+.2f",
                 a.id, static_cast<int>(prevBehavior), static_cast<int>(a.behavior), a.hardImpact ? 1 : 0,
                 upZ, pz, std::hypot(pv[0], pv[1]), footLat, footFwd, eFwd, eLat);
    }

    // Occasional pure-physics jump attempt when approaching a fallen person ahead (outcome emerges naturally!)
    if (!a.jumping && !a.inGetup && a.behavior != AgentBehaviorState::STUMBLE &&
        a.jumpCooldown <= 0.0f && jumpPolicy_.IsLoaded() && upZ > 0.85) {
        const float hSpdCur = static_cast<float>(std::hypot(pv[0], pv[1]));
        bool anyNearDown = false;
        if (tgtSpd > 0.65f || hSpdCur > 0.55f) {
            const float takeOffMin = 0.45f;
            const float takeOffMax = clampf(1.30f + hSpdCur * 0.30f, 1.30f, 2.25f);
            for (const auto& other : agents_) {
                if (!other.active || other.id == a.id) continue;
                const bool otherDown = other.inGetup || (static_cast<float>(d_->qpos[other.qposAdr + 2]) < 0.55f * other.heightScale);
                if (!otherDown) continue;
                const float dxO = static_cast<float>(d_->qpos[other.qposAdr + 0]) - curX;
                const float dyO = static_cast<float>(d_->qpos[other.qposAdr + 1]) - curY;
                const float distO = std::hypot(dxO, dyO);
                if (distO < 2.6f) anyNearDown = true;
                const float fwdO = static_cast<float>(dxO * ch + dyO * sh);
                const float latO = static_cast<float>(-dxO * sh + dyO * ch);
                if (fwdO >= takeOffMin && fwdO <= takeOffMax && std::fabs(latO) < 0.55f) {
                    if (a.jumpObstacleId != other.id) {
                        a.jumpObstacleId = other.id;
                        if (NextRand01() < 0.50f) {
                            a.jumping = true;
                            a.jumpHadAir = false;
                            a.jumpStyle = 0;
                            a.jumpTimer = 0.0f;
                            a.jumpCmdSpeed = clampf(std::max(hSpdCur, tgtSpd), 1.15f, 3.80f);
                            a.jumpTargetYaw = WrapAngle(curBodyYaw + clampf(std::atan2(latO, fwdO), -0.25f, 0.25f));
                            a.orientActive = false;
                            HPD_LOGI("Jump attempt a%d over fallen a%d (fwd=%.2fm lat=%.2fm spd=%.2f)",
                                     a.id, other.id, fwdO, latO, a.jumpCmdSpeed);
                        }
                    }
                    break;
                }
            }
        }
        if (!anyNearDown) a.jumpObstacleId = -1;
    }

    // Trigger pure-physics 0.20s APA Gait Initiation right as forward walk departure begins!
    if (a.apaPending && a.apaTimer <= 0.0f && !a.inGetup && !a.jumping && a.narrowPhase == 0 &&
        (a.behavior == AgentBehaviorState::WANDER_SLOW || a.behavior == AgentBehaviorState::MOVE_TO_USER_TARGET) &&
        !a.useRunPolicy && !a.useSprintPolicy) {
        const float distG = std::hypot(goalX - curX, goalY - curY);
        const float errB_apa = WrapAngle(rawDesiredYaw - curBodyYaw);
        if (a.walkPivoting && std::fabs(errB_apa) < 0.38f) {
            a.walkPivoting = false;
            a.walkRamp = 0.0f;
        }
        if (!a.walkPivoting && (!a.orientActive || a.orientTimer >= 0.26f) && distG > 0.45f) {
            const double hSpdA = std::hypot(pv[0], pv[1]);
            if (hSpdA < 0.20 && upZ > 0.88 && pz > 0.82 * hS && !tilted && floorFriction_ >= 0.40f) {
                a.apaDur = 0.22f * std::max(1.0f, wS);
                a.apaTimer = a.apaDur;
                a.apaSide = (((a.id + static_cast<int>(simTime_)) & 1) != 0) ? 1.0f : -1.0f;
            }
            a.apaPending = false;
        }
    }

    // Verified 60-second pure MuJoCo quiet-standing ankle+hip PD controller + otolith gravity-tilt bracing (FF2):
    // Flat: adds Horak-Nashner sagittal hip+ankle strategy (eliminates post-getup slow tiptoe forward sway!).
    // Tilted: exact bit-for-bit FF2 (holds FWD=10d, BACK=8d, LEFT=10d, RIGHT=10d upright).
    if (a.behavior == AgentBehaviorState::STUMBLE && a.narrowPhase > 0 && !narrowPolicy_.IsLoaded() && !a.inGetup && !a.jumping) {
        // Pure-physics 2-phase unilateral weight-shift -> single Froude-scaled lifted swing step -> IDLE_PD 50/50!
        std::memset(rawAct, 0, sizeof(rawAct));
        const float side = a.narrowSide;
        const double* stPos = (side > 0.0f) ? lfPos : rfPos;
        const double* swPos = (side > 0.0f) ? rfPos : lfPos;
        const int stOff = (side > 0.0f) ? 26 : 19;
        const int swOff = (side > 0.0f) ? 19 : 26;
        const double dxSt = com[0] - stPos[0];
        const double dySt = com[1] - stPos[1];
        const double eF_st = (dxSt * ch + dySt * sh) * invH;
        const double eL_st = (-dxSt * sh + dySt * ch) * invH;
        const double dfxSw = swPos[0] - stPos[0];
        const double dfySw = swPos[1] - stPos[1];
        const double swFwdRel = (dfxSw * ch + dfySw * sh) * invH;
        const double swLatRel = (-dfxSw * sh + dfySw * ch) * invH;
        const double swVlat = a.narrowPrevSwLatValid ? ((swLatRel - a.narrowPrevSwLat) / kControlDt) : 0.0;
        a.narrowPrevSwLat = static_cast<float>(swLatRel);
        a.narrowPrevSwLatValid = true;
        const double tgtLatRel = -side * 0.25 * static_cast<double>(wS) * invH;
        const double swZ = swPos[2] * invH;
        double avW_n[3];
        QuatRotate(&pq[3], &pv[3], avW_n);
        const float rollVel = static_cast<float>(avW_n[0] * ch + avW_n[1] * sh);
        const float yawVel = static_cast<float>(avW_n[2]);
        const float yawErr = WrapAngle(curBodyYaw - a.narrowYaw0);
        const float hzHold = clampf(1.4f * yawErr + 0.30f * yawVel, -0.35f, 0.35f);
        const float vF = static_cast<float>(vFwdN);
        const float vL = static_cast<float>(vLatN);
        const float pT = static_cast<float>(pTilt);
        const float rT = static_cast<float>(rTilt);
        const float abdVelY = static_cast<float>(pv[6 + 1]);
        const float abdVelX = static_cast<float>(pv[6 + 2]);
        const float chVelY  = static_cast<float>(pv[6 + 4]);
        const float chVelX  = static_cast<float>(pv[6 + 5]);

        a.narrowTimer += kControlDt;
        if (a.narrowPhase == 1) {
            const float r1 = std::min(1.0f, a.narrowTimer / 0.18f);
            const float latB = std::max(1.0f, 1.0f / std::max(0.84f, wS));
            const float errLraw = static_cast<float>(eL_st) - (-side * 0.042f);
            const float errL = errLraw * r1;
            const float errF = static_cast<float>(eF_st) - 0.024f;
            const float xcomL_st = errLraw + vL / 3.16f;
            const float xcomF_st = errF + vF / 3.16f;
            const float span = static_cast<float>(std::hypot(footLat * invH, footFwd * invH));
            const float stKn = clampf((0.20f + 1.15f * std::max(0.0f, span - 0.28f)) * r1 + 0.10f * (1.0f - r1), 0.20f, 0.76f);
            const float stHy = -0.48f * stKn - 1.35f * errF - 0.40f * vF;
            const float stAy = clampf(-0.32f * stKn + 12.0f * errF + 3.8f * vF, -0.75f, 0.75f);
            const float stHx = clampf((2.7f * latB) * errL + 0.85f * vL - 0.85f * rT + 0.22f * rollVel, -0.55f, 0.55f);
            const float stAx = clampf((-7.8f * latB) * errL - 2.6f * vL, -0.62f, 0.62f);
            rawAct[stOff + 0] = stHy / kActScale[stOff + 0];
            rawAct[stOff + 1] = stHx / kActScale[stOff + 1];
            rawAct[stOff + 2] = hzHold / kActScale[stOff + 2];
            rawAct[stOff + 3] = stKn / kActScale[stOff + 3];
            rawAct[stOff + 4] = stAy / kActScale[stOff + 4];
            rawAct[stOff + 5] = stAx / kActScale[stOff + 5];

            const float pushU = clampf((-side * xcomL_st) / 0.16f, 0.0f, 1.0f) * r1;
            const float swLegAng = clampf(static_cast<float>((swLatRel - eL_st + side * 0.10 * wS * invH) / 0.78), -0.62f, 0.62f);
            const float swFwdAng = clampf(static_cast<float>((swFwdRel - eF_st) / 0.78), -0.42f, 0.42f);
            const float swHx = clampf(swLegAng + (2.1f * latB) * errL * pushU, -0.68f, 0.68f);
            const float swAx = clampf(-swLegAng - (3.8f * latB) * errL * pushU, -0.65f, 0.65f);
            const float swHy = clampf(-swFwdAng - 0.55f * errF, -0.45f, 0.45f);
            const float swAy = clampf(swFwdAng + 0.36f * pushU + 5.0f * errF, -0.45f, 0.65f);
            rawAct[swOff + 0] = swHy / kActScale[swOff + 0];
            rawAct[swOff + 1] = swHx / kActScale[swOff + 1];
            rawAct[swOff + 2] = hzHold / kActScale[swOff + 2];
            rawAct[swOff + 3] = 0.03f / kActScale[swOff + 3];
            rawAct[swOff + 4] = swAy / kActScale[swOff + 4];
            rawAct[swOff + 5] = swAx / kActScale[swOff + 5];

            const float trLean = clampf(0.95f * errL, -0.18f, 0.18f);
            rawAct[1] = (-0.95f * pT - 0.24f * abdVelY + 0.06f * stKn) / kActScale[1];
            rawAct[2] = (-0.70f * rT - 0.18f * abdVelX + trLean) / kActScale[2];
            rawAct[4] = (-0.65f * pT - 0.18f * chVelY) / kActScale[4];
            rawAct[5] = (-0.50f * rT - 0.14f * chVelX + 0.65f * trLean) / kActScale[5];
            rawAct[9] = 0.04f / kActScale[9]; rawAct[10] = -0.10f / kActScale[10]; rawAct[12] = -0.18f / kActScale[12];
            rawAct[14] = 0.04f / kActScale[14]; rawAct[15] = 0.10f / kActScale[15]; rawAct[17] = -0.18f / kActScale[17];

            const bool shiftedOk = (std::fabs(eL_st) < 0.105 && std::fabs(xcomL_st) < 0.060f &&
                                    std::fabs(xcomF_st) < 0.075f && chestUpZ_cur > 0.945);
            if (shiftedOk && a.narrowTimer >= 0.18f) {
                a.narrowPhase = 2;
                a.narrowTimer = 0.0f;
                a.narrowSwHx0 = static_cast<float>(pq[7 + swOff + 1]);
            } else if (a.narrowTimer >= 0.95f) {
                // Never lift a loaded foot on timeout! Safely abort back to recoveryPolicy_.
                a.narrowPhase = 0;
                a.narrowTimer = 0.0f;
                a.narrowCooldown = 1.6f;
                a.narrowPrevSwLatValid = false;
                a.hardImpact = true;
                a.postGetup = true;
                a.stumbleTimer = 0.30f;
            }
        } else {
            // Phase 2: Froude-scaled lift-first crisp swing arc (t_sw = 0.29 * sqrt(hS)) -> safe IDLE_PD 50/50!
            const float tSw = 0.29f * std::sqrt(std::max(0.5f, hS));
            const float u = clampf(a.narrowTimer / tSw, 0.0f, 1.0f);
            const float uArc = clampf(u / 0.86f, 0.0f, 1.0f);
            const float liftBell = std::sin(kPi * uArc);
            const float errL = static_cast<float>(eL_st) - (-side * (0.040f + 0.045f * std::max(0.0f, u - 0.50f) / 0.50f));
            const float errF = static_cast<float>(eF_st) - 0.026f;
            const float stKn = 0.06f + 0.22f * (1.0f - u);
            const float stHy = -0.45f * stKn - 1.45f * errF - 0.42f * vF;
            const float stAy = clampf(-0.22f * stKn + 12.5f * errF + 4.2f * vF, -0.80f, 0.80f);
            const float stAx = clampf(-12.5f * errL - 4.2f * vL, -0.75f, 0.75f);
            const float stHx = clampf(side * 0.14f + 2.6f * errL + 1.0f * vL - 1.5f * rT + 0.25f * rollVel, -0.50f, 0.50f);
            rawAct[stOff + 0] = stHy / kActScale[stOff + 0];
            rawAct[stOff + 1] = stHx / kActScale[stOff + 1];
            rawAct[stOff + 2] = hzHold / kActScale[stOff + 2];
            rawAct[stOff + 3] = stKn / kActScale[stOff + 3];
            rawAct[stOff + 4] = stAy / kActScale[stOff + 4];
            rawAct[stOff + 5] = stAx / kActScale[stOff + 5];

            const float knAmp = 1.25f + 1.15f * std::max(0.0f, 1.0f - hS);
            const float knSw = 0.06f + knAmp * liftBell;
            const float stHyCur = static_cast<float>(pq[7 + stOff + 0]);
            const float hySw = stHyCur - 0.58f * knAmp * liftBell + clampf(2.05f * static_cast<float>(swFwdRel), -0.55f, 0.55f);
            const float latErr = static_cast<float>(swLatRel - tgtLatRel);
            const float stHxCur = static_cast<float>(pq[7 + stOff + 1]);
            const float outMin = clampf(0.088f + 0.36f * (1.0f - wS), 0.04f, 0.16f);
            float hxTgt = clampf(stHxCur - side * (outMin + 0.015f) - 1.55f * latErr - 0.22f * static_cast<float>(swVlat), -0.45f, 0.45f);
            if (side > 0.0f) hxTgt = std::min(hxTgt, -outMin);
            else             hxTgt = std::max(hxTgt,  outMin);
            // Lift-first: hold initial hip_x while clearing floor (u < 0.18), then smoothly adduct while airborne!
            float adW = clampf((u - 0.18f) / 0.62f, 0.0f, 1.0f);
            adW = adW * adW * (3.0f - 2.0f * adW);
            const float hxSw = a.narrowSwHx0 + adW * (hxTgt - a.narrowSwHx0);
            const float aySw = clampf(-0.34f * liftBell + (1.0f - liftBell) * (-0.04f), -0.55f, 0.45f);
            rawAct[swOff + 0] = hySw / kActScale[swOff + 0];
            rawAct[swOff + 1] = hxSw / kActScale[swOff + 1];
            rawAct[swOff + 2] = 0.0f;
            rawAct[swOff + 3] = knSw / kActScale[swOff + 3];
            rawAct[swOff + 4] = aySw / kActScale[swOff + 4];
            rawAct[swOff + 5] = (-0.5f * hxSw) / kActScale[swOff + 5];

            const float trC = clampf(1.5f * errL + 0.5f * vL, -0.20f, 0.20f);
            rawAct[1] = (-0.95f * pT - 0.24f * abdVelY) / kActScale[1];
            rawAct[2] = (-0.75f * rT - 0.22f * abdVelX + trC) / kActScale[2];
            rawAct[4] = (-0.65f * pT - 0.18f * chVelY) / kActScale[4];
            rawAct[5] = (-0.50f * rT - 0.16f * chVelX + 0.6f * trC) / kActScale[5];
            rawAct[9] = 0.04f / kActScale[9]; rawAct[10] = (-0.11f - 0.05f * liftBell) / kActScale[10]; rawAct[12] = -0.20f / kActScale[12];
            rawAct[14] = 0.04f / kActScale[14]; rawAct[15] = (0.11f + 0.05f * liftBell) / kActScale[15]; rawAct[17] = -0.20f / kActScale[17];

            if ((u >= 0.85f && swZ < 0.026) || a.narrowTimer >= (tSw + 0.08f)) {
                a.narrowPhase = 0;
                a.narrowTimer = 0.0f;
                a.narrowCooldown = 1.2f;
                a.narrowPrevSwLatValid = false;
                const bool feetDone = (footLat <= 0.36 * latScale && footFwd <= 0.26 * hS);
                if (chestUpZ_cur > 0.95 && upZ > 0.88 && feetDone && std::fabs(eFwdN) <= 0.11 && std::fabs(eLatN) <= 0.11) {
                    a.hardImpact = false;
                    a.postGetup = false;
                    a.wideStanceHold = 0.0f;
                    a.shufStreak = 0;
                    a.shufEscalate = false;
                    a.getupRetryCount = 0;
                    a.behavior = AgentBehaviorState::IDLE_LOOK_AROUND;
                    a.stateTimer = runMode_ ? 0.25f : (7.0f + NextRand01() * 5.0f);
                    a.settleTimer = 1.4f;
                    a.crouch = 0.28f;
                    a.useSprintPolicy = (locoMode_ == 2 && sprintPolicy_.IsLoaded());
                    a.useRunPolicy = (locoMode_ == 1 && runPolicy_.IsLoaded());
                } else {
                    a.hardImpact = true;
                    a.postGetup = true;
                    a.stumbleTimer = 0.22f;
                }
            }
        }
        for (int j = 0; j < 33; ++j) rawAct[j] = clampf(rawAct[j], -1.0f, 1.0f);
    } else if (a.apaTimer > 0.0f && !a.inGetup && !a.jumping && a.behavior != AgentBehaviorState::STUMBLE) {
        // Pure-physics Anticipatory Postural Adjustment (APA) for natural Gait Initiation (v2.14.0):
        // Shifts COM clearly onto stance leg + unlocks swing knee + contralateral arm readiness -> ampPolicy_!
        std::memset(rawAct, 0, sizeof(rawAct));
        const float u = clampf((a.apaDur - a.apaTimer) / std::max(0.05f, a.apaDur), 0.0f, 1.0f);
        const float wBoost = (wS > 1.02f) ? std::max(1.0f, wS * 1.25f) : 1.0f;
        const float eF_t = 0.095f * u;
        const float eL_t = a.apaSide * 0.105f * wBoost * u;
        const float errF = static_cast<float>(eFwdN) - eF_t;
        const float errL = static_cast<float>(eLatN) - eL_t;
        const float vF = static_cast<float>(vFwdN);
        const float vL = static_cast<float>(vLatN);
        const float pT = static_cast<float>(pTilt);
        const float rT = static_cast<float>(rTilt);
        const float abdVelY = static_cast<float>(pv[6 + 1]);
        const float abdVelX = static_cast<float>(pv[6 + 2]);
        const float chVelY  = static_cast<float>(pv[6 + 4]);
        const float chVelX  = static_cast<float>(pv[6 + 5]);
        rawAct[1] = (-0.55f * pT - 0.16f * abdVelY + 0.045f * u) / kActScale[1];
        rawAct[2] = (+0.55f * rT - 0.16f * abdVelX) / kActScale[2];
        rawAct[4] = (-0.35f * pT - 0.12f * chVelY + 0.035f * u) / kActScale[4];
        rawAct[5] = (+0.40f * rT - 0.12f * chVelX) / kActScale[5];
        if (std::fabs(a.orientHeadYaw) > 0.02f) {
            rawAct[6] = a.orientHeadYaw / kActScale[6];
            rawAct[3] = trunkLeadYaw / kActScale[3];
            rawAct[0] = abdLeadYaw / kActScale[0];
        }
        // Contralateral arm readiness: stance-side arm anticipates forward swing as swing leg unlocks
        rawAct[9]  = ( 0.04f + 0.13f * a.apaSide * u) / kActScale[9];
        rawAct[10] = -0.08f / kActScale[10];
        rawAct[12] = (-0.18f - 0.08f * u) / kActScale[12];
        rawAct[14] = ( 0.04f - 0.13f * a.apaSide * u) / kActScale[14];
        rawAct[15] =  0.08f / kActScale[15];
        rawAct[17] = (-0.18f - 0.08f * u) / kActScale[17];
        const float ankY = clampf(11.0f * errF + 3.4f * vF, -0.78f, 0.78f);
        const float ankX = clampf((-8.8f * wBoost) * errL - 2.4f * vL, -0.72f, 0.72f);
        const float hipX = clampf((2.9f * wBoost) * errL + 0.9f * vL, -0.45f, 0.45f);
        const int swOff = (a.apaSide > 0.0f) ? 19 : 26;
        const int stOff = (a.apaSide > 0.0f) ? 26 : 19;
        const float knSw = 0.04f + 0.36f * u;
        const float knSt = 0.04f + 0.10f * u;
        rawAct[stOff + 0] = (-0.02f - 0.08f * u) / kActScale[stOff + 0];
        rawAct[stOff + 1] = (((stOff == 26) ? 0.015f : -0.015f) + hipX) / kActScale[stOff + 1];
        rawAct[stOff + 3] = knSt / kActScale[stOff + 3];
        rawAct[stOff + 4] = ankY / kActScale[stOff + 4];
        rawAct[stOff + 5] = ankX / kActScale[stOff + 5];
        rawAct[swOff + 0] = (-0.02f - 0.24f * u) / kActScale[swOff + 0];
        rawAct[swOff + 1] = (((swOff == 26) ? 0.015f : -0.015f) + hipX) / kActScale[swOff + 1];
        rawAct[swOff + 3] = knSw / kActScale[swOff + 3];
        rawAct[swOff + 4] = (ankY - 0.18f * u) / kActScale[swOff + 4];
        rawAct[swOff + 5] = ankX / kActScale[swOff + 5];
        for (int j = 0; j < 33; ++j) rawAct[j] = clampf(rawAct[j], -1.0f, 1.0f);
        a.apaTimer = std::max(0.0f, a.apaTimer - kControlDt);
        if (a.apaTimer <= 0.0f) {
            a.walkRamp = 0.45f; // seamless momentum handoff to ampPolicy_!
        }
    } else if (a.behavior == AgentBehaviorState::IDLE_LOOK_AROUND && !a.inGetup && !a.jumping && upZ > 0.74 && pz > (tilted ? 0.68 : 0.72) * hS) {
        const float br = std::sin(a.breathPhase);
        const float sw = std::sin(a.breathPhase * 0.45f + a.id);
        std::memset(rawAct, 0, sizeof(rawAct));
        // Subtle natural breathing, damped trunk roll/pitch (eliminates slow upper-body sway!),
        // and clear gaze/4-stage cephalocaudal turn (Gaze -> Head -> Shoulders -> Pelvis).
        const float yawHead  = a.orientActive ? a.orientHeadYaw : (a.lookYawSmooth * 0.78f);
        const float yawChest = a.orientActive ? trunkLeadYaw    : (a.lookYawSmooth * 0.22f);
        const float yawAbd   = a.orientActive ? abdLeadYaw      : (a.lookYawSmooth * 0.12f);
        // Horak & Nashner (1986) sagittal hip strategy on flat ground (strictly 0 when tilted -> bit-for-bit FF2!)
        const double xcomF_idle = eFwdN + vFwdN / 3.16;
        const float hipStrat = (!tilted && std::fabs(xcomF_idle) > 0.02)
                                   ? clampf(static_cast<float>(1.35 * (std::fabs(xcomF_idle) - 0.02) * ((xcomF_idle > 0.0) ? 1.0 : -1.0)), -0.22f, 0.22f)
                                   : 0.0f;
        // Joint angular velocities for derivative damping on abdomen_y/x & chest_y/x (pv[6+0..5])
        const float abdVelY = static_cast<float>(pv[6 + 1]);
        const float abdVelX = static_cast<float>(pv[6 + 2]);
        const float chVelY  = static_cast<float>(pv[6 + 4]);
        const float chVelX  = static_cast<float>(pv[6 + 5]);
        rawAct[0] = yawAbd / kActScale[0];                                                                                                      // abdomen_z
        rawAct[1] = (0.006f * br - 0.70f * gF - (tilted ? 0.60f : 0.55f) * static_cast<float>(pTilt) - (tilted ? 0.20f : 0.16f) * abdVelY - 0.30f * hipStrat) / kActScale[1]; // damped abdomen_y
        rawAct[2] = (0.004f * sw + 0.70f * gL - (tilted ? 0.55f : 0.45f) * static_cast<float>(rTilt) - (tilted ? 0.20f : 0.16f) * abdVelX) / kActScale[2]; // damped abdomen_x
        rawAct[3] = yawChest / kActScale[3];                                                                                                    // chest_z
        rawAct[4] = (0.006f * br - 0.56f * gF - (tilted ? 0.42f : 0.35f) * static_cast<float>(pTilt) - (tilted ? 0.15f : 0.12f) * chVelY - 0.25f * hipStrat) / kActScale[4];  // damped chest_y
        rawAct[5] = ( 0.56f * gL - (tilted ? 0.42f : 0.35f) * static_cast<float>(rTilt) - (tilted ? 0.15f : 0.12f) * chVelX) / kActScale[5];                // damped chest_x
        rawAct[6] = yawHead / kActScale[6];                                                                                                     // neck_z (look / orient!)
        rawAct[7] = (a.lookPitchSmooth) / kActScale[7];                                                                                         // neck_y
        // Relaxed hanging arms + subtle axial counter-swing windup + gravity tilt counterbalance
        const float armWindup = a.orientActive ? clampf(trunkLeadYaw * 0.35f, -0.14f, 0.14f) : 0.0f;
        rawAct[9]  = ( 0.04f + 0.010f * sw - armWindup + 0.90f * gF) / kActScale[9];                                                            // r_shoulder_y
        rawAct[10] = (-0.07f - 0.80f * std::max(0.0f, gL)) / kActScale[10];                                                                     // r_shoulder_x
        rawAct[12] = (-0.18f - 0.80f * gMag) / kActScale[12];                                                                                   // r_elbow
        rawAct[14] = ( 0.04f - 0.010f * sw + armWindup + 0.90f * gF) / kActScale[14];                                                           // l_shoulder_y
        rawAct[15] = ( 0.07f + 0.80f * std::max(0.0f, -gL)) / kActScale[15];                                                                    // l_shoulder_x
        rawAct[17] = (-0.18f - 0.80f * gMag) / kActScale[17];                                                                                   // l_elbow
        // Compliant knee/hip flexion crouch while COM is settling or resisting gravity tilt
        const float hSpdIdle = static_cast<float>(std::hypot(pv[0], pv[1])) * invH;
        const float instab = clampf((static_cast<float>(std::fabs(eFwdN) + std::fabs(eLatN)) - 0.03f) * 8.0f +
                                    hSpdIdle * 1.5f + std::max(0.0f, a.settleTimer / 1.4f) * 0.6f + 2.6f * gMag, 0.0f, 1.0f);
        a.crouch += ((tilted ? 0.80f : 0.50f) * instab - a.crouch) * (tilted ? 0.12f : 0.08f);
        const float kneeTgt = 0.04f + (tilted ? 0.46f : 0.32f) * a.crouch;
        const float hipTgt  = -0.02f - (tilted ? 0.24f : 0.18f) * a.crouch + 1.20f * gF - hipStrat;
        const float fwdFade = tilted ? 1.0f : clampf(1.0f - std::max(0.0f, static_cast<float>(xcomF_idle)) / 0.05f, 0.0f, 1.0f);
        const float ankComp = -(tilted ? 0.22f : (0.14f * fwdFade)) * a.crouch + 8.0f * gF;
        // Shoulder-width upright legs + damped ankle + sagittal/lateral hip strategy! (height-normalized!)
        const float ankYLim = tilted ? 1.10f : 0.75f;
        const float ankXLim = tilted ? 0.85f : 0.60f;
        const float hipXLim = tilted ? 0.50f : 0.35f;
        const float ankY = clampf(static_cast<float>((tilted ? 12.0 : 10.5) * eFwdN + (tilted ? 3.5 : 3.6) * vFwdN) + ankComp, -ankYLim, ankYLim);
        const float ankX = clampf(static_cast<float>((tilted ? -8.5 : -6.0) * eLatN - (tilted ? 2.6 : 2.2) * vLatN) - 6.0f * gL, -ankXLim, ankXLim);
        const float hipX = clampf(static_cast<float>((tilted ? 2.8 : 2.0) * eLatN + (tilted ? 1.1 : 0.9) * vLatN) + 2.2f * gL, -hipXLim, hipXLim);
        rawAct[19] = hipTgt / kActScale[19]; rawAct[26] = hipTgt / kActScale[26];                     // hips (soft bend -> straight)
        rawAct[20] = (-0.015f + hipX) / kActScale[20]; rawAct[27] = ( 0.015f + hipX) / kActScale[27]; // lateral hip balance!
        rawAct[22] = kneeTgt / kActScale[22]; rawAct[29] = kneeTgt / kActScale[29];                   // knees (soft bend -> straight)
        rawAct[23] = ankY / kActScale[23]; rawAct[30] = ankY / kActScale[30];                           // sagittal balance
        rawAct[24] = ankX / kActScale[24]; rawAct[31] = ankX / kActScale[31];                           // lateral balance
    } else if (a.inGetup && getupPolicy_.IsLoaded()) {
        // Exact 160-dim GETW observation (height-normalized for diverse body types!)
        float obs[160]{};
        int k = 0;
        obs[k++] = clampf(static_cast<float>(pz) * invH, 0.0f, 2.0f);
        obs[k++] = static_cast<float>(rot[6]);
        obs[k++] = static_cast<float>(rot[7]);
        obs[k++] = static_cast<float>(rot[8]);
        // local_lv = R^T * lv / hS
        for (int c = 0; c < 3; ++c) {
            obs[k++] = static_cast<float>(rot[c] * pv[0] + rot[3 + c] * pv[1] + rot[6 + c] * pv[2]) * invH;
        }
        obs[k++] = static_cast<float>(pv[3]);
        obs[k++] = static_cast<float>(pv[4]);
        obs[k++] = static_cast<float>(pv[5]);
        for (int j = 0; j < 33; ++j) obs[k++] = static_cast<float>(pq[7 + j]);
        for (int j = 0; j < 33; ++j) obs[k++] = static_cast<float>(pv[6 + j] * 0.1);
        for (int s = 0; s < kKpSites; ++s) {
            const double* sp = &d_->site_xpos[a.siteIds[s] * 3];
            const double dx = sp[0] - pq[0], dy = sp[1] - pq[1], dz = sp[2] - pq[2];
            for (int c = 0; c < 3; ++c) {
                obs[k++] = static_cast<float>(rot[c] * dx + rot[3 + c] * dy + rot[6 + c] * dz) * invH;
            }
        }
        for (int s = 0; s < kKpSites; ++s) {
            obs[k++] = clampf(static_cast<float>(d_->site_xpos[a.siteIds[s] * 3 + 2]) * invH, 0.0f, 2.2f);
        }
        for (int j = 0; j < 33; ++j) obs[k++] = a.prevAct[j];
        obs[k++] = 0.0f; obs[k++] = 0.0f; obs[k++] = 0.0f;
        const double goalYaw = WrapAngle(desiredYaw + a.getupYawShift);
        const double gx = std::cos(goalYaw), gy = std::sin(goalYaw);
        obs[k++] = static_cast<float>(rot[0] * gx + rot[3] * gy);
        obs[k++] = static_cast<float>(rot[1] * gx + rot[4] * gy);
        obs[k++] = static_cast<float>(rot[2] * gx + rot[5] * gy);
        if (a.getupVariant == 2 && getupSubduedPolicy_.IsLoaded()) {
            getupSubduedPolicy_.Forward(obs, rawAct);
        } else if (a.getupVariant == 1 && getupCrispPolicy_.IsLoaded()) {
            getupCrispPolicy_.Forward(obs, rawAct);
        } else {
            getupPolicy_.Forward(obs, rawAct);
        }
    } else if (ampPolicy_.IsLoaded()) {
        // Exact 149-dim AMPW observation (height-normalized for diverse body types!)
        float obs[149]{};
        int k = 0;
        const double minFz = std::min(d_->site_xpos[a.siteIds[7] * 3 + 2], d_->site_xpos[a.siteIds[9] * 3 + 2]);
        obs[k++] = clampf(static_cast<float>(pz - minFz) * invH, 0.0f, 1.8f);
        const double col0[3] = {rot[0], rot[3], rot[6]};
        const double col2[3] = {rot[2], rot[5], rot[8]};
        W2H(ch, sh, col0, &obs[k]); k += 3;
        W2H(ch, sh, col2, &obs[k]); k += 3;
        const double lvScaled[3] = {pv[0] * invH, pv[1] * invH, pv[2] * invH};
        W2H(ch, sh, lvScaled, &obs[k]); k += 3;
        double avW[3];
        QuatRotate(&pq[3], &pv[3], avW);
        W2H(ch, sh, avW, &obs[k]); k += 3;
        for (int j = 0; j < 33; ++j) obs[k++] = static_cast<float>(pq[7 + j]);
        for (int j = 0; j < 33; ++j) obs[k++] = static_cast<float>(pv[6 + j] * 0.1);
        for (int s = 0; s < kKpSites; ++s) {
            const double* sp = &d_->site_xpos[a.siteIds[s] * 3];
            const double rel[3] = {(sp[0] - pq[0]) * invH, (sp[1] - pq[1]) * invH, (sp[2] - pq[2]) * invH};
            W2H(ch, sh, rel, &obs[k]); k += 3;
        }
        for (int j = 0; j < 33; ++j) obs[k++] = a.prevAct[j];
        obs[k++] = 0.0f; obs[k++] = 0.0f; obs[k++] = 0.0f;
        double dyaw = WrapAngle(desiredYaw - static_cast<float>(std::atan2(sh, ch)));
        // Always decelerate cleanly to 0.0 m/s during STUMBLE/stop so agents return
        // to IDLE_LOOK_AROUND promptly instead of cruising non-stop!
        float cmdSpd = tgtSpd;
        if (a.behavior == AgentBehaviorState::STUMBLE && !a.inGetup && a.narrowPhase == 0) {
            if (a.sprintDecelTimer > 0.0f && !a.hardImpact && !a.postGetup) {
                a.sprintDecelTimer = std::max(0.0f, a.sprintDecelTimer - kControlDt);
                cmdSpd = 2.0f * hS;
                if (a.sprintDecelTimer <= 0.0f) {
                    a.useSprintPolicy = false;
                    a.useRunPolicy = false;
                }
            } else if (a.jogDecelTimer > 0.0f && !a.hardImpact && !a.postGetup) {
                a.jogDecelTimer = std::max(0.0f, a.jogDecelTimer - kControlDt);
                cmdSpd = 1.25f * hS;
                if (a.jogDecelTimer <= 0.0f) {
                    a.useRunPolicy = false;
                }
            } else {
                cmdSpd = 0.0f;
            }
        } else if (!a.useSprintPolicy && !a.useRunPolicy && !a.inGetup && tgtSpd > 0.0f) {
            // W6 pivot-then-walk-straight controller + Planned Gait Termination (PGT) approach decel!
            const float distToGoal = std::hypot(goalX - curX, goalY - curY);
            if (distToGoal > 0.25f) {
                const float errB = WrapAngle(rawDesiredYaw - curBodyYaw);
                if (a.walkPivoting && std::fabs(errB) < 0.38f) {
                    a.walkPivoting = false;
                    a.walkRamp = 0.0f;
                } else if (!a.walkPivoting && std::fabs(errB) > 0.95f && distToGoal > 0.45f) {
                    a.walkPivoting = true;
                    a.walkRamp = 0.0f;
                }
                if (a.walkPivoting) {
                    dyaw = clampf(errB * 1.50f, -1.55f, 1.55f);
                    cmdSpd = 0.68f;
                } else {
                    a.walkRamp = std::min(1.0f, a.walkRamp + 1.8f * kControlDt);
                    const float hVel = static_cast<float>(std::hypot(pv[0], pv[1]));
                    const float velYaw = (hVel > 0.35f) ? static_cast<float>(std::atan2(pv[1], pv[0])) : curBodyYaw;
                    const float effYaw = curBodyYaw + 0.50f * WrapAngle(velYaw - curBodyYaw);
                    dyaw = clampf(WrapAngle(rawDesiredYaw - effYaw) * 2.4f, -1.55f, 1.55f);
                    const float maxW = a.gatherActive ? 1.35f : 1.15f;
                    const float turnFrac = clampf((std::fabs(errB) - 0.25f) / 0.40f, 0.0f, 1.0f);
                    const float turnCap = maxW + (0.85f - maxW) * turnFrac;
                    // PGT approach decel in final 1.15m eases momentum smoothly into 1-2 step stop!
                    const float pgtFloor = (distToGoal < 1.15f) ? 0.62f : 0.75f;
                    const float spdT = std::min(turnCap, clampf(distToGoal * 1.05f, pgtFloor, maxW) *
                                                         std::max(0.45f, std::cos(std::min(1.2f, std::fabs(errB)))));
                    cmdSpd = pgtFloor + (spdT - pgtFloor) * a.walkRamp;
                }
                if (a.orientActive && a.orientTimer < 0.28f) {
                    cmdSpd *= a.orientSpeedRamp; // brief gaze->head lead before stepping off!
                }
            }
        } else if ((a.useRunPolicy || a.useSprintPolicy) && !a.inGetup && tgtSpd > 0.0f &&
                   a.behavior == AgentBehaviorState::MOVE_TO_USER_TARGET) {
            // Direct body-yaw bearing + velocity blend + PGT approach decel for JOG & SPR target/GATH pursuit!
            const float distToGoal = std::hypot(goalX - curX, goalY - curY);
            if (distToGoal > 0.30f) {
                const float errB = WrapAngle(rawDesiredYaw - curBodyYaw);
                const float hVel = static_cast<float>(std::hypot(pv[0], pv[1]));
                const float velYaw = (hVel > 0.50f) ? static_cast<float>(std::atan2(pv[1], pv[0])) : curBodyYaw;
                const float effYaw = curBodyYaw + 0.45f * WrapAngle(velYaw - curBodyYaw);
                const float gain = a.useSprintPolicy ? 1.10f : 1.15f;
                dyaw = clampf(WrapAngle(rawDesiredYaw - effYaw) * gain, -1.55f, 1.55f);
                const float cosFloor = a.useSprintPolicy ? 0.45f : 0.50f;
                const float pgtScale = a.useSprintPolicy
                                           ? clampf(distToGoal / 2.20f, 0.52f, 1.0f)
                                           : clampf(distToGoal / 1.55f, 0.55f, 1.0f);
                cmdSpd = tgtSpd * pgtScale * std::max(cosFloor, std::cos(std::min(1.2f, std::fabs(errB))));
            }
        }
        obs[k++] = static_cast<float>(std::cos(dyaw));
        obs[k++] = static_cast<float>(std::sin(dyaw));
        obs[k++] = cmdSpd;
        obs[k++] = (cmdSpd > 2.2f) ? 1.0f : 0.0f;
        // Specialist routing:
        //  - jumping over fallen person:              jump_policy.bin (149D AMPW)
        //  - postGetup (wide split after GETTING_UP): recovery_policy.bin (recovery_r4a)
        //  - impact / ball hit / shuffle escalation:  impact_policy.bin (impact_r12a)
        //  - Calm walk stop (!hardImpact):            stop_policy.bin (stop_r4a)
        //  - Sprint / Jog / Walk:                     sprint_policy / run_policy / amp_policy
        if (a.jumping && !a.inGetup && jumpPolicy_.IsLoaded()) {
            // Exact style encoding matching train_jump_diverse_gpu.py obs[142..144] (0,0,0 = HURDLE backward compatible!)
            static constexpr float kStyleCodes[5][3] = {
                {0.0f, 0.0f, 0.0f}, // 0 HURDLE
                {1.0f, 0.0f, 0.0f}, // 1 VERTICAL
                {0.0f, 1.0f, 0.0f}, // 2 TUCK
                {0.0f, 0.0f, 1.0f}, // 3 BROAD
                {1.0f, 1.0f, 0.0f}, // 4 SPIN180
            };
            const int sid = (a.jumpStyle >= 0 && a.jumpStyle <= 4) ? a.jumpStyle : 0;
            obs[142] = kStyleCodes[sid][0];
            obs[143] = kStyleCodes[sid][1];
            obs[144] = kStyleCodes[sid][2];
            const float jDy = WrapAngle(a.jumpTargetYaw - curBodyYaw);
            obs[145] = std::cos(jDy);
            obs[146] = std::sin(jDy);
            obs[147] = a.jumpCmdSpeed;
            const float triggerCut = (sid == 0) ? 0.72f : 0.76f;
            obs[148] = (a.jumpTimer < triggerCut) ? 1.0f : 0.0f;
            jumpPolicy_.Forward(obs, rawAct);
        } else if (a.behavior == AgentBehaviorState::STUMBLE && a.narrowPhase > 0 && !a.inGetup && narrowPolicy_.IsLoaded()) {
            const float nDy = clampf(WrapAngle(a.narrowYaw0 - curBodyYaw), -1.10f, 1.10f);
            obs[145] = std::cos(nDy);
            obs[146] = std::sin(nDy);
            obs[147] = 0.0f;
            obs[148] = a.narrowSide;
            narrowPolicy_.Forward(obs, rawAct);
        } else if (a.postGetup && !a.inGetup && recoveryPolicy_.IsLoaded()) {
            recoveryPolicy_.Forward(obs, rawAct);
        } else if (a.hardImpact && !a.inGetup && impactPolicy_.IsLoaded()) {
            impactPolicy_.Forward(obs, rawAct);
        } else if (a.hardImpact && !a.inGetup && recoveryPolicy_.IsLoaded()) {
            recoveryPolicy_.Forward(obs, rawAct);
        } else if (a.behavior == AgentBehaviorState::STUMBLE && !a.inGetup && a.sprintDecelTimer > 0.0f && a.useSprintPolicy && sprintPolicy_.IsLoaded()) {
            sprintPolicy_.Forward(obs, rawAct);
        } else if (a.behavior == AgentBehaviorState::STUMBLE && !a.inGetup && a.jogDecelTimer > 0.0f && a.useRunPolicy && runPolicy_.IsLoaded()) {
            runPolicy_.Forward(obs, rawAct);
        } else if (a.behavior == AgentBehaviorState::STUMBLE && !a.inGetup && stopPolicy_.IsLoaded()) {
            const float stopDy = clampf(WrapAngle(a.stopYawGoal - curBodyYaw), -1.10f, 1.10f);
            obs[145] = std::cos(stopDy);
            obs[146] = std::sin(stopDy);
            obs[147] = 0.0f;
            obs[148] = a.stopStyle;
            stopPolicy_.Forward(obs, rawAct);
        } else if (a.useSprintPolicy && sprintPolicy_.IsLoaded()) {
            sprintPolicy_.Forward(obs, rawAct);
        } else if (a.useRunPolicy && runPolicy_.IsLoaded()) {
            runPolicy_.Forward(obs, rawAct);
        } else {
            ampPolicy_.Forward(obs, rawAct);
        }
        // Pure-physics 4-stage orienting torque anticipation (Gaze -> Head -> Shoulders/Chest -> Body)
        if (!a.jumping && std::fabs(a.orientHeadYaw) > 0.02f && !a.inGetup) {
            rawAct[6] = clampf(rawAct[6] + a.orientHeadYaw / kActScale[6], -1.0f, 1.0f);   // neck_z
            rawAct[3] = clampf(rawAct[3] + trunkLeadYaw / kActScale[3], -1.0f, 1.0f);      // chest_z
            rawAct[0] = clampf(rawAct[0] + abdLeadYaw / kActScale[0], -1.0f, 1.0f);        // abdomen_z
        }
        // Pure-physics vestibular/spinal arm counterbalance reflex during GENUINE STUMBLE/recovery:
        // Strictly suppressed during calm voluntary gait termination & neural single-step narrow!
        const float tiltArm = static_cast<float>(std::hypot(pTilt, rTilt));
        if (a.behavior == AgentBehaviorState::STUMBLE && !a.inGetup && a.narrowPhase == 0 &&
            (a.hardImpact || a.postGetup || tiltArm > 0.22f)) {
            const float hSpdN = static_cast<float>(std::hypot(vFwdN, vLatN));
            const float tilt = static_cast<float>(std::hypot(pTilt, rTilt));
            const float wF = static_cast<float>(ch * avW[0] + sh * avW[1]);
            const float wL = static_cast<float>(-sh * avW[0] + ch * avW[1]);
            const float wMag = std::hypot(wF, wL);
            const float amp = clampf(
                std::max(0.0f, hSpdN - 0.22f) * 0.90f +
                std::max(0.0f, tilt - 0.07f) * 2.4f +
                std::max(0.0f, wMag - 0.45f) * 0.32f,
                0.0f, 1.0f);
            if (amp >= 1e-3f) {
                const float baseGain = (a.hardImpact || a.postGetup) ? 0.55f : 0.28f;
                const float g = baseGain * amp;
                const float vF = static_cast<float>(vFwdN);
                const float vL = static_cast<float>(vLatN);
                const float pT = static_cast<float>(pTilt);
                const float rT = static_cast<float>(rTilt);
                const float sy  = clampf(0.80f * vF + 1.45f * pT + 0.22f * wL, -1.05f, 0.75f);
                const float rsx = clampf(-0.14f - 0.42f * amp - 0.55f * std::max(0.0f, vL) - 0.85f * std::max(0.0f, rT), -1.05f, -0.08f);
                const float lsx = clampf( 0.14f + 0.42f * amp + 0.55f * std::max(0.0f,-vL) + 0.85f * std::max(0.0f,-rT),  0.08f,  1.05f);
                const float el  = -0.16f - 0.50f * amp;
                constexpr int kIdx[8] = {9, 10, 11, 12, 14, 15, 16, 17};
                const float kTgt[8]   = {sy, rsx, 0.0f, el, sy, lsx, 0.0f, el};
                for (int i = 0; i < 8; ++i) {
                    const int j = kIdx[i];
                    const float tAct = clampf(kTgt[i] / kActScale[j], -1.0f, 1.0f);
                    rawAct[j] += g * (tAct - rawAct[j]);
                }
            }
        }
    }

    for (int j = 0; j < 33; ++j) a.prevAct[j] = rawAct[j];
    policyCalls_++;
}

void MuJoCoSimulationCore::Step(float fixedDt) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!m_ || !d_) return;
    simTime_ += fixedDt;
    frameIndex_++;

    // Elastic 3-axis spring-damper floor model (no camera shake — floor physically displaces!)
    const Vec3 floorAcc = floorDisp_ * (-140.0f) + floorVel_ * (-14.0f);
    floorVel_ += floorAcc * fixedDt;
    floorDisp_ += floorVel_ * fixedDt;
    quakeOffsetY_ = clampf(floorDisp_.y, -0.14f, 0.14f);

    Vec3 gM = V2M(baseGravity_);
    m_->opt.gravity[0] = gM.x;
    m_->opt.gravity[1] = gM.y;
    m_->opt.gravity[2] = gM.z;

    if (targetActive_) targetPulse_ += fixedDt * 3.5f;

    stepAccum_ += fixedDt;
    int subSteps = 0;
    while (stepAccum_ >= kPhysicsDt && subSteps < 6) {
        stepAccum_ -= kPhysicsDt;
        subSteps++;

        // 50 Hz neural policy tick (1 per 4 physics substeps)
        if ((controlTick_ % kPhysicsSubsteps) == 0) {
            for (auto& a : agents_) {
                if (a.active) RunAgentPolicy(a);
            }
        }
        controlTick_++;

        // Apply muscle filter & write DIRECTLY to MuJoCo actuators (weight 1.00!)
        // Use faster washout (0.35) during quiet upright standing so residual stepping torques clear immediately!
        for (auto& a : agents_) {
            if (!a.active) continue;
            float alpha = kMuscleAlpha;
            if (!a.inGetup && !a.jumping) {
                if (a.behavior == AgentBehaviorState::STUMBLE && a.narrowPhase == 2 && !narrowPolicy_.IsLoaded()) alpha = 0.44f;
                else if (a.behavior == AgentBehaviorState::STUMBLE && a.narrowPhase == 1 && !narrowPolicy_.IsLoaded()) alpha = 0.26f;
                else if (a.behavior == AgentBehaviorState::IDLE_LOOK_AROUND || a.apaTimer > 0.0f) alpha = 0.35f;
            }
            for (int j = 0; j < 33; ++j) {
                a.filtAct[j] += alpha * (a.prevAct[j] - a.filtAct[j]);
                d_->ctrl[a.actAdr + j] = a.filtAct[j] * kActScale[j];
            }
        }
        mj_step(m_, d_);
    }

    // Expire old balls
    bool sleepDirty = false;
    for (int i = 0; i < kMaxBalls; ++i) {
        auto& b = balls_[i];
        if (!b.active) continue;
        b.life -= fixedDt;
        if (b.life <= 0.0f) { ParkBall(b, i); sleepDirty = true; }
    }
    if (sleepDirty) {
        SyncSleepArrays();
        mj_kinematics(m_, d_);
        for (int i = 0; i < kMaxBalls; ++i) {
            if (!balls_[i].active) SleepTree(balls_[i].treeId);
        }
        SyncSleepArrays();
    }

    // Check target arrival (strict 0.3m auto-clear per v5 Req A-4)
    if (targetActive_) {
        const Vec3 mg = V2M(targetPos_);
        for (auto& a : agents_) {
            if (!a.active) continue;
            const double dx = d_->qpos[a.qposAdr + 0] - mg.x;
            const double dy = d_->qpos[a.qposAdr + 1] - mg.y;
            if (std::hypot(dx, dy) < 0.30) {
                targetActive_ = false;
                if (!a.inGetup && a.behavior != AgentBehaviorState::STUMBLE) {
                    double rM[9];
                    QuatToMat3(&d_->qpos[a.qposAdr + 3], rM);
                    const float cYaw = static_cast<float>(std::atan2(rM[3], rM[0]));
                    const float cSpd = static_cast<float>(std::hypot(d_->qvel[a.qvelAdr + 0], d_->qvel[a.qvelAdr + 1]));
                    BeginCalmStop(a, cYaw, cSpd, 5.5f + NextRand01() * 4.5f, 1.6f);
                }
                break;
            }
        }
    }

    // Populate render snapshots straight from MuJoCo worldbody + subtree_com!
    for (auto& a : agents_) {
        if (!a.active) continue;
        for (int b = 0; b < kBoneCount; ++b) {
            const int bid = a.bodyIds[b];
            a.render.boneTransforms[b] = MuJoCoBodyToVulkanMat4(&d_->xpos[bid * 3], &d_->xmat[bid * 9]);
        }
        const int pelvisBid = a.bodyIds[0];
        a.render.rootPosition = M2V(d_->xpos[pelvisBid * 3], d_->xpos[pelvisBid * 3 + 1], d_->xpos[pelvisBid * 3 + 2]);
        a.render.centerOfMass = M2V(d_->subtree_com[pelvisBid * 3], d_->subtree_com[pelvisBid * 3 + 1], d_->subtree_com[pelvisBid * 3 + 2]);
        a.render.chestCenter = M2V(d_->site_xpos[a.siteIds[1] * 3], d_->site_xpos[a.siteIds[1] * 3 + 1], d_->site_xpos[a.siteIds[1] * 3 + 2]);
        a.render.rightFootPos = M2V(d_->site_xpos[a.siteIds[7] * 3], d_->site_xpos[a.siteIds[7] * 3 + 1], d_->site_xpos[a.siteIds[7] * 3 + 2]);
        a.render.leftFootPos = M2V(d_->site_xpos[a.siteIds[9] * 3], d_->site_xpos[a.siteIds[9] * 3 + 1], d_->site_xpos[a.siteIds[9] * 3 + 2]);
        a.render.rightFootGrounded = (a.render.rightFootPos.y < 0.08f * a.heightScale);
        a.render.leftFootGrounded = (a.render.leftFootPos.y < 0.08f * a.heightScale);
        if (a.render.rightFootGrounded && !a.prevRightDown) EmitEvent(a.render.rightFootPos, {0,1,0}, 0.5f, kParticleDust);
        if (a.render.leftFootGrounded && !a.prevLeftDown) EmitEvent(a.render.leftFootPos, {0,1,0}, 0.5f, kParticleDust);
        a.prevRightDown = a.render.rightFootGrounded;
        a.prevLeftDown = a.render.leftFootGrounded;

        // Real MuJoCo actuator force ratio -> X-Ray muscle glow!
        auto eff = [&](int s, int e) {
            float sum = 0.0f;
            for (int j = s; j < e; ++j) {
                sum += static_cast<float>(std::fabs(d_->actuator_force[a.actAdr + j])) / std::max(a.maxForce[j], 1.0f);
            }
            return clampf((sum / std::max(1, e - s)) * 1.45f, 0.05f, 1.0f);
        };
        auto& ma = a.render.muscleActivations;
        ma[kBonePelvis] = eff(0, 3); ma[kBoneSpine] = eff(0, 3); ma[kBoneChest] = eff(3, 6); ma[kBoneHead] = eff(6, 9);
        ma[kBoneRUpperArm] = eff(9, 12); ma[kBoneRForearm] = eff(12, 14); ma[kBoneRHand] = eff(13, 14);
        ma[kBoneLUpperArm] = eff(14, 17); ma[kBoneLForearm] = eff(17, 19); ma[kBoneLHand] = eff(18, 19);
        ma[kBoneRThigh] = eff(19, 22); ma[kBoneRShin] = eff(22, 24); ma[kBoneRFoot] = eff(23, 26);
        ma[kBoneLThigh] = eff(26, 29); ma[kBoneLShin] = eff(29, 31); ma[kBoneLFoot] = eff(30, 33);
    }

    if (static_cast<float>(simTime_) - lastLogTime_ >= 2.0f) {
        int activeA = 0, getupA = 0;
        for (const auto& a : agents_) if (a.active) { activeA++; if (a.inGetup) getupA++; }
        HPD_LOGI("MuJoCo LIVE: %.1f inf/s, active=%d (getup=%d), ncon=%d, awake=%ld/%ld nv=%ld/%ld, dt_step=%.3fs",
                 static_cast<float>(policyCalls_) / std::max(0.1f, static_cast<float>(simTime_) - lastLogTime_),
                 activeA, getupA, d_->ncon,
                 static_cast<long>(d_->ntree_awake), static_cast<long>(m_->ntree),
                 static_cast<long>(d_->nv_awake), static_cast<long>(m_->nv), static_cast<float>(simTime_));
        policyCalls_ = 0;
        lastLogTime_ = static_cast<float>(simTime_);
    }
}

void MuJoCoSimulationCore::WriteSnapshot(SimulationSnapshot& outSnapshot) {
    std::lock_guard<std::mutex> lock(mutex_);
    outSnapshot.frameIndex = frameIndex_;
    outSnapshot.simTimeSeconds = simTime_;
    outSnapshot.floorFriction = floorFriction_;
    outSnapshot.earthquakeVisualOffset = quakeOffsetY_;
    outSnapshot.gravityVector = baseGravity_;

    // Zero-allocation snapshot copy: reuse existing vector & per-agent bone/muscle buffers!
    size_t nActive = 0;
    for (const auto& a : agents_) {
        if (!a.active) continue;
        if (nActive >= outSnapshot.agents.size()) {
            outSnapshot.agents.push_back(a.render);
        } else {
            auto& dst = outSnapshot.agents[nActive];
            dst.id = a.render.id;
            dst.state = a.render.state;
            dst.rootPosition = a.render.rootPosition;
            dst.centerOfMass = a.render.centerOfMass;
            dst.leftFootGrounded = a.render.leftFootGrounded;
            dst.rightFootGrounded = a.render.rightFootGrounded;
            dst.leftFootPos = a.render.leftFootPos;
            dst.rightFootPos = a.render.rightFootPos;
            dst.chestCenter = a.render.chestCenter;
            dst.heightScale = a.render.heightScale;
            dst.widthScale = a.render.widthScale;
            dst.archetypeIndex = a.render.archetypeIndex;
            dst.shirtColor = a.render.shirtColor;
            dst.boneTransforms.resize(a.render.boneTransforms.size());
            std::memcpy(dst.boneTransforms.data(), a.render.boneTransforms.data(),
                        a.render.boneTransforms.size() * sizeof(Mat4));
            dst.muscleActivations.resize(a.render.muscleActivations.size());
            std::memcpy(dst.muscleActivations.data(), a.render.muscleActivations.data(),
                        a.render.muscleActivations.size() * sizeof(float));
        }
        ++nActive;
    }
    outSnapshot.agents.resize(nActive);
    outSnapshot.balls.clear();
    if (d_) {
        outSnapshot.balls.reserve(kMaxBalls);
        for (const auto& b : balls_) {
            if (!b.active) continue;
            const double* qp = &d_->qpos[b.qposAdr];
            // Convert MuJoCo quaternion (w,x,y,z) with basis change (x->z, y->x, z->y) -> Vulkan (x,y,z,w)
            const Quat qv{static_cast<float>(qp[5]), static_cast<float>(qp[6]), static_cast<float>(qp[4]), static_cast<float>(qp[3])};
            outSnapshot.balls.push_back({b.id, M2V(qp[0], qp[1], qp[2]), qv.normalized(), b.radius, true});
        }
    }
    outSnapshot.targetMarker.active = targetActive_;
    outSnapshot.targetMarker.position = targetPos_;
    outSnapshot.targetMarker.pulsePhase = targetPulse_;
    outSnapshot.particleEvents.swap(pendingEvents_);
    pendingEvents_.clear();
}

} // namespace hpd
