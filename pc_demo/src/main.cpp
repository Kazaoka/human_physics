#include "WsServer.h"

#include "physics/MuJoCoSimulationCore.h"

#include <windows.h>
#include <shellapi.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr uint32_t kSnapshotMagic = 0x31534850u; // "PHS1"

// Minimal safe JSON value extractors for low-frequency browser control commands.
bool JsonFindString(const std::string& json, const char* key, std::string& out) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t p = json.find(pat);
    if (p == std::string::npos) return false;
    p = json.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < json.size() && (json[p] == ' ' || json[p] == '\t' || json[p] == '\r' || json[p] == '\n')) ++p;
    if (p >= json.size() || json[p] != '"') return false;
    ++p;
    size_t e = p;
    while (e < json.size() && json[e] != '"') ++e;
    if (e >= json.size()) return false;
    out = json.substr(p, e - p);
    return true;
}

bool JsonFindDouble(const std::string& json, const char* key, double& out) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t p = json.find(pat);
    if (p == std::string::npos) return false;
    p = json.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < json.size() && (json[p] == ' ' || json[p] == '\t' || json[p] == '\r' || json[p] == '\n')) ++p;
    char* endPtr = nullptr;
    const double val = std::strtod(json.c_str() + p, &endPtr);
    if (endPtr == json.c_str() + p || !std::isfinite(val)) return false;
    out = val;
    return true;
}

bool JsonFindBool(const std::string& json, const char* key, bool& out) {
    const std::string pat = std::string("\"") + key + "\"";
    size_t p = json.find(pat);
    if (p == std::string::npos) return false;
    p = json.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < json.size() && (json[p] == ' ' || json[p] == '\t' || json[p] == '\r' || json[p] == '\n')) ++p;
    if (json.compare(p, 4, "true") == 0) { out = true; return true; }
    if (json.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}

fs::path ResolveExistingDir(const fs::path& exeDir, const std::vector<fs::path>& relCandidates) {
    fs::path probe = exeDir;
    for (int depth = 0; depth < 6 && !probe.empty(); ++depth) {
        for (const auto& rel : relCandidates) {
            std::error_code ec;
            fs::path cand = probe / rel;
            if (fs::is_directory(cand, ec)) return fs::weakly_canonical(cand, ec);
        }
        const fs::path parent = probe.parent_path();
        if (parent == probe) break;
        probe = parent;
    }
    return {};
}

// Packs SimulationSnapshot into compact little-endian "PHS1" binary WebSocket frame:
//   Header: 64 bytes
//   Per agent: 1216 bytes (all 16 bones Mat4 + 16 muscle activations + metadata)
//   Per ball: 36 bytes
//   Per particle event: 32 bytes
void PackSnapshotBinary(const hpd::SimulationSnapshot& snap, std::vector<uint8_t>& out) {
    const uint32_t nAgents = static_cast<uint32_t>(snap.agents.size());
    const uint32_t nBalls = static_cast<uint32_t>(snap.balls.size());
    const uint32_t nEvents = static_cast<uint32_t>(snap.particleEvents.size());
    const size_t totalBytes = 64u + nAgents * 1216u + nBalls * 36u + nEvents * 32u;
    out.resize(totalBytes);
    uint8_t* ptr = out.data();

    auto wrU32 = [&](uint32_t v) { std::memcpy(ptr, &v, 4); ptr += 4; };
    auto wrI32 = [&](int32_t v)  { std::memcpy(ptr, &v, 4); ptr += 4; };
    auto wrF32 = [&](float v)    { std::memcpy(ptr, &v, 4); ptr += 4; };
    auto wrF64 = [&](double v)   { std::memcpy(ptr, &v, 8); ptr += 8; };
    auto wrVec3 = [&](const hpd::Vec3& v) { wrF32(v.x); wrF32(v.y); wrF32(v.z); };

    // Header (64 bytes)
    wrU32(kSnapshotMagic);
    wrU32(nAgents);
    wrU32(nBalls);
    wrU32(nEvents);
    wrF64(snap.simTimeSeconds);
    wrF32(snap.floorFriction);
    wrF32(snap.earthquakeVisualOffset);
    wrVec3(snap.gravityVector);
    wrU32(snap.targetMarker.active ? 1u : 0u);
    wrVec3(snap.targetMarker.position);
    wrF32(snap.targetMarker.pulsePhase);

    // Agents (1216 bytes each)
    for (const auto& a : snap.agents) {
        wrI32(a.id);
        wrI32(static_cast<int32_t>(a.state));
        wrI32(a.archetypeIndex);
        wrI32((a.leftFootGrounded ? 1 : 0) | (a.rightFootGrounded ? 2 : 0));

        wrF32(a.heightScale); wrF32(a.widthScale); wrF32(0.0f); wrF32(0.0f);
        wrVec3(a.shirtColor); wrF32(0.0f);
        wrVec3(a.rootPosition); wrF32(0.0f);
        wrVec3(a.centerOfMass); wrF32(0.0f);
        wrVec3(a.leftFootPos); wrF32(0.0f);
        wrVec3(a.rightFootPos); wrF32(0.0f);
        wrVec3(a.chestCenter); wrF32(0.0f);

        for (size_t bi = 0; bi < hpd::kBoneCount; ++bi) {
            if (bi < a.boneTransforms.size()) {
                std::memcpy(ptr, a.boneTransforms[bi].m, 64);
            } else {
                const hpd::Mat4 id = hpd::Mat4::identity();
                std::memcpy(ptr, id.m, 64);
            }
            ptr += 64;
        }
        for (size_t bi = 0; bi < hpd::kBoneCount; ++bi) {
            wrF32((bi < a.muscleActivations.size()) ? a.muscleActivations[bi] : 0.1f);
        }
    }

    // Balls (36 bytes each)
    for (const auto& b : snap.balls) {
        wrI32(b.id);
        wrVec3(b.position);
        wrF32(b.rotation.x);
        wrF32(b.rotation.y);
        wrF32(b.rotation.z);
        wrF32(b.rotation.w);
        wrF32(b.radius);
    }

    // Particle events (32 bytes each)
    for (const auto& ev : snap.particleEvents) {
        wrVec3(ev.position);
        wrVec3(ev.normal);
        wrF32(ev.impulse);
        wrI32(ev.type);
    }
}

void WriteLog(std::ofstream& logFile, const std::string& msg) {
    if (!logFile.is_open()) return;
    logFile << msg << "\n";
    logFile.flush();
}

} // namespace

int main(int argc, char* argv[]) {
    const fs::path exeDir =
        (argc > 0 && argv[0] != nullptr) ? fs::absolute(fs::path(argv[0])).parent_path() : fs::current_path();

    uint16_t preferredPort = 8090;
    bool openBrowser = true;
    bool exitOnClose = true;
    double maxSeconds = -1.0;
    double firstConnectTimeout = 30.0;
    double disconnectGrace = 3.0;
    std::string webDirArg;
    std::string assetsDirArg;
    std::string logPath = (exeDir / "physhuman_pc.log").string();

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--port" && i + 1 < argc) {
            preferredPort = static_cast<uint16_t>(std::clamp(std::atoi(argv[++i]), 1, 65535));
        } else if (arg == "--no-browser") {
            openBrowser = false;
        } else if (arg == "--no-exit-on-close") {
            exitOnClose = false;
        } else if (arg == "--max-seconds" && i + 1 < argc) {
            maxSeconds = std::atof(argv[++i]);
        } else if (arg == "--first-connect-timeout" && i + 1 < argc) {
            firstConnectTimeout = std::max(1.0, std::atof(argv[++i]));
        } else if (arg == "--disconnect-grace" && i + 1 < argc) {
            disconnectGrace = std::max(0.5, std::atof(argv[++i]));
        } else if (arg == "--web-dir" && i + 1 < argc) {
            webDirArg = argv[++i];
        } else if (arg == "--assets-dir" && i + 1 < argc) {
            assetsDirArg = argv[++i];
        } else if (arg == "--log" && i + 1 < argc) {
            logPath = argv[++i];
        }
    }

    std::ofstream logFile(logPath, std::ios::out | std::ios::trunc);
    WriteLog(logFile, std::string("PHYSHUMAN PC v") + PHYSHUMAN_VERSION + " starting...");

    const fs::path webDir = !webDirArg.empty()
                                ? fs::path(webDirArg)
                                : ResolveExistingDir(exeDir, {"web", "pc_demo/web"});
    const fs::path assetsDir = !assetsDirArg.empty()
                                   ? fs::path(assetsDirArg)
                                   : ResolveExistingDir(exeDir, {"assets", "android_demo/app/src/main/assets"});

    if (webDir.empty() || assetsDir.empty()) {
        WriteLog(logFile, "ERROR: failed to locate webDir='" + webDir.string() + "' or assetsDir='" + assetsDir.string() + "'");
        return 1;
    }
    WriteLog(logFile, "webDir=" + webDir.string());
    WriteLog(logFile, "assetsDir=" + assetsDir.string());

    // Initialize pure MuJoCo 4.1.0 + neural policy core (100% identical to Android v2.14.0!)
    std::mutex coreMutex;
    std::unique_ptr<hpd::MuJoCoSimulationCore> simCore = std::make_unique<hpd::MuJoCoSimulationCore>(assetsDir.string());
    std::atomic<float> simTimeScale{1.0f};
    std::atomic<bool> resetRequested{false};
    std::atomic<bool> simRunning{true};
    std::atomic<int> lastAgentCount{3};
    std::atomic<int> lastLocoMode{0};
    std::atomic<bool> lastIceOn{false};

    pc::WsServer server;
    pc::ServerConfig scfg;
    scfg.preferredPort = preferredPort;
    scfg.webRootDir = webDir.string();
    scfg.assetsRootDir = assetsDir.string();
    scfg.exitOnBrowserClose = exitOnClose;
    scfg.firstConnectTimeoutSec = firstConnectTimeout;
    scfg.disconnectGraceSec = disconnectGrace;

    auto handleCommand = [&](const std::string& json) {
        std::string cmd;
        if (!JsonFindString(json, "cmd", cmd)) return;
        if (cmd == "hb") return;
        if (cmd == "slowMo") {
            bool held = false;
            if (JsonFindBool(json, "held", held)) {
                simTimeScale.store(held ? 0.25f : 1.0f, std::memory_order_relaxed);
            }
            return;
        }
        if (cmd == "reset") {
            resetRequested.store(true, std::memory_order_relaxed);
            return;
        }
        std::lock_guard<std::mutex> lock(coreMutex);
        if (!simCore) return;
        if (cmd == "spawn") {
            simCore->SpawnAgent({0.0f, 2.2f, 0.0f});
        } else if (cmd == "remove") {
            simCore->RemoveLastAgent();
        } else if (cmd == "gather") {
            simCore->GatherAllToCenter();
        } else if (cmd == "loco") {
            double mode = 0;
            if (JsonFindDouble(json, "mode", mode)) {
                const int m = static_cast<int>(std::clamp(mode, 0.0, 2.0));
                lastLocoMode.store(m, std::memory_order_relaxed);
                simCore->SetLocomotionMode(m);
            }
        } else if (cmd == "ice") {
            bool on = false;
            if (JsonFindBool(json, "on", on)) {
                lastIceOn.store(on, std::memory_order_relaxed);
                simCore->SetFloorFriction(on ? 0.05f : 1.0f);
            }
        } else if (cmd == "gravity") {
            double gx = 0.0, gy = -9.81, gz = 0.0;
            if (JsonFindDouble(json, "x", gx) && JsonFindDouble(json, "y", gy) && JsonFindDouble(json, "z", gz)) {
                simCore->SetGravityVector({static_cast<float>(gx), static_cast<float>(gy), static_cast<float>(gz)});
            }
        } else if (cmd == "target") {
            double x = 0.0, z = 0.0;
            if (JsonFindDouble(json, "x", x) && JsonFindDouble(json, "z", z)) {
                simCore->SetGlobalTarget({static_cast<float>(x), 0.0f, static_cast<float>(z)});
            }
        } else if (cmd == "clearTarget") {
            simCore->ClearTarget();
        } else if (cmd == "select") {
            double id = -1;
            if (JsonFindDouble(json, "agentId", id)) {
                simCore->SetLockedAgent(static_cast<int>(id));
            }
        } else if (cmd == "throwBall") {
            double tid = -1, sx = 0, sy = 1.25, sz = 1.8, vx = 0, vy = 0, vz = -12;
            JsonFindDouble(json, "targetId", tid);
            if (JsonFindDouble(json, "sx", sx) && JsonFindDouble(json, "sy", sy) && JsonFindDouble(json, "sz", sz) &&
                JsonFindDouble(json, "vx", vx) && JsonFindDouble(json, "vy", vy) && JsonFindDouble(json, "vz", vz)) {
                simCore->ThrowBallAtAgent(static_cast<int>(tid),
                                          {static_cast<float>(sx), static_cast<float>(sy), static_cast<float>(sz)},
                                          {static_cast<float>(vx), static_cast<float>(vy), static_cast<float>(vz)});
            }
        } else if (cmd == "floorImpulse") {
            double x = 0, y = 0, z = 0;
            if (JsonFindDouble(json, "x", x) && JsonFindDouble(json, "y", y) && JsonFindDouble(json, "z", z)) {
                simCore->TriggerFloorImpulse({static_cast<float>(x), static_cast<float>(y), static_cast<float>(z)});
            }
        } else if (cmd == "jump") {
            double tid = -1, style = -1;
            JsonFindDouble(json, "targetId", tid);
            JsonFindDouble(json, "style", style);
            simCore->TriggerJump(static_cast<int>(tid), static_cast<int>(style));
        }
    };

    const auto startTime = std::chrono::steady_clock::now();
    auto statusProvider = [&]() -> std::string {
        const double up = std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count();
        std::ostringstream os;
        os << "{\"ok\":true,\"version\":\"" << PHYSHUMAN_VERSION
           << "\",\"agents\":" << lastAgentCount.load(std::memory_order_relaxed)
           << ",\"locoMode\":" << lastLocoMode.load(std::memory_order_relaxed)
           << ",\"iceOn\":" << (lastIceOn.load(std::memory_order_relaxed) ? "true" : "false")
           << ",\"clients\":" << server.ActiveClientCount()
           << ",\"uptime\":" << up << "}";
        return os.str();
    };

    if (!server.Start(scfg, handleCommand, statusProvider)) {
        WriteLog(logFile, "ERROR: WsServer::Start failed");
        return 2;
    }

    const std::string url = "http://127.0.0.1:" + std::to_string(server.Port()) + "/";
    WriteLog(logFile, "Listening on " + url);
    if (openBrowser) {
        ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    }

    // 60 Hz outer simulation + binary broadcast thread (inner physics remains exact 200 Hz / 50 Hz policy!)
    std::thread simThread([&]() {
        constexpr float kOuterDt = 1.0f / 60.0f;
        hpd::SimulationSnapshot snap;
        std::vector<uint8_t> packet;
        auto nextTick = std::chrono::steady_clock::now();
        while (simRunning.load(std::memory_order_relaxed)) {
            if (resetRequested.exchange(false, std::memory_order_relaxed)) {
                std::lock_guard<std::mutex> lock(coreMutex);
                simCore = std::make_unique<hpd::MuJoCoSimulationCore>(assetsDir.string());
                lastLocoMode.store(0, std::memory_order_relaxed);
                lastIceOn.store(false, std::memory_order_relaxed);
                simTimeScale.store(1.0f, std::memory_order_relaxed);
                nextTick = std::chrono::steady_clock::now();
            }
            const auto now = std::chrono::steady_clock::now();
            if (now - nextTick > std::chrono::milliseconds(50)) nextTick = now;

            const float scale = simTimeScale.load(std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> lock(coreMutex);
                simCore->Step(kOuterDt * scale);
                simCore->WriteSnapshot(snap);
            }
            lastAgentCount.store(static_cast<int>(snap.agents.size()), std::memory_order_relaxed);
            if (server.ActiveClientCount() > 0) {
                PackSnapshotBinary(snap, packet);
                server.BroadcastBinary(packet.data(), packet.size());
            }
            nextTick += std::chrono::microseconds(16667);
            std::this_thread::sleep_until(nextTick);
        }
    });

    // Main loop: zero GUI window, exits immediately when browser closes (or --max-seconds reached)
    while (server.PollOnce(8)) {
        if (maxSeconds > 0.0) {
            const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - startTime).count();
            if (elapsed >= maxSeconds) {
                server.RequestShutdown(pc::ShutdownReason::Requested);
            }
        }
    }

    const auto reason = server.GetShutdownReason();
    WriteLog(logFile, "Shutting down cleanly (reason=" + std::to_string(static_cast<int>(reason)) + ")");
    simRunning.store(false, std::memory_order_relaxed);
    if (simThread.joinable()) simThread.join();
    server.Stop();
    WriteLog(logFile, "Exited cleanly.");
    return 0;
}
