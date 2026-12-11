#include "core/app_version.hpp"
#include "core/config.hpp"
#include "core/logger.hpp"
#include "net/http_ws_server.hpp"
#include "sim/simulation_controller.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>

#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#endif

namespace {

std::filesystem::path resolveExistingPath(
    const std::filesystem::path& candidate,
    const std::filesystem::path& exeDir,
    const std::filesystem::path& configRootDir) {
    if (std::filesystem::exists(candidate)) {
        return candidate;
    }
    if (!configRootDir.empty()) {
        const auto fromConfigRoot = configRootDir / candidate;
        if (std::filesystem::exists(fromConfigRoot)) {
            return fromConfigRoot;
        }
    }
    std::filesystem::path probeDir = exeDir;
    for (int depth = 0; depth < 4 && !probeDir.empty(); ++depth) {
        const auto probeCandidate = probeDir / candidate;
        if (std::filesystem::exists(probeCandidate)) {
            return probeCandidate;
        }
        probeDir = probeDir.parent_path();
    }
    return candidate;
}

bool openUrlInDefaultBrowser(const std::string& url) {
#ifdef _WIN32
    const auto result = reinterpret_cast<INT_PTR>(
        ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL));
    return result > 32;
#else
    (void)url;
    return false;
#endif
}

} // namespace

int main(int argc, char* argv[]) {
    const std::filesystem::path exeDir =
        (argc > 0 && argv[0] != nullptr)
            ? std::filesystem::absolute(std::filesystem::path(argv[0])).parent_path()
            : std::filesystem::current_path();

    std::string configPath =
        resolveExistingPath("config/simulator_config.json", exeDir, {}).string();
    int overridePort = -1;
    double maxRunDurationSeconds = -1.0;
    bool noBrowser = false;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--config" && i + 1 < argc) {
            configPath = argv[++i];
        } else if (arg == "--port" && i + 1 < argc) {
            overridePort = std::atoi(argv[++i]);
        } else if (arg == "--max-seconds" && i + 1 < argc) {
            maxRunDurationSeconds = std::atof(argv[++i]);
        } else if (arg == "--no-browser") {
            noBrowser = true;
        }
    }

    human_sim::Logger logger;
    human_sim::SimulatorConfig config{};

    const human_sim::ConfigLoadResult loadResult = human_sim::loadConfigFromFile(configPath);
    if (loadResult.success) {
        config = loadResult.config;
    } else {
        logger.warning(
            "Main",
            "Using default configuration (" + loadResult.errorMessage + ")");
    }

    const std::filesystem::path configFileDir =
        std::filesystem::absolute(std::filesystem::path(configPath)).parent_path();
    const std::filesystem::path projectRootGuess = configFileDir.parent_path();
    config.server.webRootDirectory =
        resolveExistingPath(config.server.webRootDirectory, exeDir, projectRootGuess).string();

    if (overridePort > 0 && overridePort <= 65535) {
        config.server.port = static_cast<std::uint16_t>(overridePort);
    }
    if (noBrowser) {
        config.server.openBrowserOnStart = false;
        config.server.exitWhenBrowserCloses = false;
    }

    if (!logger.openLogFile(config.logging.logFilePath, config.logging.enableConsoleOutput)) {
        logger.warning("Main", "Could not open log file: " + config.logging.logFilePath);
    }

    logger.info(
        "Main",
        std::string("Starting Human Physics Simulator v") + human_sim::kAppVersion +
            " (Phase 0 Foundation)");

    const std::string appHost =
        config.server.bindAddress == "0.0.0.0" ? "127.0.0.1" : config.server.bindAddress;
    const std::string appUrl = "http://" + appHost + ":" + std::to_string(config.server.port) + "/";

    if (human_sim::probeRunningInstance(appHost, config.server.port)) {
        logger.info("Main", "Simulator is already running; showing " + appUrl);
        if (config.server.openBrowserOnStart) {
            openUrlInDefaultBrowser(appUrl);
        }
        return EXIT_SUCCESS;
    }

    human_sim::SimulationController simulationController(config, logger);
    human_sim::HttpWebSocketServer server(config.server, simulationController, logger);

    if (!server.start()) {
        logger.error("Main", "Failed to start HTTP/WebSocket server");
        return EXIT_FAILURE;
    }

    if (config.server.openBrowserOnStart) {
        if (openUrlInDefaultBrowser(appUrl)) {
            logger.info("Main", "Opened " + appUrl + " in the default browser");
        } else {
            logger.warning("Main", "Could not open a browser automatically; open " + appUrl + " manually");
        }
    }

    auto previousTickTime = std::chrono::steady_clock::now();
    const auto startTime = previousTickTime;
    bool browserEverConnected = false;
    auto lastBrowserSeenTime = startTime;

    while (server.isRunning()) {
        const auto currentTickTime = std::chrono::steady_clock::now();
        const double elapsedWallSeconds =
            std::chrono::duration<double>(currentTickTime - previousTickTime).count();
        previousTickTime = currentTickTime;

        simulationController.advanceWallClock(elapsedWallSeconds);

        if (simulationController.consumeSnapshotReady() &&
            server.connectedWebSocketClientCount() > 0) {
            server.broadcastWebSocketText(simulationController.buildSnapshotJsonString());
        }

        server.pollOnce(config.server.pollTimeoutMilliseconds);

        if (config.server.exitWhenBrowserCloses) {
            if (server.activeBrowserClientCount() > 0) {
                browserEverConnected = true;
                lastBrowserSeenTime = currentTickTime;
            } else {
                const double idleSeconds =
                    std::chrono::duration<double>(currentTickTime - lastBrowserSeenTime).count();
                if (browserEverConnected &&
                    idleSeconds >= config.server.browserDisconnectGraceSeconds) {
                    logger.info("Main", "Browser closed; shutting down");
                    break;
                }
                if (!browserEverConnected &&
                    idleSeconds >= config.server.browserFirstConnectTimeoutSeconds) {
                    logger.info("Main", "No browser connected; shutting down");
                    break;
                }
            }
        }

        if (maxRunDurationSeconds > 0.0) {
            const double totalElapsedSeconds =
                std::chrono::duration<double>(currentTickTime - startTime).count();
            if (totalElapsedSeconds >= maxRunDurationSeconds) {
                logger.info("Main", "Reached --max-seconds limit; shutting down cleanly");
                break;
            }
        }
    }

    server.stop();
    logger.info("Main", "Human Physics Simulator stopped cleanly");
    return EXIT_SUCCESS;
}
