#pragma once

#include "core/config.hpp"
#include "core/logger.hpp"
#include "sim/simulation_controller.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace human_sim {

class HttpWebSocketServer {
public:
    HttpWebSocketServer(
        const ServerConfig& config,
        SimulationController& simulationController,
        Logger& logger);
    ~HttpWebSocketServer();

    HttpWebSocketServer(const HttpWebSocketServer&) = delete;
    HttpWebSocketServer& operator=(const HttpWebSocketServer&) = delete;

    [[nodiscard]] bool start();
    void stop();

    // Non-blocking network poll & I/O step.
    void pollOnce(int timeoutMilliseconds);

    void broadcastWebSocketText(std::string_view textPayload);

    [[nodiscard]] bool isRunning() const noexcept;
    [[nodiscard]] std::uint16_t boundPort() const noexcept;
    [[nodiscard]] std::size_t connectedWebSocketClientCount() const noexcept;
    // WebSocket clients that recently sent a browser heartbeat (i.e. an open simulator page).
    [[nodiscard]] std::size_t activeBrowserClientCount() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// True when a simulator server already answers /api/app-info on host:port.
[[nodiscard]] bool probeRunningInstance(const std::string& host, std::uint16_t port);

} // namespace human_sim
