#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace pc {

enum class ShutdownReason {
    None = 0,
    BrowserClosed,
    FirstConnectTimeout,
    Requested,
};

struct ServerConfig {
    std::string bindHost = "127.0.0.1";
    uint16_t preferredPort = 8090;
    uint16_t maxPortTries = 24;
    std::string webRootDir;
    std::string assetsRootDir;
    bool exitOnBrowserClose = true;
    double firstConnectTimeoutSec = 30.0;
    double disconnectGraceSec = 3.0;
    double byeGraceSec = 1.5;
    double heartbeatTimeoutSec = 12.0;
};

class WsServer {
public:
    using TextHandler = std::function<void(const std::string&)>;
    using StatusProvider = std::function<std::string()>;

    WsServer();
    ~WsServer();

    WsServer(const WsServer&) = delete;
    WsServer& operator=(const WsServer&) = delete;

    bool Start(const ServerConfig& cfg, TextHandler onText, StatusProvider statusProvider);
    void Stop();

    // Polls sockets once (timeoutMs >= 0). Returns false if server should shut down.
    bool PollOnce(int timeoutMs);

    // Broadcasts a binary snapshot frame (opcode 0x02) to all open WebSocket clients.
    void BroadcastBinary(const uint8_t* data, size_t size);

    uint16_t Port() const { return boundPort_; }
    size_t ActiveClientCount() const;
    ShutdownReason GetShutdownReason() const { return shutdownReason_; }
    void RequestShutdown(ShutdownReason reason = ShutdownReason::Requested);

private:
    struct Impl;
    Impl* impl_ = nullptr;
    uint16_t boundPort_ = 0;
    ShutdownReason shutdownReason_ = ShutdownReason::None;
};

} // namespace pc
