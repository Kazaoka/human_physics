#include "net/http_ws_server.hpp"
#include "core/app_version.hpp"
#include "net/websocket_protocol.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <vector>

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

namespace human_sim {

namespace {

// Sent by the simulator page once per second. A WebSocket without recent heartbeats is not
// an open page (for example a stale connection held by another process) and does not keep
// the program alive.
constexpr std::string_view kBrowserHeartbeatMessage = "{\"type\":\"heartbeat\"}";
constexpr std::string_view kBrowserByeMessage = "{\"type\":\"client_bye\"}";
constexpr auto kBrowserHeartbeatTimeout = std::chrono::seconds(8);

#if defined(_WIN32)
using SocketHandle = SOCKET;
constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;

void closeSocketHandle(SocketHandle sock) noexcept {
    if (sock != kInvalidSocket) {
        closesocket(sock);
    }
}

class WinsockGuard {
public:
    WinsockGuard() {
        WSADATA wsaData{};
        initialized_ = (WSAStartup(MAKEWORD(2, 2), &wsaData) == 0);
    }
    ~WinsockGuard() {
        if (initialized_) {
            WSACleanup();
        }
    }
    WinsockGuard(const WinsockGuard&) = delete;
    WinsockGuard& operator=(const WinsockGuard&) = delete;

    [[nodiscard]] bool isInitialized() const noexcept { return initialized_; }

private:
    bool initialized_{false};
};
#endif

struct ClientConnection {
    SocketHandle socket{kInvalidSocket};
    bool isWebSocket{false};
    bool closeAfterSend{false};
    bool sawBrowserHeartbeat{false};
    std::chrono::steady_clock::time_point lastBrowserHeartbeat{};
    std::vector<std::uint8_t> receiveBuffer{};
    std::vector<std::uint8_t> sendBuffer{};

    ClientConnection() = default;
    explicit ClientConnection(SocketHandle s) noexcept : socket(s) {}
    ~ClientConnection() {
        closeSocketHandle(socket);
    }

    ClientConnection(const ClientConnection&) = delete;
    ClientConnection& operator=(const ClientConnection&) = delete;

    ClientConnection(ClientConnection&& other) noexcept
        : socket(other.socket),
          isWebSocket(other.isWebSocket),
          closeAfterSend(other.closeAfterSend),
          receiveBuffer(std::move(other.receiveBuffer)),
          sendBuffer(std::move(other.sendBuffer)) {
        other.socket = kInvalidSocket;
    }

    ClientConnection& operator=(ClientConnection&& other) noexcept {
        if (this != &other) {
            closeSocketHandle(socket);
            socket = other.socket;
            isWebSocket = other.isWebSocket;
            closeAfterSend = other.closeAfterSend;
            receiveBuffer = std::move(other.receiveBuffer);
            sendBuffer = std::move(other.sendBuffer);
            other.socket = kInvalidSocket;
        }
        return *this;
    }
};

std::string toLowerAscii(std::string_view input) {
    std::string out(input);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return out;
}

std::string trimAscii(std::string_view input) {
    std::size_t first = 0;
    while (first < input.size() && std::isspace(static_cast<unsigned char>(input[first]))) {
        ++first;
    }
    std::size_t last = input.size();
    while (last > first && std::isspace(static_cast<unsigned char>(input[last - 1U]))) {
        --last;
    }
    return std::string(input.substr(first, last - first));
}

std::string_view contentTypeForPath(std::string_view path) noexcept {
    if (path.ends_with(".html")) {
        return "text/html; charset=utf-8";
    }
    if (path.ends_with(".css")) {
        return "text/css; charset=utf-8";
    }
    if (path.ends_with(".js")) {
        return "application/javascript; charset=utf-8";
    }
    if (path.ends_with(".json")) {
        return "application/json; charset=utf-8";
    }
    if (path.ends_with(".png")) {
        return "image/png";
    }
    if (path.ends_with(".svg")) {
        return "image/svg+xml";
    }
    return "text/plain; charset=utf-8";
}

void queueRawBytes(ClientConnection& client, std::string_view text) {
    client.sendBuffer.insert(
        client.sendBuffer.end(),
        reinterpret_cast<const std::uint8_t*>(text.data()),
        reinterpret_cast<const std::uint8_t*>(text.data()) + text.size());
}

void queueRawBytes(ClientConnection& client, const std::vector<std::uint8_t>& bytes) {
    client.sendBuffer.insert(client.sendBuffer.end(), bytes.begin(), bytes.end());
}

void queueHttpResponse(
    ClientConnection& client,
    int statusCode,
    std::string_view statusText,
    std::string_view contentType,
    std::string_view body) {
    std::ostringstream headerStream;
    headerStream << "HTTP/1.1 " << statusCode << ' ' << statusText << "\r\n"
                 << "Content-Type: " << contentType << "\r\n"
                 << "Content-Length: " << body.size() << "\r\n"
                 << "Cache-Control: no-store\r\n"
                 << "Connection: close\r\n\r\n";
    queueRawBytes(client, headerStream.str());
    queueRawBytes(client, body);
    client.closeAfterSend = true;
}

} // namespace

struct HttpWebSocketServer::Impl {
    ServerConfig config;
    SimulationController& simulationController;
    Logger& logger;
    WinsockGuard winsockGuard{};
    SocketHandle listenSocket{kInvalidSocket};
    std::uint16_t boundPort{0};
    bool running{false};
    std::vector<ClientConnection> clients{};

    Impl(const ServerConfig& cfg, SimulationController& sim, Logger& log)
        : config(cfg), simulationController(sim), logger(log) {}

    ~Impl() {
        stop();
    }

    bool start() {
        if (running) {
            return true;
        }
        if (!winsockGuard.isInitialized()) {
            logger.error("HttpWebSocketServer", "WSAStartup failed");
            return false;
        }

        listenSocket = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (listenSocket == kInvalidSocket) {
            logger.error("HttpWebSocketServer", "Failed to create TCP listen socket");
            return false;
        }

        const char reuseAddr = 1;
        setsockopt(listenSocket, SOL_SOCKET, SO_REUSEADDR, &reuseAddr, sizeof(reuseAddr));

        u_long nonBlockingMode = 1;
        ioctlsocket(listenSocket, FIONBIO, &nonBlockingMode);

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(config.port);
        if (inet_pton(AF_INET, config.bindAddress.c_str(), &addr.sin_addr) != 1) {
            addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        }

        if (bind(listenSocket, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == SOCKET_ERROR) {
            logger.error(
                "HttpWebSocketServer",
                "Failed to bind listen socket on " + config.bindAddress + ":" + std::to_string(config.port));
            closeSocketHandle(listenSocket);
            listenSocket = kInvalidSocket;
            return false;
        }

        sockaddr_in boundAddr{};
        int boundAddrLen = sizeof(boundAddr);
        if (getsockname(listenSocket, reinterpret_cast<sockaddr*>(&boundAddr), &boundAddrLen) == 0) {
            boundPort = ntohs(boundAddr.sin_port);
        } else {
            boundPort = config.port;
        }

        if (listen(listenSocket, SOMAXCONN) == SOCKET_ERROR) {
            logger.error("HttpWebSocketServer", "listen() failed");
            closeSocketHandle(listenSocket);
            listenSocket = kInvalidSocket;
            return false;
        }

        running = true;
        logger.info(
            "HttpWebSocketServer",
            "Server listening on http://" + config.bindAddress + ":" + std::to_string(boundPort));
        return true;
    }

    void stop() {
        clients.clear();
        if (listenSocket != kInvalidSocket) {
            closeSocketHandle(listenSocket);
            listenSocket = kInvalidSocket;
        }
        running = false;
    }

    void acceptNewClients() {
        while (running) {
            sockaddr_in clientAddr{};
            int clientAddrLen = sizeof(clientAddr);
            SocketHandle clientSock = accept(
                listenSocket,
                reinterpret_cast<sockaddr*>(&clientAddr),
                &clientAddrLen);
            if (clientSock == kInvalidSocket) {
                break;
            }
            u_long nonBlockingMode = 1;
            ioctlsocket(clientSock, FIONBIO, &nonBlockingMode);
            clients.emplace_back(clientSock);
        }
    }

    bool handleHttpOrHandshake(ClientConnection& client) {
        const std::string_view bufferView(
            reinterpret_cast<const char*>(client.receiveBuffer.data()),
            client.receiveBuffer.size());
        const std::size_t headerEnd = bufferView.find("\r\n\r\n");
        if (headerEnd == std::string_view::npos) {
            if (client.receiveBuffer.size() > 16384U) {
                queueHttpResponse(client, 400, "Bad Request", "text/plain; charset=utf-8", "Header too large");
            }
            return true;
        }

        const std::string headerBlock(bufferView.substr(0, headerEnd));
        client.receiveBuffer.erase(
            client.receiveBuffer.begin(),
            client.receiveBuffer.begin() + static_cast<std::ptrdiff_t>(headerEnd + 4U));

        std::istringstream stream(headerBlock);
        std::string requestLine;
        if (!std::getline(stream, requestLine)) {
            queueHttpResponse(client, 400, "Bad Request", "text/plain; charset=utf-8", "Invalid request line");
            return true;
        }
        if (!requestLine.empty() && requestLine.back() == '\r') {
            requestLine.pop_back();
        }

        std::istringstream reqLineStream(requestLine);
        std::string method;
        std::string rawTarget;
        std::string httpVersion;
        reqLineStream >> method >> rawTarget >> httpVersion;

        if (method != "GET" || rawTarget.empty()) {
            queueHttpResponse(client, 405, "Method Not Allowed", "text/plain; charset=utf-8", "Only GET is supported");
            return true;
        }

        std::string upgradeHeader;
        std::string secWebSocketKey;
        std::string line;
        while (std::getline(stream, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            const std::size_t colonPos = line.find(':');
            if (colonPos == std::string::npos) {
                continue;
            }
            const std::string headerName = toLowerAscii(trimAscii(line.substr(0, colonPos)));
            const std::string headerValue = trimAscii(line.substr(colonPos + 1U));
            if (headerName == "upgrade") {
                upgradeHeader = toLowerAscii(headerValue);
            } else if (headerName == "sec-websocket-key") {
                secWebSocketKey = headerValue;
            }
        }

        if (upgradeHeader == "websocket") {
            if (secWebSocketKey.empty()) {
                queueHttpResponse(client, 400, "Bad Request", "text/plain; charset=utf-8", "Missing Sec-WebSocket-Key");
                return true;
            }
            const std::string acceptKey = computeWebSocketAcceptKey(secWebSocketKey);
            std::ostringstream handshakeResponse;
            handshakeResponse << "HTTP/1.1 101 Switching Protocols\r\n"
                              << "Upgrade: websocket\r\n"
                              << "Connection: Upgrade\r\n"
                              << "Sec-WebSocket-Accept: " << acceptKey << "\r\n\r\n";
            queueRawBytes(client, handshakeResponse.str());
            client.isWebSocket = true;
            client.sawBrowserHeartbeat = false;
            const std::string initialSnapshot = simulationController.buildSnapshotJsonString();
            queueRawBytes(client, encodeWebSocketServerFrame(WebSocketOpcode::Text, initialSnapshot));
            logger.info("HttpWebSocketServer", "WebSocket client connected");
            return true;
        }

        serveStaticFile(client, rawTarget);
        return true;
    }

    void serveStaticFile(ClientConnection& client, std::string_view rawTarget) {
        const std::size_t queryPos = rawTarget.find('?');
        std::string cleanPath(rawTarget.substr(0, queryPos));
        if (cleanPath == "/" || cleanPath.empty()) {
            cleanPath = "/index.html";
        }

        if (cleanPath == "/api/status") {
            const std::string snapshotJson = simulationController.buildSnapshotJsonString();
            queueHttpResponse(client, 200, "OK", "application/json; charset=utf-8", snapshotJson);
            return;
        }

        if (cleanPath == "/api/app-info") {
            const std::string infoJson =
                std::string("{\"app\":\"human_physics_simulator\",\"version\":\"") + kAppVersion + "\"}";
            queueHttpResponse(client, 200, "OK", "application/json; charset=utf-8", infoJson);
            return;
        }

        // Reject directory traversal attempts
        if (cleanPath.find("..") != std::string::npos) {
            queueHttpResponse(client, 403, "Forbidden", "text/plain; charset=utf-8", "Forbidden path");
            return;
        }

        const std::filesystem::path webRootPath = std::filesystem::path(config.webRootDirectory);
        const std::filesystem::path requestedFile = webRootPath / cleanPath.substr(1U);

        std::ifstream fileStream(requestedFile, std::ios::in | std::ios::binary);
        if (!fileStream.is_open()) {
            queueHttpResponse(client, 404, "Not Found", "text/plain; charset=utf-8", "File not found");
            return;
        }

        std::ostringstream bodyBuffer;
        bodyBuffer << fileStream.rdbuf();
        queueHttpResponse(
            client,
            200,
            "OK",
            contentTypeForPath(cleanPath),
            bodyBuffer.str());
    }

    bool handleWebSocketFrames(ClientConnection& client) {
        while (!client.receiveBuffer.empty()) {
            const WebSocketFrameDecodeResult decoded = decodeWebSocketFrame(
                client.receiveBuffer.data(),
                client.receiveBuffer.size(),
                true);

            if (decoded.protocolError) {
                logger.warning("HttpWebSocketServer", "WebSocket protocol error: " + decoded.errorMessage);
                return false;
            }
            if (!decoded.frameAvailable) {
                break;
            }

            client.receiveBuffer.erase(
                client.receiveBuffer.begin(),
                client.receiveBuffer.begin() + static_cast<std::ptrdiff_t>(decoded.bytesConsumed));

            if (decoded.opcode == WebSocketOpcode::Close) {
                queueRawBytes(client, encodeWebSocketServerFrame(WebSocketOpcode::Close, ""));
                client.closeAfterSend = true;
                return true;
            }
            if (decoded.opcode == WebSocketOpcode::Ping) {
                queueRawBytes(client, encodeWebSocketServerFrame(WebSocketOpcode::Pong, decoded.payload));
                continue;
            }
            if (decoded.opcode == WebSocketOpcode::Text) {
                if (decoded.payload == kBrowserHeartbeatMessage) {
                    client.sawBrowserHeartbeat = true;
                    client.lastBrowserHeartbeat = std::chrono::steady_clock::now();
                    continue;
                }
                if (decoded.payload == kBrowserByeMessage) {
                    client.sawBrowserHeartbeat = false;
                    continue;
                }
                const CommandResponse response = simulationController.handleClientMessageJson(decoded.payload);
                queueRawBytes(
                    client,
                    encodeWebSocketServerFrame(WebSocketOpcode::Text, response.responseJson));
            }
        }
        return true;
    }

    void pollOnce(int timeoutMilliseconds) {
        if (!running || listenSocket == kInvalidSocket) {
            return;
        }

        fd_set readSet;
        fd_set writeSet;
        FD_ZERO(&readSet);
        FD_ZERO(&writeSet);

        FD_SET(listenSocket, &readSet);
        for (const auto& client : clients) {
            if (client.socket != kInvalidSocket) {
                FD_SET(client.socket, &readSet);
                if (!client.sendBuffer.empty()) {
                    FD_SET(client.socket, &writeSet);
                }
            }
        }

        timeval timeout{};
        const int clampedTimeoutMs = std::max(0, timeoutMilliseconds);
        timeout.tv_sec = clampedTimeoutMs / 1000;
        timeout.tv_usec = (clampedTimeoutMs % 1000) * 1000;

        select(0, &readSet, &writeSet, nullptr, &timeout);

        if (FD_ISSET(listenSocket, &readSet)) {
            acceptNewClients();
        }

        for (std::size_t i = 0; i < clients.size();) {
            ClientConnection& client = clients[i];
            bool keepAlive = true;

            if (client.socket != kInvalidSocket && FD_ISSET(client.socket, &readSet)) {
                std::uint8_t tempBuffer[4096];
                const int bytesRead = recv(
                    client.socket,
                    reinterpret_cast<char*>(tempBuffer),
                    static_cast<int>(sizeof(tempBuffer)),
                    0);
                if (bytesRead <= 0) {
                    keepAlive = false;
                } else {
                    client.receiveBuffer.insert(
                        client.receiveBuffer.end(),
                        tempBuffer,
                        tempBuffer + bytesRead);
                    if (!client.isWebSocket) {
                        keepAlive = handleHttpOrHandshake(client);
                    }
                    if (keepAlive && client.isWebSocket && !client.receiveBuffer.empty()) {
                        keepAlive = handleWebSocketFrames(client);
                    }
                }
            }

            if (keepAlive && client.socket != kInvalidSocket && !client.sendBuffer.empty()) {
                const int bytesSent = send(
                    client.socket,
                    reinterpret_cast<const char*>(client.sendBuffer.data()),
                    static_cast<int>(client.sendBuffer.size()),
                    0);
                if (bytesSent > 0) {
                    client.sendBuffer.erase(
                        client.sendBuffer.begin(),
                        client.sendBuffer.begin() + bytesSent);
                } else if (bytesSent == SOCKET_ERROR) {
                    const int err = WSAGetLastError();
                    if (err != WSAEWOULDBLOCK) {
                        keepAlive = false;
                    }
                }
                if (client.closeAfterSend && client.sendBuffer.empty()) {
                    keepAlive = false;
                }
            }

            if (!keepAlive) {
                clients.erase(clients.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
    }

    void broadcastWebSocketText(std::string_view textPayload) {
        const std::vector<std::uint8_t> encodedFrame =
            encodeWebSocketServerFrame(WebSocketOpcode::Text, textPayload);
        for (auto& client : clients) {
            if (client.isWebSocket && !client.closeAfterSend) {
                queueRawBytes(client, encodedFrame);
            }
        }
    }
};

HttpWebSocketServer::HttpWebSocketServer(
    const ServerConfig& config,
    SimulationController& simulationController,
    Logger& logger)
    : impl_(std::make_unique<Impl>(config, simulationController, logger)) {}

HttpWebSocketServer::~HttpWebSocketServer() = default;

bool probeRunningInstance(const std::string& host, std::uint16_t port) {
    WinsockGuard winsock;
    if (!winsock.isInitialized()) {
        return false;
    }

    const SocketHandle sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (sock == kInvalidSocket) {
        return false;
    }

    const DWORD timeoutMs = 1000;
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeoutMs), sizeof(timeoutMs));
    setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&timeoutMs), sizeof(timeoutMs));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1 ||
        connect(sock, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0) {
        closeSocketHandle(sock);
        return false;
    }

    const std::string request =
        "GET /api/app-info HTTP/1.1\r\nHost: " + host + "\r\nConnection: close\r\n\r\n";
    if (send(sock, request.data(), static_cast<int>(request.size()), 0) < 0) {
        closeSocketHandle(sock);
        return false;
    }

    std::string response;
    char buffer[512];
    for (;;) {
        const int bytesRead = recv(sock, buffer, static_cast<int>(sizeof(buffer)), 0);
        if (bytesRead <= 0) {
            break;
        }
        response.append(buffer, static_cast<std::size_t>(bytesRead));
    }
    closeSocketHandle(sock);

    return response.find("200 OK") != std::string::npos &&
           response.find("\"app\":\"human_physics_simulator\"") != std::string::npos;
}

bool HttpWebSocketServer::start() {
    return impl_->start();
}

void HttpWebSocketServer::stop() {
    impl_->stop();
}

void HttpWebSocketServer::pollOnce(int timeoutMilliseconds) {
    impl_->pollOnce(timeoutMilliseconds);
}

void HttpWebSocketServer::broadcastWebSocketText(std::string_view textPayload) {
    impl_->broadcastWebSocketText(textPayload);
}

bool HttpWebSocketServer::isRunning() const noexcept {
    return impl_->running;
}

std::uint16_t HttpWebSocketServer::boundPort() const noexcept {
    return impl_->boundPort;
}

std::size_t HttpWebSocketServer::connectedWebSocketClientCount() const noexcept {
    std::size_t count = 0;
    for (const auto& client : impl_->clients) {
        if (client.isWebSocket && !client.closeAfterSend) {
            ++count;
        }
    }
    return count;
}

std::size_t HttpWebSocketServer::activeBrowserClientCount() const noexcept {
    const auto now = std::chrono::steady_clock::now();
    std::size_t count = 0;
    for (const auto& client : impl_->clients) {
        if (client.isWebSocket && !client.closeAfterSend && client.sawBrowserHeartbeat &&
            now - client.lastBrowserHeartbeat <= kBrowserHeartbeatTimeout) {
            ++count;
        }
    }
    return count;
}

} // namespace human_sim
