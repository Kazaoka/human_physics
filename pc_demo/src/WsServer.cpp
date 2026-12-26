#include "WsServer.h"

#include <winsock2.h>
#include <ws2tcpip.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_map>

namespace pc {

namespace {

using SteadyClock = std::chrono::steady_clock;
namespace fs = std::filesystem;

constexpr const char* kWsMagicGuid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
constexpr size_t kMaxHttpHeaderBytes = 32768;
constexpr size_t kMaxWsPayloadBytes = 256 * 1024;
constexpr size_t kMaxClientSendQueue = 2 * 1024 * 1024;

inline uint32_t Rol32(uint32_t v, int bits) {
    return (v << bits) | (v >> (32 - bits));
}

// Pure C++20 RFC 3174 SHA-1 (for RFC 6455 Sec-WebSocket-Accept handshake)
std::array<uint8_t, 20> Sha1(const uint8_t* data, size_t len) {
    uint32_t h0 = 0x67452301u;
    uint32_t h1 = 0xEFCDAB89u;
    uint32_t h2 = 0x98BADCFEu;
    uint32_t h3 = 0x10325476u;
    uint32_t h4 = 0xC3D2E1F0u;

    std::vector<uint8_t> msg(data, data + len);
    msg.push_back(0x80u);
    while ((msg.size() % 64u) != 56u) msg.push_back(0u);
    const uint64_t bitLen = static_cast<uint64_t>(len) * 8u;
    for (int i = 7; i >= 0; --i) {
        msg.push_back(static_cast<uint8_t>((bitLen >> (i * 8)) & 0xFFu));
    }

    for (size_t off = 0; off < msg.size(); off += 64u) {
        uint32_t w[80]{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(msg[off + i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(msg[off + i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(msg[off + i * 4 + 2]) << 8) |
                   (static_cast<uint32_t>(msg[off + i * 4 + 3]));
        }
        for (int i = 16; i < 80; ++i) {
            w[i] = Rol32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        }
        uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
        for (int i = 0; i < 80; ++i) {
            uint32_t f = 0, k = 0;
            if (i < 20) {
                f = (b & c) | ((~b) & d);
                k = 0x5A827999u;
            } else if (i < 40) {
                f = b ^ c ^ d;
                k = 0x6ED9EBA1u;
            } else if (i < 60) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8F1BBCDCu;
            } else {
                f = b ^ c ^ d;
                k = 0xCA62C1D6u;
            }
            const uint32_t temp = Rol32(a, 5) + f + e + k + w[i];
            e = d; d = c; c = Rol32(b, 30); b = a; a = temp;
        }
        h0 += a; h1 += b; h2 += c; h3 += d; h4 += e;
    }

    std::array<uint8_t, 20> digest{};
    const uint32_t hs[5] = {h0, h1, h2, h3, h4};
    for (int i = 0; i < 5; ++i) {
        digest[i * 4 + 0] = static_cast<uint8_t>((hs[i] >> 24) & 0xFFu);
        digest[i * 4 + 1] = static_cast<uint8_t>((hs[i] >> 16) & 0xFFu);
        digest[i * 4 + 2] = static_cast<uint8_t>((hs[i] >> 8) & 0xFFu);
        digest[i * 4 + 3] = static_cast<uint8_t>(hs[i] & 0xFFu);
    }
    return digest;
}

std::string Base64Encode(const uint8_t* data, size_t len) {
    static constexpr char kTbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        const uint32_t b0 = data[i];
        const uint32_t b1 = (i + 1 < len) ? data[i + 1] : 0;
        const uint32_t b2 = (i + 2 < len) ? data[i + 2] : 0;
        const uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kTbl[(triple >> 18) & 0x3Fu]);
        out.push_back(kTbl[(triple >> 12) & 0x3Fu]);
        out.push_back((i + 1 < len) ? kTbl[(triple >> 6) & 0x3Fu] : '=');
        out.push_back((i + 2 < len) ? kTbl[triple & 0x3Fu] : '=');
    }
    return out;
}

std::string ToLowerAscii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

std::string TrimAscii(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

std::vector<uint8_t> EncodeWsFrame(uint8_t opcode, const uint8_t* payload, size_t len) {
    std::vector<uint8_t> frame;
    frame.reserve(len + 10);
    frame.push_back(static_cast<uint8_t>(0x80u | (opcode & 0x0Fu)));
    if (len <= 125u) {
        frame.push_back(static_cast<uint8_t>(len));
    } else if (len <= 65535u) {
        frame.push_back(126u);
        frame.push_back(static_cast<uint8_t>((len >> 8) & 0xFFu));
        frame.push_back(static_cast<uint8_t>(len & 0xFFu));
    } else {
        frame.push_back(127u);
        for (int i = 7; i >= 0; --i) {
            frame.push_back(static_cast<uint8_t>((static_cast<uint64_t>(len) >> (i * 8)) & 0xFFu));
        }
    }
    if (len > 0 && payload) {
        frame.insert(frame.end(), payload, payload + len);
    }
    return frame;
}

const char* MimeTypeForPath(const fs::path& p) {
    const std::string ext = ToLowerAscii(p.extension().string());
    if (ext == ".html" || ext == ".htm") return "text/html; charset=utf-8";
    if (ext == ".js" || ext == ".mjs") return "text/javascript; charset=utf-8";
    if (ext == ".css") return "text/css; charset=utf-8";
    if (ext == ".json") return "application/json; charset=utf-8";
    if (ext == ".svg") return "image/svg+xml";
    if (ext == ".png") return "image/png";
    if (ext == ".txt") return "text/plain; charset=utf-8";
    if (ext == ".bin") return "application/octet-stream";
    if (ext == ".ico") return "image/x-icon";
    return "application/octet-stream";
}

bool IsSafeSubpath(const fs::path& baseCanon, const fs::path& candidate, fs::path& outCanon) {
    std::error_code ec;
    fs::path c = fs::weakly_canonical(candidate, ec);
    if (ec || !fs::exists(c, ec) || !fs::is_regular_file(c, ec)) return false;
    const auto bStr = ToLowerAscii(baseCanon.generic_string());
    const auto cStr = ToLowerAscii(c.generic_string());
    const std::string prefix = (!bStr.empty() && bStr.back() == '/') ? bStr : (bStr + "/");
    if (cStr.size() <= prefix.size() || cStr.compare(0, prefix.size(), prefix) != 0) return false;
    outCanon = c;
    return true;
}

void SetNonBlocking(SOCKET s) {
    u_long mode = 1;
    ioctlsocket(s, FIONBIO, &mode);
}

void SetNoDelay(SOCKET s) {
    BOOL nodelay = TRUE;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
}

struct ClientConn {
    SOCKET sock = INVALID_SOCKET;
    bool isWebSocket = false;
    bool closeAfterSend = false;
    bool closed = false;
    std::vector<uint8_t> recvBuf;
    std::vector<uint8_t> sendBuf;
    size_t sendOff = 0;
    uint8_t fragOpcode = 0;
    std::vector<uint8_t> fragPayload;
    SteadyClock::time_point lastSeen{};

    void QueueBytes(const void* data, size_t n, bool dropIfFull = false) {
        if (closed || n == 0) return;
        const size_t pending = (sendOff <= sendBuf.size()) ? (sendBuf.size() - sendOff) : 0;
        if (dropIfFull && pending + n > kMaxClientSendQueue) {
            return;
        }
        if (sendOff > 0 && sendOff >= sendBuf.size()) {
            sendBuf.clear();
            sendOff = 0;
        } else if (sendOff > 65536) {
            sendBuf.erase(sendBuf.begin(), sendBuf.begin() + static_cast<ptrdiff_t>(sendOff));
            sendOff = 0;
        }
        const auto* p = static_cast<const uint8_t*>(data);
        sendBuf.insert(sendBuf.end(), p, p + n);
    }

    void QueueString(const std::string& s) {
        QueueBytes(s.data(), s.size(), false);
    }
};

} // namespace

struct WsServer::Impl {
    ServerConfig cfg;
    fs::path webRootCanon;
    fs::path assetsRootCanon;
    TextHandler onText;
    StatusProvider statusProvider;
    bool wsaStarted = false;
    SOCKET listenSock = INVALID_SOCKET;
    std::vector<ClientConn> clients;
    mutable std::mutex sendMutex;
    std::atomic<size_t> activeWsCount{0};
    std::atomic<bool> byePending{false};
    SteadyClock::time_point startTime{};
    SteadyClock::time_point byeTime{};
    SteadyClock::time_point lastDisconnectTime{};
    bool everHadWsClient = false;
    bool waitingDisconnectGrace = false;
    std::atomic<bool> stopRequested{false};
    std::atomic<ShutdownReason> reqReason{ShutdownReason::None};

    void QueueHttpResponse(ClientConn& c, int code, const char* reason, const char* contentType,
                           const void* body, size_t bodyLen, bool cacheable = false) {
        std::ostringstream hdr;
        hdr << "HTTP/1.1 " << code << " " << reason << "\r\n"
            << "Content-Type: " << contentType << "\r\n"
            << "Content-Length: " << bodyLen << "\r\n"
            << "X-Content-Type-Options: nosniff\r\n"
            << "Cache-Control: " << (cacheable ? "public, max-age=3600" : "no-store") << "\r\n"
            << "Connection: close\r\n\r\n";
        c.QueueString(hdr.str());
        if (bodyLen > 0 && body) c.QueueBytes(body, bodyLen, false);
        c.closeAfterSend = true;
    }

    void QueueHttpText(ClientConn& c, int code, const char* reason, const char* contentType, const std::string& body) {
        QueueHttpResponse(c, code, reason, contentType, body.data(), body.size(), false);
    }

    void HandleHttpRequest(ClientConn& c, const std::string& rawHeader) {
        std::istringstream iss(rawHeader);
        std::string requestLine;
        if (!std::getline(iss, requestLine)) {
            QueueHttpText(c, 400, "Bad Request", "text/plain; charset=utf-8", "Bad request");
            return;
        }
        requestLine = TrimAscii(requestLine);
        std::string method, rawTarget, version;
        {
            std::istringstream rl(requestLine);
            rl >> method >> rawTarget >> version;
        }
        std::unordered_map<std::string, std::string> headers;
        std::string line;
        while (std::getline(iss, line)) {
            line = TrimAscii(line);
            if (line.empty()) break;
            const size_t col = line.find(':');
            if (col == std::string::npos) continue;
            headers[ToLowerAscii(TrimAscii(line.substr(0, col)))] = TrimAscii(line.substr(col + 1));
        }

        // Strip query string
        std::string path = rawTarget;
        const size_t q = path.find('?');
        if (q != std::string::npos) path.resize(q);

        // WebSocket upgrade on /ws
        if (method == "GET" && path == "/ws") {
            const auto upIt = headers.find("upgrade");
            const auto keyIt = headers.find("sec-websocket-key");
            if (upIt != headers.end() && ToLowerAscii(upIt->second) == "websocket" && keyIt != headers.end()) {
                const std::string concat = keyIt->second + kWsMagicGuid;
                const auto digest = Sha1(reinterpret_cast<const uint8_t*>(concat.data()), concat.size());
                const std::string accept = Base64Encode(digest.data(), digest.size());
                std::ostringstream resp;
                resp << "HTTP/1.1 101 Switching Protocols\r\n"
                     << "Upgrade: websocket\r\n"
                     << "Connection: Upgrade\r\n"
                     << "Sec-WebSocket-Accept: " << accept << "\r\n\r\n";
                c.QueueString(resp.str());
                c.isWebSocket = true;
                c.lastSeen = SteadyClock::now();
                everHadWsClient = true;
                waitingDisconnectGrace = false;
                byePending.store(false, std::memory_order_relaxed);
                return;
            }
            QueueHttpText(c, 400, "Bad Request", "text/plain; charset=utf-8", "Expected WebSocket upgrade");
            return;
        }

        // Browser-close beacon (sent on pagehide / beforeunload)
        if (path == "/api/bye" && (method == "POST" || method == "GET")) {
            byePending.store(true, std::memory_order_relaxed);
            byeTime = SteadyClock::now();
            QueueHttpText(c, 200, "OK", "text/plain; charset=utf-8", "ok");
            return;
        }

        // Health/status endpoint
        if (path == "/api/status" && method == "GET") {
            const std::string json = statusProvider ? statusProvider() : R"({"ok":true})";
            QueueHttpText(c, 200, "OK", "application/json; charset=utf-8", json);
            return;
        }

        if (method != "GET" && method != "HEAD") {
            QueueHttpText(c, 405, "Method Not Allowed", "text/plain; charset=utf-8", "Method not allowed");
            return;
        }

        if (path.find("..") != std::string::npos || path.find('\\') != std::string::npos || path.find('\0') != std::string::npos) {
            QueueHttpText(c, 403, "Forbidden", "text/plain; charset=utf-8", "Forbidden");
            return;
        }

        if (path == "/" || path.empty()) path = "/index.html";

        fs::path filePath;
        bool cacheable = false;
        if (path.rfind("/assets/", 0) == 0) {
            const std::string rel = path.substr(8);
            // Never expose raw policy binaries or backups over HTTP
            if (rel.rfind("policies/", 0) == 0 || rel.find("_bak") != std::string::npos) {
                QueueHttpText(c, 403, "Forbidden", "text/plain; charset=utf-8", "Forbidden");
                return;
            }
            if (!IsSafeSubpath(assetsRootCanon, assetsRootCanon / rel, filePath)) {
                QueueHttpText(c, 404, "Not Found", "text/plain; charset=utf-8", "Asset not found");
                return;
            }
            cacheable = false; // Local loopback: always serve latest human_*.bin without stale 1h cache!
        } else {
            const std::string rel = (path.front() == '/') ? path.substr(1) : path;
            if (!IsSafeSubpath(webRootCanon, webRootCanon / rel, filePath)) {
                QueueHttpText(c, 404, "Not Found", "text/plain; charset=utf-8", "Not found");
                return;
            }
        }

        std::ifstream ifs(filePath, std::ios::binary | std::ios::ate);
        if (!ifs) {
            QueueHttpText(c, 404, "Not Found", "text/plain; charset=utf-8", "Not found");
            return;
        }
        const std::streamsize sz = ifs.tellg();
        std::vector<uint8_t> body;
        if (sz > 0) {
            body.resize(static_cast<size_t>(sz));
            ifs.seekg(0, std::ios::beg);
            ifs.read(reinterpret_cast<char*>(body.data()), sz);
        }
        if (method == "HEAD") {
            QueueHttpResponse(c, 200, "OK", MimeTypeForPath(filePath), nullptr, body.size(), cacheable);
        } else {
            QueueHttpResponse(c, 200, "OK", MimeTypeForPath(filePath), body.data(), body.size(), cacheable);
        }
    }

    void ProcessWsFrames(ClientConn& c) {
        while (!c.closed && c.recvBuf.size() >= 2) {
            const uint8_t b0 = c.recvBuf[0];
            const uint8_t b1 = c.recvBuf[1];
            const bool fin = (b0 & 0x80u) != 0;
            const uint8_t opcode = b0 & 0x0Fu;
            const bool masked = (b1 & 0x80u) != 0;
            uint64_t payloadLen = b1 & 0x7Fu;
            size_t headerLen = 2;

            if (payloadLen == 126u) {
                if (c.recvBuf.size() < 4) return;
                payloadLen = (static_cast<uint64_t>(c.recvBuf[2]) << 8) | c.recvBuf[3];
                headerLen = 4;
            } else if (payloadLen == 127u) {
                if (c.recvBuf.size() < 10) return;
                payloadLen = 0;
                for (int i = 0; i < 8; ++i) payloadLen = (payloadLen << 8) | c.recvBuf[2 + i];
                headerLen = 10;
            }

            if (payloadLen > kMaxWsPayloadBytes) {
                c.closed = true;
                return;
            }
            const size_t maskLen = masked ? 4u : 0u;
            const size_t totalLen = headerLen + maskLen + static_cast<size_t>(payloadLen);
            if (c.recvBuf.size() < totalLen) return;

            std::vector<uint8_t> payload(static_cast<size_t>(payloadLen));
            if (payloadLen > 0) {
                const uint8_t* src = c.recvBuf.data() + headerLen + maskLen;
                if (masked) {
                    const uint8_t* mk = c.recvBuf.data() + headerLen;
                    for (size_t i = 0; i < payload.size(); ++i) payload[i] = src[i] ^ mk[i & 3u];
                } else {
                    std::memcpy(payload.data(), src, payload.size());
                }
            }
            c.recvBuf.erase(c.recvBuf.begin(), c.recvBuf.begin() + static_cast<ptrdiff_t>(totalLen));
            c.lastSeen = SteadyClock::now();

            if (opcode == 0x08u) { // Close
                const auto f = EncodeWsFrame(0x08u, nullptr, 0);
                c.QueueBytes(f.data(), f.size(), false);
                c.closeAfterSend = true;
                c.isWebSocket = false;
                return;
            } else if (opcode == 0x09u) { // Ping -> Pong
                const auto f = EncodeWsFrame(0x0Au, payload.data(), payload.size());
                c.QueueBytes(f.data(), f.size(), false);
            } else if (opcode == 0x0Au) { // Pong
                // lastSeen already refreshed
            } else if (opcode == 0x01u || opcode == 0x00u) { // Text / continuation
                if (opcode == 0x01u) {
                    c.fragOpcode = opcode;
                    c.fragPayload = std::move(payload);
                } else if (c.fragOpcode == 0x01u) {
                    c.fragPayload.insert(c.fragPayload.end(), payload.begin(), payload.end());
                    if (c.fragPayload.size() > kMaxWsPayloadBytes) {
                        c.closed = true;
                        return;
                    }
                }
                if (fin && c.fragOpcode == 0x01u) {
                    std::string txt(c.fragPayload.begin(), c.fragPayload.end());
                    c.fragOpcode = 0;
                    c.fragPayload.clear();
                    if (onText) onText(txt);
                }
            }
        }
    }
};

WsServer::WsServer() : impl_(new Impl()) {}

WsServer::~WsServer() {
    Stop();
    delete impl_;
    impl_ = nullptr;
}

bool WsServer::Start(const ServerConfig& cfg, TextHandler onText, StatusProvider statusProvider) {
    Stop();
    impl_->cfg = cfg;
    impl_->onText = std::move(onText);
    impl_->statusProvider = std::move(statusProvider);
    impl_->stopRequested.store(false, std::memory_order_relaxed);
    impl_->reqReason.store(ShutdownReason::None, std::memory_order_relaxed);
    impl_->byePending.store(false, std::memory_order_relaxed);
    impl_->everHadWsClient = false;
    impl_->waitingDisconnectGrace = false;
    shutdownReason_ = ShutdownReason::None;

    std::error_code ec;
    impl_->webRootCanon = fs::weakly_canonical(fs::path(cfg.webRootDir), ec);
    if (ec || !fs::is_directory(impl_->webRootCanon, ec)) {
        std::fprintf(stderr, "[ERR] WsServer: invalid webRootDir: %s\n", cfg.webRootDir.c_str());
        return false;
    }
    impl_->assetsRootCanon = fs::weakly_canonical(fs::path(cfg.assetsRootDir), ec);
    if (ec || !fs::is_directory(impl_->assetsRootCanon, ec)) {
        std::fprintf(stderr, "[ERR] WsServer: invalid assetsRootDir: %s\n", cfg.assetsRootDir.c_str());
        return false;
    }

    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return false;
    impl_->wsaStarted = true;

    SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (ls == INVALID_SOCKET) {
        Stop();
        return false;
    }
    BOOL reuse = TRUE;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));

    bool bound = false;
    for (uint16_t off = 0; off < cfg.maxPortTries; ++off) {
        const uint16_t tryPort = static_cast<uint16_t>(cfg.preferredPort + off);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(tryPort);
        inet_pton(AF_INET, cfg.bindHost.c_str(), &addr.sin_addr);
        if (bind(ls, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0) {
            boundPort_ = tryPort;
            bound = true;
            break;
        }
    }
    if (!bound) {
        // Fallback: OS-assigned ephemeral port
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = 0;
        inet_pton(AF_INET, cfg.bindHost.c_str(), &addr.sin_addr);
        if (bind(ls, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0) {
            int alen = sizeof(addr);
            if (getsockname(ls, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
                boundPort_ = ntohs(addr.sin_port);
                bound = true;
            }
        }
    }
    if (!bound || listen(ls, 16) != 0) {
        closesocket(ls);
        Stop();
        return false;
    }
    SetNonBlocking(ls);
    impl_->listenSock = ls;
    impl_->startTime = SteadyClock::now();
    return true;
}

void WsServer::Stop() {
    if (!impl_) return;
    {
        std::lock_guard<std::mutex> lock(impl_->sendMutex);
        for (auto& c : impl_->clients) {
            if (c.sock != INVALID_SOCKET) {
                closesocket(c.sock);
                c.sock = INVALID_SOCKET;
            }
        }
        impl_->clients.clear();
        impl_->activeWsCount.store(0, std::memory_order_relaxed);
    }
    if (impl_->listenSock != INVALID_SOCKET) {
        closesocket(impl_->listenSock);
        impl_->listenSock = INVALID_SOCKET;
    }
    if (impl_->wsaStarted) {
        WSACleanup();
        impl_->wsaStarted = false;
    }
}

void WsServer::RequestShutdown(ShutdownReason reason) {
    impl_->reqReason.store(reason, std::memory_order_relaxed);
    impl_->stopRequested.store(true, std::memory_order_relaxed);
}

size_t WsServer::ActiveClientCount() const {
    return impl_ ? impl_->activeWsCount.load(std::memory_order_relaxed) : 0;
}

void WsServer::BroadcastBinary(const uint8_t* data, size_t size) {
    if (!impl_ || size == 0 || !data) return;
    if (impl_->activeWsCount.load(std::memory_order_relaxed) == 0) return;
    const auto frame = EncodeWsFrame(0x02u, data, size);
    std::lock_guard<std::mutex> lock(impl_->sendMutex);
    for (auto& c : impl_->clients) {
        if (!c.closed && c.isWebSocket && !c.closeAfterSend) {
            c.QueueBytes(frame.data(), frame.size(), true);
        }
    }
}

bool WsServer::PollOnce(int timeoutMs) {
    if (!impl_ || impl_->listenSock == INVALID_SOCKET) return false;
    if (impl_->stopRequested.load(std::memory_order_relaxed)) {
        shutdownReason_ = impl_->reqReason.load(std::memory_order_relaxed);
        return false;
    }

    fd_set readSet{};
    fd_set writeSet{};
    FD_ZERO(&readSet);
    FD_ZERO(&writeSet);
    FD_SET(impl_->listenSock, &readSet);

    {
        std::lock_guard<std::mutex> lock(impl_->sendMutex);
        for (const auto& c : impl_->clients) {
            if (c.closed || c.sock == INVALID_SOCKET) continue;
            FD_SET(c.sock, &readSet);
            if (c.sendOff < c.sendBuf.size()) FD_SET(c.sock, &writeSet);
        }
    }

    timeval tv{};
    const int clamped = std::max(0, timeoutMs);
    tv.tv_sec = clamped / 1000;
    tv.tv_usec = (clamped % 1000) * 1000;
    select(0, &readSet, &writeSet, nullptr, &tv);

    const auto now = SteadyClock::now();

    // Accept new connections
    if (FD_ISSET(impl_->listenSock, &readSet)) {
        for (int tries = 0; tries < 16; ++tries) {
            SOCKET cs = accept(impl_->listenSock, nullptr, nullptr);
            if (cs == INVALID_SOCKET) break;
            SetNonBlocking(cs);
            SetNoDelay(cs);
            ClientConn cc;
            cc.sock = cs;
            cc.lastSeen = now;
            std::lock_guard<std::mutex> lock(impl_->sendMutex);
            impl_->clients.push_back(std::move(cc));
        }
    }

    // I/O per client
    size_t wsCount = 0;
    std::vector<uint8_t> tmp(16384);
    {
        std::lock_guard<std::mutex> lock(impl_->sendMutex);
        for (auto& c : impl_->clients) {
            if (c.closed || c.sock == INVALID_SOCKET) continue;

            if (FD_ISSET(c.sock, &readSet)) {
                while (true) {
                    const int r = recv(c.sock, reinterpret_cast<char*>(tmp.data()), static_cast<int>(tmp.size()), 0);
                    if (r > 0) {
                        c.recvBuf.insert(c.recvBuf.end(), tmp.data(), tmp.data() + r);
                        if (!c.isWebSocket && c.recvBuf.size() > kMaxHttpHeaderBytes) {
                            c.closed = true;
                            break;
                        }
                    } else if (r == 0) {
                        c.closed = true;
                        break;
                    } else {
                        const int err = WSAGetLastError();
                        if (err != WSAEWOULDBLOCK) c.closed = true;
                        break;
                    }
                }
            }

            if (!c.closed && !c.recvBuf.empty()) {
                if (!c.isWebSocket) {
                    const char* needle = "\r\n\r\n";
                    auto it = std::search(c.recvBuf.begin(), c.recvBuf.end(), needle, needle + 4);
                    if (it != c.recvBuf.end()) {
                        const size_t hdrEnd = static_cast<size_t>((it - c.recvBuf.begin()) + 4);
                        std::string rawHdr(c.recvBuf.begin(), c.recvBuf.begin() + static_cast<ptrdiff_t>(hdrEnd));
                        c.recvBuf.erase(c.recvBuf.begin(), c.recvBuf.begin() + static_cast<ptrdiff_t>(hdrEnd));
                        impl_->HandleHttpRequest(c, rawHdr);
                        if (c.isWebSocket && !c.recvBuf.empty()) {
                            impl_->ProcessWsFrames(c);
                        }
                    }
                } else {
                    impl_->ProcessWsFrames(c);
                }
            }

            if (!c.closed && c.sendOff < c.sendBuf.size()) {
                while (c.sendOff < c.sendBuf.size()) {
                    const size_t rem = c.sendBuf.size() - c.sendOff;
                    const int chunk = static_cast<int>(std::min<size_t>(rem, 65536));
                    const int s = send(c.sock, reinterpret_cast<const char*>(c.sendBuf.data() + c.sendOff), chunk, 0);
                    if (s > 0) {
                        c.sendOff += static_cast<size_t>(s);
                    } else {
                        const int err = WSAGetLastError();
                        if (err != WSAEWOULDBLOCK) c.closed = true;
                        break;
                    }
                }
                if (c.sendOff >= c.sendBuf.size()) {
                    c.sendBuf.clear();
                    c.sendOff = 0;
                    if (c.closeAfterSend) c.closed = true;
                }
            }

            // Drop idle hung WS sockets or stale HTTP sockets
            const double idleSec = std::chrono::duration<double>(now - c.lastSeen).count();
            if (!c.closed && c.isWebSocket && idleSec > impl_->cfg.heartbeatTimeoutSec) {
                c.closed = true;
            } else if (!c.closed && !c.isWebSocket && !c.closeAfterSend && idleSec > 10.0) {
                c.closed = true;
            }

            if (!c.closed && c.isWebSocket) ++wsCount;
        }

        // Cleanup closed sockets
        impl_->clients.erase(
            std::remove_if(impl_->clients.begin(), impl_->clients.end(), [](ClientConn& c) {
                if (c.closed) {
                    if (c.sock != INVALID_SOCKET) {
                        closesocket(c.sock);
                        c.sock = INVALID_SOCKET;
                    }
                    return true;
                }
                return false;
            }),
            impl_->clients.end());
    }

    impl_->activeWsCount.store(wsCount, std::memory_order_relaxed);

    // Browser-close auto-shutdown state machine
    if (impl_->cfg.exitOnBrowserClose) {
        if (!impl_->everHadWsClient) {
            const double elapsed = std::chrono::duration<double>(now - impl_->startTime).count();
            if (elapsed >= impl_->cfg.firstConnectTimeoutSec) {
                shutdownReason_ = ShutdownReason::FirstConnectTimeout;
                return false;
            }
        } else {
            if (wsCount == 0) {
                if (!impl_->waitingDisconnectGrace) {
                    impl_->waitingDisconnectGrace = true;
                    impl_->lastDisconnectTime = now;
                }
                const double sinceDisc = std::chrono::duration<double>(now - impl_->lastDisconnectTime).count();
                if (impl_->byePending.load(std::memory_order_relaxed)) {
                    const double sinceBye = std::chrono::duration<double>(now - impl_->byeTime).count();
                    if (sinceBye >= impl_->cfg.byeGraceSec) {
                        shutdownReason_ = ShutdownReason::BrowserClosed;
                        return false;
                    }
                }
                if (sinceDisc >= impl_->cfg.disconnectGraceSec) {
                    shutdownReason_ = ShutdownReason::BrowserClosed;
                    return false;
                }
            } else {
                impl_->waitingDisconnectGrace = false;
                // Note: if user closed a tab that sent /api/bye while another tab is still open, clear byePending!
                if (impl_->byePending.load(std::memory_order_relaxed)) {
                    const double sinceBye = std::chrono::duration<double>(now - impl_->byeTime).count();
                    if (sinceBye >= impl_->cfg.byeGraceSec) {
                        impl_->byePending.store(false, std::memory_order_relaxed);
                    }
                }
            }
        }
    }

    return true;
}

} // namespace pc
