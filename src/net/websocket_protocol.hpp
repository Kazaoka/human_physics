#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace human_sim {

enum class WebSocketOpcode : std::uint8_t {
    Continuation = 0x0,
    Text = 0x1,
    Binary = 0x2,
    Close = 0x8,
    Ping = 0x9,
    Pong = 0xA
};

struct WebSocketFrameDecodeResult {
    bool frameAvailable{false};
    bool protocolError{false};
    bool fin{false};
    WebSocketOpcode opcode{WebSocketOpcode::Continuation};
    std::string payload{};
    std::size_t bytesConsumed{0};
    std::string errorMessage{};
};

[[nodiscard]] std::string computeWebSocketAcceptKey(std::string_view clientKey);

[[nodiscard]] WebSocketFrameDecodeResult decodeWebSocketFrame(
    const std::uint8_t* buffer,
    std::size_t bufferLengthBytes,
    bool requireClientMask = true);

[[nodiscard]] std::vector<std::uint8_t> encodeWebSocketServerFrame(
    WebSocketOpcode opcode,
    std::string_view payload);

[[nodiscard]] std::vector<std::uint8_t> encodeWebSocketClientFrame(
    WebSocketOpcode opcode,
    std::string_view payload,
    const std::uint8_t maskingKey[4]);

} // namespace human_sim
