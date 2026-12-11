#include "net/websocket_protocol.hpp"

#include <array>
#include <bit>
#include <cstring>

namespace human_sim {

namespace {

constexpr std::string_view kWebSocketGuid = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
constexpr std::size_t kMaxFramePayloadBytes = 256 * 1024;

std::array<std::uint8_t, 20> sha1Digest(std::string_view data) noexcept {
    std::uint32_t h0 = 0x67452301U;
    std::uint32_t h1 = 0xEFCDAB89U;
    std::uint32_t h2 = 0x98BADCFEU;
    std::uint32_t h3 = 0x10325476U;
    std::uint32_t h4 = 0xC3D2E1F0U;

    const std::uint64_t bitLength = static_cast<std::uint64_t>(data.size()) * 8ULL;

    std::vector<std::uint8_t> padded(data.begin(), data.end());
    padded.push_back(0x80U);
    while ((padded.size() % 64U) != 56U) {
        padded.push_back(0x00U);
    }
    for (int shift = 56; shift >= 0; shift -= 8) {
        padded.push_back(static_cast<std::uint8_t>((bitLength >> shift) & 0xFFULL));
    }

    for (std::size_t chunkOffset = 0; chunkOffset < padded.size(); chunkOffset += 64U) {
        std::uint32_t w[80]{};
        for (std::size_t i = 0; i < 16U; ++i) {
            const std::size_t idx = chunkOffset + i * 4U;
            w[i] = (static_cast<std::uint32_t>(padded[idx]) << 24U) |
                   (static_cast<std::uint32_t>(padded[idx + 1U]) << 16U) |
                   (static_cast<std::uint32_t>(padded[idx + 2U]) << 8U) |
                   static_cast<std::uint32_t>(padded[idx + 3U]);
        }
        for (std::size_t i = 16U; i < 80U; ++i) {
            w[i] = std::rotl(w[i - 3U] ^ w[i - 8U] ^ w[i - 14U] ^ w[i - 16U], 1);
        }

        std::uint32_t a = h0;
        std::uint32_t b = h1;
        std::uint32_t c = h2;
        std::uint32_t d = h3;
        std::uint32_t e = h4;

        for (std::size_t i = 0; i < 80U; ++i) {
            std::uint32_t f = 0U;
            std::uint32_t k = 0U;
            if (i < 20U) {
                f = (b & c) | ((~b) & d);
                k = 0x5A827999U;
            } else if (i < 40U) {
                f = b ^ c ^ d;
                k = 0x6ED9EBA1U;
            } else if (i < 60U) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8F1BBCDCU;
            } else {
                f = b ^ c ^ d;
                k = 0xCA62C1D6U;
            }

            const std::uint32_t temp = std::rotl(a, 5) + f + e + k + w[i];
            e = d;
            d = c;
            c = std::rotl(b, 30);
            b = a;
            a = temp;
        }

        h0 += a;
        h1 += b;
        h2 += c;
        h3 += d;
        h4 += e;
    }

    std::array<std::uint8_t, 20> digest{};
    const std::uint32_t words[5] = {h0, h1, h2, h3, h4};
    for (std::size_t i = 0; i < 5U; ++i) {
        digest[i * 4U] = static_cast<std::uint8_t>((words[i] >> 24U) & 0xFFU);
        digest[i * 4U + 1U] = static_cast<std::uint8_t>((words[i] >> 16U) & 0xFFU);
        digest[i * 4U + 2U] = static_cast<std::uint8_t>((words[i] >> 8U) & 0xFFU);
        digest[i * 4U + 3U] = static_cast<std::uint8_t>(words[i] & 0xFFU);
    }
    return digest;
}

std::string base64Encode(const std::uint8_t* bytes, std::size_t length) {
    constexpr char kAlphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string output;
    output.reserve(((length + 2U) / 3U) * 4U);

    for (std::size_t i = 0; i < length; i += 3U) {
        const std::uint32_t b0 = bytes[i];
        const std::uint32_t b1 = (i + 1U < length) ? bytes[i + 1U] : 0U;
        const std::uint32_t b2 = (i + 2U < length) ? bytes[i + 2U] : 0U;
        const std::uint32_t triple = (b0 << 16U) | (b1 << 8U) | b2;

        output.push_back(kAlphabet[(triple >> 18U) & 0x3FU]);
        output.push_back(kAlphabet[(triple >> 12U) & 0x3FU]);
        output.push_back((i + 1U < length) ? kAlphabet[(triple >> 6U) & 0x3FU] : '=');
        output.push_back((i + 2U < length) ? kAlphabet[triple & 0x3FU] : '=');
    }
    return output;
}

} // namespace

std::string computeWebSocketAcceptKey(std::string_view clientKey) {
    std::string combined;
    combined.reserve(clientKey.size() + kWebSocketGuid.size());
    combined.append(clientKey);
    combined.append(kWebSocketGuid);

    const auto digest = sha1Digest(combined);
    return base64Encode(digest.data(), digest.size());
}

WebSocketFrameDecodeResult decodeWebSocketFrame(
    const std::uint8_t* buffer,
    std::size_t bufferLengthBytes,
    bool requireClientMask) {
    WebSocketFrameDecodeResult result{};
    if (buffer == nullptr || bufferLengthBytes < 2U) {
        return result;
    }

    const std::uint8_t byte0 = buffer[0];
    const std::uint8_t byte1 = buffer[1];

    const bool fin = (byte0 & 0x80U) != 0U;
    const std::uint8_t rsv = (byte0 & 0x70U);
    if (rsv != 0U) {
        result.protocolError = true;
        result.errorMessage = "Non-zero RSV bits in WebSocket frame";
        return result;
    }

    const auto opcode = static_cast<WebSocketOpcode>(byte0 & 0x0FU);
    const bool masked = (byte1 & 0x80U) != 0U;
    if (requireClientMask && !masked) {
        result.protocolError = true;
        result.errorMessage = "Client-to-server WebSocket frame must be masked";
        return result;
    }

    std::uint64_t payloadLength = static_cast<std::uint64_t>(byte1 & 0x7FU);
    std::size_t headerOffset = 2U;

    if (payloadLength == 126U) {
        if (bufferLengthBytes < headerOffset + 2U) {
            return result;
        }
        payloadLength = (static_cast<std::uint64_t>(buffer[2]) << 8U) |
                        static_cast<std::uint64_t>(buffer[3]);
        headerOffset += 2U;
    } else if (payloadLength == 127U) {
        if (bufferLengthBytes < headerOffset + 8U) {
            return result;
        }
        payloadLength = 0ULL;
        for (std::size_t i = 0; i < 8U; ++i) {
            payloadLength = (payloadLength << 8U) | static_cast<std::uint64_t>(buffer[2U + i]);
        }
        headerOffset += 8U;
    }

    if (payloadLength > kMaxFramePayloadBytes) {
        result.protocolError = true;
        result.errorMessage = "WebSocket frame payload exceeds maximum allowed size";
        return result;
    }

    std::uint8_t maskingKey[4]{};
    if (masked) {
        if (bufferLengthBytes < headerOffset + 4U) {
            return result;
        }
        std::memcpy(maskingKey, buffer + headerOffset, 4U);
        headerOffset += 4U;
    }

    const auto payloadSize = static_cast<std::size_t>(payloadLength);
    if (bufferLengthBytes < headerOffset + payloadSize) {
        return result;
    }

    result.frameAvailable = true;
    result.fin = fin;
    result.opcode = opcode;
    result.bytesConsumed = headerOffset + payloadSize;
    result.payload.resize(payloadSize);

    for (std::size_t i = 0; i < payloadSize; ++i) {
        std::uint8_t byteVal = buffer[headerOffset + i];
        if (masked) {
            byteVal ^= maskingKey[i % 4U];
        }
        result.payload[i] = static_cast<char>(byteVal);
    }

    return result;
}

std::vector<std::uint8_t> encodeWebSocketServerFrame(
    WebSocketOpcode opcode,
    std::string_view payload) {
    std::vector<std::uint8_t> frame;
    const std::size_t length = payload.size();
    frame.reserve(10U + length);

    frame.push_back(static_cast<std::uint8_t>(0x80U | (static_cast<std::uint8_t>(opcode) & 0x0FU)));
    if (length < 126U) {
        frame.push_back(static_cast<std::uint8_t>(length));
    } else if (length <= 0xFFFFU) {
        frame.push_back(126U);
        frame.push_back(static_cast<std::uint8_t>((length >> 8U) & 0xFFU));
        frame.push_back(static_cast<std::uint8_t>(length & 0xFFU));
    } else {
        frame.push_back(127U);
        const std::uint64_t len64 = static_cast<std::uint64_t>(length);
        for (int shift = 56; shift >= 0; shift -= 8) {
            frame.push_back(static_cast<std::uint8_t>((len64 >> shift) & 0xFFULL));
        }
    }

    frame.insert(
        frame.end(),
        reinterpret_cast<const std::uint8_t*>(payload.data()),
        reinterpret_cast<const std::uint8_t*>(payload.data()) + length);
    return frame;
}

std::vector<std::uint8_t> encodeWebSocketClientFrame(
    WebSocketOpcode opcode,
    std::string_view payload,
    const std::uint8_t maskingKey[4]) {
    std::vector<std::uint8_t> frame;
    const std::size_t length = payload.size();
    frame.reserve(14U + length);

    frame.push_back(static_cast<std::uint8_t>(0x80U | (static_cast<std::uint8_t>(opcode) & 0x0FU)));
    if (length < 126U) {
        frame.push_back(static_cast<std::uint8_t>(0x80U | length));
    } else if (length <= 0xFFFFU) {
        frame.push_back(static_cast<std::uint8_t>(0x80U | 126U));
        frame.push_back(static_cast<std::uint8_t>((length >> 8U) & 0xFFU));
        frame.push_back(static_cast<std::uint8_t>(length & 0xFFU));
    } else {
        frame.push_back(static_cast<std::uint8_t>(0x80U | 127U));
        const std::uint64_t len64 = static_cast<std::uint64_t>(length);
        for (int shift = 56; shift >= 0; shift -= 8) {
            frame.push_back(static_cast<std::uint8_t>((len64 >> shift) & 0xFFULL));
        }
    }

    for (std::size_t i = 0; i < 4U; ++i) {
        frame.push_back(maskingKey[i]);
    }
    for (std::size_t i = 0; i < length; ++i) {
        const auto rawByte = static_cast<std::uint8_t>(payload[i]);
        frame.push_back(rawByte ^ maskingKey[i % 4U]);
    }
    return frame;
}

} // namespace human_sim
