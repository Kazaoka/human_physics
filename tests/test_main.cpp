#include "core/config.hpp"
#include "core/json.hpp"
#include "core/logger.hpp"
#include "net/http_ws_server.hpp"
#include "net/websocket_protocol.hpp"
#include "sim/simulation_controller.hpp"
#include "test_harness.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <winsock2.h>
#include <ws2tcpip.h>
#endif

namespace {

void testJsonParserAndSerializer() {
    const std::string validJson = R"({
        "type": "set_reach_target",
        "requestId": 1,
        "target": {
            "x": 2.0,
            "y": 0.4,
            "z": 1.2
        },
        "active": true
    })";

    const human_sim::JsonParseResult result = human_sim::parseJson(validJson);
    TEST_CHECK(result.success);
    TEST_CHECK(result.value.isObject());

    const human_sim::JsonValue* typeVal = result.value.find("type");
    TEST_CHECK(typeVal != nullptr && typeVal->isString());
    TEST_CHECK(typeVal->asString() == "set_reach_target");

    const human_sim::JsonValue* targetVal = result.value.find("target");
    TEST_CHECK(targetVal != nullptr && targetVal->isObject());
    TEST_CHECK( std::abs(targetVal->find("x")->asNumber() - 2.0) < 1e-9);
    TEST_CHECK( std::abs(targetVal->find("y")->asNumber() - 0.4) < 1e-9);
    TEST_CHECK( std::abs(targetVal->find("z")->asNumber() - 1.2) < 1e-9);

    // Reject NaN / Infinity tokens in JSON
    const human_sim::JsonParseResult nanResult =
        human_sim::parseJson(R"({"x": NaN})");
    TEST_CHECK(!nanResult.success);

    const human_sim::JsonParseResult infResult =
        human_sim::parseJson(R"({"x": Infinity})");
    TEST_CHECK(!infResult.success);

    // Roundtrip serialization
    const std::string serialized = result.value.serialize(false);
    const human_sim::JsonParseResult reparsed = human_sim::parseJson(serialized);
    TEST_CHECK(reparsed.success);
    TEST_CHECK(reparsed.value.find("type")->asString() == "set_reach_target");
}

void testConfigLoading() {
    const human_sim::ConfigLoadResult fileResult =
        human_sim::loadConfigFromFile("config/simulator_config.json");
    TEST_CHECK(fileResult.success);
    TEST_CHECK(std::abs(fileResult.config.simulation.physicsFrequencyHz - 120.0) < 1e-9);
    TEST_CHECK(std::abs(fileResult.config.simulation.snapshotFrequencyHz - 30.0) < 1e-9);

    const human_sim::ConfigLoadResult invalidHzResult =
        human_sim::loadConfigFromJsonString(R"({
            "simulation": { "physicsFrequencyHz": -10.0 }
        })");
    TEST_CHECK(!invalidHzResult.success);
}

void testSimulationControllerAndInputValidation() {
    human_sim::Logger logger;
    logger.setConsoleOutputEnabled(false);

    human_sim::SimulatorConfig config{};
    config.simulation.physicsFrequencyHz = 120.0;
    config.simulation.snapshotFrequencyHz = 30.0;
    config.simulation.startPaused = false;

    human_sim::SimulationController controller(config, logger);
    TEST_CHECK(controller.stepCount() == 0);
    TEST_CHECK(!controller.isPaused());
    TEST_CHECK(controller.reachState() == human_sim::ReachState::Idle);

    // Fixed step advancement: 0.1 s at 120 Hz = 12 steps
    const std::uint64_t stepsExecuted = controller.advanceWallClock(0.1);
    TEST_CHECK(stepsExecuted == 12);
    TEST_CHECK(controller.stepCount() == 12);
    TEST_CHECK(std::abs(controller.simulationTimeSeconds() - (12.0 / 120.0)) < 1e-9);

    // Pause and verify wall clock does not advance physics steps
    const auto pauseResp = controller.handleClientMessageJson(
        R"({"type":"pause_simulation","requestId":10})");
    TEST_CHECK(pauseResp.accepted);
    TEST_CHECK(controller.isPaused());

    const std::uint64_t pausedSteps = controller.advanceWallClock(0.5);
    TEST_CHECK(pausedSteps == 0);
    TEST_CHECK(controller.stepCount() == 12);

    // Single step while paused
    const auto stepResp = controller.handleClientMessageJson(
        R"({"type":"step_simulation","requestId":11})");
    TEST_CHECK(stepResp.accepted);
    TEST_CHECK(controller.stepCount() == 13);
    TEST_CHECK(std::abs(controller.simulationTimeSeconds() - (13.0 / 120.0)) < 1e-9);

    // Valid target command
    const auto validTargetResp = controller.handleClientMessageJson(
        R"({"type":"set_reach_target","requestId":1,"target":{"x":2.0,"y":0.4,"z":1.2}})");
    TEST_CHECK(validTargetResp.accepted);
    TEST_CHECK(controller.hasTarget());
    TEST_CHECK(controller.reachState() == human_sim::ReachState::LookAtTarget);
    TEST_CHECK(std::abs(controller.targetPositionMeters().xMeters - 2.0) < 1e-9);
    TEST_CHECK(std::abs(controller.targetPositionMeters().yMeters - 0.4) < 1e-9);
    TEST_CHECK(std::abs(controller.targetPositionMeters().zMeters - 1.2) < 1e-9);

    // Reject NaN via C++ API
    const auto nanResp = controller.setReachTarget(
        2,
        std::numeric_limits<double>::quiet_NaN(),
        0.4,
        1.2);
    TEST_CHECK(!nanResp.accepted);

    // Reject Infinity via C++ API
    const auto infResp = controller.setReachTarget(
        3,
        2.0,
        std::numeric_limits<double>::infinity(),
        1.2);
    TEST_CHECK(!infResp.accepted);

    // Reject abnormally large coordinate via JSON
    const auto hugeCoordResp = controller.handleClientMessageJson(
        R"({"type":"set_reach_target","requestId":4,"target":{"x":5000.0,"y":0.4,"z":1.2}})");
    TEST_CHECK(!hugeCoordResp.accepted);

    // Ensure previous valid target was not overwritten by rejected inputs
    TEST_CHECK(std::abs(controller.targetPositionMeters().xMeters - 2.0) < 1e-9);

    // Reset simulation
    const auto resetResp = controller.handleClientMessageJson(
        R"({"type":"reset_simulation","requestId":5})");
    TEST_CHECK(resetResp.accepted);
    TEST_CHECK(controller.stepCount() == 0);
    TEST_CHECK(!controller.hasTarget());
    TEST_CHECK(controller.reachState() == human_sim::ReachState::Idle);
}

void testWebSocketProtocol() {
    // RFC 6455 Section 1.3 standard test vector
    const std::string acceptKey =
        human_sim::computeWebSocketAcceptKey("dGhlIHNhbXBsZSBub25jZQ==");
    TEST_CHECK(acceptKey == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");

    const std::uint8_t mask[4] = {0x37U, 0xFAU, 0x21U, 0x3DU};
    const std::string message = R"({"type":"set_reach_target","requestId":1})";
    const std::vector<std::uint8_t> encoded = human_sim::encodeWebSocketClientFrame(
        human_sim::WebSocketOpcode::Text,
        message,
        mask);

    const human_sim::WebSocketFrameDecodeResult decoded = human_sim::decodeWebSocketFrame(
        encoded.data(),
        encoded.size(),
        true);
    TEST_CHECK(decoded.frameAvailable);
    TEST_CHECK(!decoded.protocolError);
    TEST_CHECK(decoded.fin);
    TEST_CHECK(decoded.opcode == human_sim::WebSocketOpcode::Text);
    TEST_CHECK(decoded.payload == message);
    TEST_CHECK(decoded.bytesConsumed == encoded.size());
}

void testHttpAndWebSocketServerEndToEnd() {
    human_sim::Logger logger;
    logger.setConsoleOutputEnabled(false);

    human_sim::SimulatorConfig config{};
    config.server.bindAddress = "127.0.0.1";
    config.server.port = 18980;
    config.server.webRootDirectory = "web";

    human_sim::SimulationController controller(config, logger);
    human_sim::HttpWebSocketServer server(config.server, controller, logger);

    TEST_CHECK(server.start());
    const std::uint16_t port = server.boundPort();
    TEST_CHECK(port > 0);

    // 1. Test HTTP static serving of "/"
    {
        SOCKET httpSock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        TEST_CHECK(httpSock != INVALID_SOCKET);

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);

        TEST_CHECK(connect(httpSock, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);

        const std::string getReq =
            "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
        send(httpSock, getReq.c_str(), static_cast<int>(getReq.size()), 0);

        std::string httpResponse;
        for (int i = 0; i < 40; ++i) {
            server.pollOnce(2);
            char buf[2048];
            u_long avail = 0;
            ioctlsocket(httpSock, FIONREAD, &avail);
            if (avail > 0) {
                const int n = recv(httpSock, buf, static_cast<int>(sizeof(buf)), 0);
                if (n > 0) {
                    httpResponse.append(buf, static_cast<std::size_t>(n));
                }
            }
            if (httpResponse.find("</html>") != std::string::npos) {
                break;
            }
        }
        closesocket(httpSock);
        TEST_CHECK(httpResponse.find("HTTP/1.1 200 OK") != std::string::npos);
        TEST_CHECK(httpResponse.find("左手で触りたいおじさん") != std::string::npos);
    }

    // 2. Test WebSocket connection, initial snapshot, set_reach_target, pause, step
    {
        SOCKET wsSock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        TEST_CHECK(wsSock != INVALID_SOCKET);

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);

        TEST_CHECK(connect(wsSock, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0);

        const std::string upgradeReq =
            "GET /ws HTTP/1.1\r\n"
            "Host: 127.0.0.1\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n";
        send(wsSock, upgradeReq.c_str(), static_cast<int>(upgradeReq.size()), 0);

        std::vector<std::uint8_t> rxBuffer;
        auto pumpNetwork = [&]() {
            for (int i = 0; i < 30; ++i) {
                server.pollOnce(2);
                u_long avail = 0;
                ioctlsocket(wsSock, FIONREAD, &avail);
                if (avail > 0) {
                    std::uint8_t temp[4096];
                    const int n = recv(wsSock, reinterpret_cast<char*>(temp), static_cast<int>(sizeof(temp)), 0);
                    if (n > 0) {
                        rxBuffer.insert(rxBuffer.end(), temp, temp + n);
                    }
                }
            }
        };

        pumpNetwork();
        TEST_CHECK(server.connectedWebSocketClientCount() == 1);

        const std::string_view rawView(
            reinterpret_cast<const char*>(rxBuffer.data()),
            rxBuffer.size());
        const std::size_t headerEnd = rawView.find("\r\n\r\n");
        TEST_CHECK(headerEnd != std::string_view::npos);
        TEST_CHECK(rawView.substr(0, headerEnd).find("101 Switching Protocols") != std::string_view::npos);

        // Erase HTTP 101 headers; remaining bytes are WebSocket frames
        rxBuffer.erase(
            rxBuffer.begin(),
            rxBuffer.begin() + static_cast<std::ptrdiff_t>(headerEnd + 4U));

        // Decode initial snapshot frame sent upon connection
        const auto initFrame = human_sim::decodeWebSocketFrame(
            rxBuffer.data(),
            rxBuffer.size(),
            false);
        TEST_CHECK(initFrame.frameAvailable);
        rxBuffer.erase(
            rxBuffer.begin(),
            rxBuffer.begin() + static_cast<std::ptrdiff_t>(initFrame.bytesConsumed));

        const auto initJson = human_sim::parseJson(initFrame.payload);
        TEST_CHECK(initJson.success);
        TEST_CHECK(initJson.value.find("type")->asString() == "simulation_snapshot");

        // Send set_reach_target over WebSocket
        const std::uint8_t mask[4] = {0x12U, 0x34U, 0x56U, 0x78U};
        const std::string targetCmd =
            R"({"type":"set_reach_target","requestId":1,"target":{"x":2.0,"y":0.4,"z":1.2}})";
        const auto clientFrame = human_sim::encodeWebSocketClientFrame(
            human_sim::WebSocketOpcode::Text,
            targetCmd,
            mask);
        send(wsSock, reinterpret_cast<const char*>(clientFrame.data()), static_cast<int>(clientFrame.size()), 0);

        pumpNetwork();

        const auto cmdFrame = human_sim::decodeWebSocketFrame(
            rxBuffer.data(),
            rxBuffer.size(),
            false);
        TEST_CHECK(cmdFrame.frameAvailable);
        const auto cmdRespJson = human_sim::parseJson(cmdFrame.payload);
        TEST_CHECK(cmdRespJson.success);
        TEST_CHECK(cmdRespJson.value.find("accepted")->asBool() == true);
        TEST_CHECK(controller.hasTarget());
        TEST_CHECK(std::abs(controller.targetPositionMeters().xMeters - 2.0) < 1e-9);

        closesocket(wsSock);
    }

    server.stop();
}

void testUprightBodyPoseGeometry() {
    const human_sim::ConfigLoadResult loaded =
        human_sim::loadConfigFromFile("config/simulator_config.json");
    TEST_CHECK(loaded.success);

    const human_sim::BodyPose pose = human_sim::buildUprightBodyPose(loaded.config.body);
    TEST_CHECK(pose.segments.size() == 16);

    const char* expectedSegments[] = {
        "Pelvis", "SpineLower", "SpineUpper", "Head",
        "UpperArmLeft", "LowerArmLeft", "HandLeft",
        "UpperArmRight", "LowerArmRight", "HandRight",
        "UpperLegLeft", "LowerLegLeft", "FootLeft",
        "UpperLegRight", "LowerLegRight", "FootRight"};
    for (std::size_t i = 0; i < pose.segments.size() && i < 16; ++i) {
        TEST_CHECK(pose.segments[i].name == expectedSegments[i]);
    }

    // Every point must be finite and no point may be below the floor (Z = 0).
    bool allFiniteAndAboveFloor = true;
    for (const auto& segment : pose.segments) {
        for (const auto* p : {&segment.start, &segment.end}) {
            allFiniteAndAboveFloor = allFiniteAndAboveFloor && std::isfinite(p->x) &&
                                     std::isfinite(p->y) && std::isfinite(p->z) && p->z >= 0.0;
        }
    }
    TEST_CHECK(allFiniteAndAboveFloor);

    // Head top height should be a plausible standing human height (roughly 1.5-1.9 m).
    double headTopZ = 0.0;
    double rightHandTipY = 0.0;
    double leftHandTipY = 0.0;
    for (const auto& segment : pose.segments) {
        if (segment.name == "Head") {
            headTopZ = segment.end.z;
        }
        if (segment.name == "HandRight") {
            rightHandTipY = segment.end.y;
        }
        if (segment.name == "HandLeft") {
            leftHandTipY = segment.end.y;
        }
    }
    TEST_CHECK(headTopZ > 1.5 && headTopZ < 1.9);

    // +Y is the person's right: right hand is on +Y, left on -Y, and they are mirror images.
    TEST_CHECK(rightHandTipY > 0.0);
    TEST_CHECK(leftHandTipY < 0.0);
    TEST_CHECK(std::abs(rightHandTipY + leftHandTipY) < 1e-9);

    // Both feet touch the floor at the ankle-to-foot-bottom level (foot box bottom = Z 0).
    for (const auto& segment : pose.segments) {
        if (segment.name == "FootLeft" || segment.name == "FootRight") {
            TEST_CHECK(std::abs(segment.start.z - loaded.config.body.footHalfThicknessMeters) < 1e-9);
        }
    }
}

void testSnapshotContainsBodyAndSequence() {
    human_sim::Logger logger;
    logger.setConsoleOutputEnabled(false);

    human_sim::SimulatorConfig config{};
    human_sim::SimulationController controller(config, logger);

    const human_sim::JsonValue snapshot = controller.buildSnapshotJsonValue();
    TEST_CHECK(snapshot.find("snapshotSequence") != nullptr);
    TEST_CHECK(snapshot.find("body") != nullptr && snapshot.find("body")->isObject());

    const human_sim::JsonValue* segments = snapshot.find("body")->find("segments");
    TEST_CHECK(segments != nullptr && segments->isArray());
    TEST_CHECK(segments->asArray().size() == 16);

    const human_sim::JsonValue& firstSegment = segments->asArray().front();
    TEST_CHECK(firstSegment.find("start") != nullptr && firstSegment.find("start")->asArray().size() == 3);
    TEST_CHECK(firstSegment.find("end") != nullptr && firstSegment.find("end")->asArray().size() == 3);

    // Snapshot must survive a JSON round trip (what the WebSocket client actually receives).
    const human_sim::JsonParseResult reparsed = human_sim::parseJson(controller.buildSnapshotJsonString());
    TEST_CHECK(reparsed.success);
    TEST_CHECK(reparsed.value.find("body") != nullptr);
}

void testSnapshotCadenceIs30Hz() {
    human_sim::Logger logger;
    logger.setConsoleOutputEnabled(false);

    human_sim::SimulatorConfig config{};
    config.simulation.physicsFrequencyHz = 120.0;
    config.simulation.snapshotFrequencyHz = 30.0;
    human_sim::SimulationController controller(config, logger);

    // Simulate a 60 Hz render loop for 1 second of wall time.
    int snapshotsEmitted = 0;
    for (int frame = 0; frame < 60; ++frame) {
        controller.advanceWallClock(1.0 / 60.0);
        if (controller.consumeSnapshotReady()) {
            ++snapshotsEmitted;
        }
    }
    TEST_CHECK(snapshotsEmitted >= 29 && snapshotsEmitted <= 31);
    TEST_CHECK(controller.snapshotSequence() == static_cast<std::uint64_t>(snapshotsEmitted));

    // Stepping physics must not increase the snapshot rate.
    int extraSnapshots = 0;
    for (int i = 0; i < 120; ++i) {
        controller.advanceWallClock(1.0 / 120.0);
        controller.advanceWallClock(0.0);
        if (controller.consumeSnapshotReady()) {
            ++extraSnapshots;
        }
    }
    TEST_CHECK(extraSnapshots >= 29 && extraSnapshots <= 31);
}

void testInvalidBodyDimensionRejected() {
    const human_sim::ConfigLoadResult result = human_sim::loadConfigFromJsonString(R"({
        "body": { "upperLegLengthMeters": -0.4 }
    })");
    TEST_CHECK(!result.success);

    const human_sim::ConfigLoadResult nanResult = human_sim::loadConfigFromJsonString(R"({
        "body": { "headLengthMeters": 1e400 }
    })");
    TEST_CHECK(!nanResult.success);
}

} // namespace

int main() {
    std::cout << "Running Phase 0 Unit and Integration Tests...\n";

    testJsonParserAndSerializer();
    testConfigLoading();
    testSimulationControllerAndInputValidation();
    testWebSocketProtocol();
    testUprightBodyPoseGeometry();
    testSnapshotContainsBodyAndSequence();
    testSnapshotCadenceIs30Hz();
    testInvalidBodyDimensionRejected();
    testHttpAndWebSocketServerEndToEnd();

    return human_sim::test::finishTestSuite("Phase 0 & Phase 1");
}
