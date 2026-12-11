cmake_minimum_required(VERSION 3.20)

file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/VERSION" HPS_VERSION_FROM_FILE LIMIT_COUNT 1)
string(STRIP "${HPS_VERSION_FROM_FILE}" HPS_VERSION)
project(human_physics_simulator VERSION ${HPS_VERSION} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    # Static CRT so the executable runs on PCs without the VC++ redistributable.
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    add_compile_options(/W4 /permissive- /utf-8 /EHsc)
    add_compile_definitions(
        WIN32_LEAN_AND_MEAN
        NOMINMAX
        _CRT_SECURE_NO_WARNINGS
    )
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

add_library(human_physics_core STATIC
    src/core/logger.cpp
    src/core/json.cpp
    src/core/config.cpp
    src/physics/rigid_body.cpp
    src/physics/floor_contact.cpp
    src/physics/revolute_joint.cpp
    src/physics/balance_metrics.cpp
    src/physics/world_contact.cpp
    src/physics/multi_limb_balance.cpp
    src/sim/body_model.cpp
    src/sim/drop_test.cpp
    src/sim/pendulum_test.cpp
    src/sim/single_leg_test.cpp
    src/sim/lower_body_test.cpp
    src/sim/full_body_stand.cpp
    src/sim/dog_quadruped.cpp
    src/sim/simulation_controller.cpp
    src/agent/task_goal.cpp
    src/agent/perception_world_model.cpp
    src/agent/strategy_planner.cpp
    src/agent/human_profile.cpp
    src/net/websocket_protocol.cpp
    src/net/http_ws_server.cpp
)

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/src/core/app_version.hpp.in
    ${CMAKE_BINARY_DIR}/generated/core/app_version.hpp
    @ONLY
)

target_include_directories(human_physics_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_BINARY_DIR}/generated
)

if(WIN32)
    target_link_libraries(human_physics_core PUBLIC ws2_32)
endif()

add_executable(human_physics_server
    src/main.cpp
)

target_link_libraries(human_physics_server PRIVATE human_physics_core)
if(WIN32)
    set(APP_ICON_FILE "${CMAKE_CURRENT_SOURCE_DIR}/resources/app.ico")
    configure_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/resources/app.rc.in
        ${CMAKE_BINARY_DIR}/generated/resources/app.rc
        @ONLY
    )
    target_sources(human_physics_server PRIVATE ${CMAKE_BINARY_DIR}/generated/resources/app.rc)
    target_link_libraries(human_physics_server PRIVATE shell32)
endif()

enable_testing()

add_executable(human_physics_tests
    tests/test_main.cpp
)

target_link_libraries(human_physics_tests PRIVATE human_physics_core)

add_test(
    NAME Phase0UnitAndIntegrationTests
    COMMAND human_physics_tests
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_executable(human_physics_math_tests
    tests/test_math.cpp
)

target_link_libraries(human_physics_math_tests PRIVATE human_physics_core)

add_test(
    NAME Phase2AMathUnitTests
    COMMAND human_physics_math_tests
)

add_executable(human_physics_physics_tests
    tests/test_physics.cpp
)

target_link_libraries(human_physics_physics_tests PRIVATE human_physics_core)

add_test(
    NAME Phase2BRigidBodyDropTests
    COMMAND human_physics_physics_tests
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)
