cmake_minimum_required(VERSION 3.22)
project(physhuman_pc LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(ANDROID_SRC "${REPO_ROOT}/android_demo/native/src")
set(DEFAULT_ASSETS_DIR "${REPO_ROOT}/android_demo/app/src/main/assets")

set(MUJOCO_ROOT "${REPO_ROOT}/baseball_physics_sim/.venv/Lib/site-packages/mujoco" CACHE PATH "Path to Win64 MuJoCo 4.1.0 directory")
set(MUJOCO_INCLUDE_DIR "${MUJOCO_ROOT}/include" CACHE PATH "Path to MuJoCo include directory")
set(MUJOCO_DLL "${MUJOCO_ROOT}/mujoco.dll" CACHE FILEPATH "Path to MuJoCo DLL")

if(NOT EXISTS "${MUJOCO_INCLUDE_DIR}/mujoco/mujoco.h")
    message(FATAL_ERROR "mujoco/mujoco.h not found at ${MUJOCO_INCLUDE_DIR}")
endif()
if(NOT EXISTS "${MUJOCO_DLL}")
    message(FATAL_ERROR "mujoco.dll not found at ${MUJOCO_DLL}")
endif()

find_package(Python3 COMPONENTS Interpreter REQUIRED)

set(MUJOCO_DEF "${CMAKE_CURRENT_BINARY_DIR}/mujoco.def")
set(MUJOCO_LIB "${CMAKE_CURRENT_BINARY_DIR}/mujoco.lib")

# Generate x64 import library directly from MuJoCo 4.1.0 mujoco.dll using MSVC tools
add_custom_command(
    OUTPUT "${MUJOCO_LIB}" "${MUJOCO_DEF}"
    COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_mujoco_lib.py"
            --dll "${MUJOCO_DLL}"
            --out-def "${MUJOCO_DEF}"
            --out-lib "${MUJOCO_LIB}"
    DEPENDS "${MUJOCO_DLL}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_mujoco_lib.py"
    COMMENT "Generating import library mujoco.lib from MuJoCo 4.1.0 DLL"
    VERBATIM
)
add_custom_target(mujoco_import_lib DEPENDS "${MUJOCO_LIB}")

add_library(mujoco_win SHARED IMPORTED)
set_target_properties(mujoco_win PROPERTIES
    IMPORTED_IMPLIB "${MUJOCO_LIB}"
    IMPORTED_LOCATION "${MUJOCO_DLL}"
)
add_dependencies(mujoco_win mujoco_import_lib)

add_executable(physhuman_pc WIN32
    src/main.cpp
    src/WsServer.cpp
    "${ANDROID_SRC}/physics/MlpPolicy.cpp"
    "${ANDROID_SRC}/physics/MuJoCoSimulationCore.cpp"
)
add_dependencies(physhuman_pc mujoco_import_lib)

target_include_directories(physhuman_pc PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${ANDROID_SRC}"
    "${MUJOCO_INCLUDE_DIR}"
)

target_compile_definitions(physhuman_pc PRIVATE
    WIN32_LEAN_AND_MEAN
    NOMINMAX
    _CRT_SECURE_NO_WARNINGS
    PHYSHUMAN_VERSION=\"2.14.0\"
)

if(MSVC)
    target_compile_options(physhuman_pc PRIVATE
        /W3 /utf-8 /EHsc
        $<$<CONFIG:Release>:/O2 /arch:AVX2 /DNDEBUG>
    )
    target_link_options(physhuman_pc PRIVATE
        /SUBSYSTEM:WINDOWS /ENTRY:mainCRTStartup
    )
endif()

target_link_libraries(physhuman_pc PRIVATE
    "${MUJOCO_LIB}"
    ws2_32
    shell32
)

# Keep runtime DLL and license notice beside executable
add_custom_command(TARGET physhuman_pc POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${MUJOCO_DLL}" "$<TARGET_FILE_DIR:physhuman_pc>/mujoco.dll"
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "${DEFAULT_ASSETS_DIR}/THIRD_PARTY_NOTICES.txt" "$<TARGET_FILE_DIR:physhuman_pc>/THIRD_PARTY_NOTICES.txt"
    COMMENT "Copying mujoco.dll and THIRD_PARTY_NOTICES.txt next to physhuman_pc.exe"
)
