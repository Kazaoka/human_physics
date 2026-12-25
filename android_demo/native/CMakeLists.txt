cmake_minimum_required(VERSION 3.22.1)
project(human_physics_demo LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Find glslc bundled in Android NDK shader-tools
find_program(GLSLC_EXECUTABLE
    NAMES glslc glslc.exe
    HINTS
        "${ANDROID_NDK}/shader-tools/windows-x86_64"
        "${ANDROID_NDK}/shader-tools/linux-x86_64"
        "${ANDROID_NDK}/shader-tools/darwin-x86_64"
        "$ENV{VULKAN_SDK}/Bin"
)
if(NOT GLSLC_EXECUTABLE)
    message(FATAL_ERROR "glslc not found in Android NDK shader-tools!")
endif()

set(SHADER_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(SHADER_OUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../app/src/main/assets/shaders")
file(MAKE_DIRECTORY "${SHADER_OUT_DIR}")

set(SHADER_FILES
    "${SHADER_SRC_DIR}/shadow.vert"
    "${SHADER_SRC_DIR}/shadow_skin.vert"
    "${SHADER_SRC_DIR}/pbr_xray.vert"
    "${SHADER_SRC_DIR}/pbr_xray.frag"
    "${SHADER_SRC_DIR}/pbr_skin.vert"
    "${SHADER_SRC_DIR}/pbr_skin.frag"
    "${SHADER_SRC_DIR}/line.vert"
    "${SHADER_SRC_DIR}/line.frag"
    "${SHADER_SRC_DIR}/particle.comp"
    "${SHADER_SRC_DIR}/particle.vert"
    "${SHADER_SRC_DIR}/particle.frag"
    "${SHADER_SRC_DIR}/post_bright.frag"
    "${SHADER_SRC_DIR}/post_blur.frag"
    "${SHADER_SRC_DIR}/post_composite.frag"
    "${SHADER_SRC_DIR}/fullscreen.vert"
    "${SHADER_SRC_DIR}/overlay_ui.vert"
    "${SHADER_SRC_DIR}/overlay_ui.frag"
)

set(SPV_OUTPUTS "")
foreach(SHADER ${SHADER_FILES})
    get_filename_component(SHADER_NAME "${SHADER}" NAME)
    set(SPV_OUT "${SHADER_OUT_DIR}/${SHADER_NAME}.spv")
    add_custom_command(
        OUTPUT "${SPV_OUT}"
        COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.1 -O "${SHADER}" -o "${SPV_OUT}"
        DEPENDS "${SHADER}"
        COMMENT "Compiling SPIR-V: ${SHADER_NAME}"
        VERBATIM
    )
    list(APPEND SPV_OUTPUTS "${SPV_OUT}")
endforeach()

add_custom_target(compile_shaders ALL DEPENDS ${SPV_OUTPUTS})

# android_native_app_glue
set(NATIVE_APP_GLUE_DIR "${ANDROID_NDK}/sources/android/native_app_glue")
add_library(native_app_glue STATIC "${NATIVE_APP_GLUE_DIR}/android_native_app_glue.c")
target_include_directories(native_app_glue PUBLIC "${NATIVE_APP_GLUE_DIR}")

# Imported MuJoCo 4.1.0 engine built for Android ARM64-v8a (Apache-2.0 License)
add_library(mujoco SHARED IMPORTED)
set_target_properties(mujoco PROPERTIES
    IMPORTED_LOCATION "${CMAKE_CURRENT_SOURCE_DIR}/../build_mujoco_arm64/lib/libmujoco.so"
)

add_library(human_physics_demo SHARED
    src/main.cpp
    src/physics/MlpPolicy.cpp
    src/physics/MuJoCoSimulationCore.cpp
    src/platform/InputHandler.cpp
    src/platform/SensorHandler.cpp
    src/gfx/VulkanContext.cpp
    src/gfx/ParticleSystem.cpp
    src/gfx/OverlayUI.cpp
    src/gfx/SkinnedHumanMesh.cpp
    src/gfx/VulkanRenderer.cpp
)

add_dependencies(human_physics_demo compile_shaders)

target_include_directories(human_physics_demo PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/../third_party/mujoco/include"
    "${NATIVE_APP_GLUE_DIR}"
)

target_compile_definitions(human_physics_demo PRIVATE
    VK_USE_PLATFORM_ANDROID_KHR
    NOMINMAX
)

target_compile_options(human_physics_demo PRIVATE
    $<$<CONFIG:Release>:-O3 -flto=thin -fno-math-errno -ffp-contract=fast -fvisibility=hidden>
)

# Force export ANativeActivity_onCreate
set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -u ANativeActivity_onCreate")
set(CMAKE_SHARED_LINKER_FLAGS_RELEASE "${CMAKE_SHARED_LINKER_FLAGS_RELEASE} -flto=thin -O3")

find_library(LOG_LIB log)
find_library(ANDROID_LIB android)
find_library(VULKAN_LIB vulkan)

target_link_libraries(human_physics_demo PRIVATE
    native_app_glue
    mujoco
    ${VULKAN_LIB}
    ${ANDROID_LIB}
    ${LOG_LIB}
)
