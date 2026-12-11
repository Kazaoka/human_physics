cmake_minimum_required(VERSION 3.16)
project(baseball_physics_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(BASEBALL_SIM_USE_MUJOCO "Link against libmujoco for full physics stepping" OFF)

add_executable(sim_manager_demo sim_manager.cpp)
target_include_directories(sim_manager_demo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

if(MSVC)
    target_compile_options(sim_manager_demo PRIVATE /O2 /W4)
else()
    target_compile_options(sim_manager_demo PRIVATE -O3 -Wall -Wextra -pthread)
    target_link_libraries(sim_manager_demo PRIVATE pthread)
endif()

if(BASEBALL_SIM_USE_MUJOCO)
    find_package(mujoco REQUIRED)
    target_compile_definitions(sim_manager_demo PRIVATE BASEBALL_SIM_USE_MUJOCO=1)
    target_link_libraries(sim_manager_demo PRIVATE mujoco::mujoco)
endif()
