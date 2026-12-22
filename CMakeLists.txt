cmake_minimum_required(VERSION 3.24)

project(vulkan_and_game VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
endif()

# --- Dependencies -----------------------------------------------------------
find_package(Vulkan REQUIRED)
find_package(glfw3 CONFIG REQUIRED)

message(STATUS "Vulkan include dir : ${Vulkan_INCLUDE_DIR}")
message(STATUS "Vulkan library     : ${Vulkan_LIBRARY}")
message(STATUS "GLFW target        : glfw")

# --- Shader compiler --------------------------------------------------------
find_program(GLSLC_EXECUTABLE
    NAMES glslc
    HINTS ENV VULKAN_SDK
    PATH_SUFFIXES Bin bin
)
if(NOT GLSLC_EXECUTABLE)
    message(FATAL_ERROR "glslc not found. Install the Vulkan SDK or MSYS2 package shaderc.")
endif()
message(STATUS "glslc              : ${GLSLC_EXECUTABLE}")

set(SHADER_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(SHADER_BIN_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${SHADER_BIN_DIR}")

set(VERT_SPV "${SHADER_BIN_DIR}/triangle.vert.spv")
set(FRAG_SPV "${SHADER_BIN_DIR}/triangle.frag.spv")

add_custom_command(
    OUTPUT "${VERT_SPV}"
    COMMAND "${GLSLC_EXECUTABLE}" -fshader-stage=vert --target-env=vulkan1.3
            "${SHADER_SRC_DIR}/triangle.vert" -o "${VERT_SPV}"
    DEPENDS "${SHADER_SRC_DIR}/triangle.vert"
    COMMENT "Compiling triangle.vert"
    VERBATIM
)
add_custom_command(
    OUTPUT "${FRAG_SPV}"
    COMMAND "${GLSLC_EXECUTABLE}" -fshader-stage=frag --target-env=vulkan1.3
            "${SHADER_SRC_DIR}/triangle.frag" -o "${FRAG_SPV}"
    DEPENDS "${SHADER_SRC_DIR}/triangle.frag"
    COMMENT "Compiling triangle.frag"
    VERBATIM
)
add_custom_target(shaders ALL DEPENDS "${VERT_SPV}" "${FRAG_SPV}")

# --- Executable -------------------------------------------------------------
add_executable(vulkan_and_game src/main.cpp)
add_dependencies(vulkan_and_game shaders)

target_link_libraries(vulkan_and_game PRIVATE Vulkan::Vulkan glfw)

if(MSVC)
    target_compile_options(vulkan_and_game PRIVATE /W4 /permissive-)
else()
    target_compile_options(vulkan_and_game PRIVATE -Wall -Wextra)
endif()

# Keep the SPIR-V files next to the executable, in <exe_dir>/shaders.
add_custom_command(
    TARGET vulkan_and_game POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
            "${SHADER_BIN_DIR}" "$<TARGET_FILE_DIR:vulkan_and_game>/shaders"
    COMMENT "Copying SPIR-V shaders next to the executable"
)
