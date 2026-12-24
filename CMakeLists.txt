cmake_minimum_required(VERSION 3.24)

project(vulkan_and_game VERSION 1.1.0 LANGUAGES CXX)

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

set(VERT_SPV "${SHADER_BIN_DIR}/sprite.vert.spv")
set(FRAG_SPV "${SHADER_BIN_DIR}/sprite.frag.spv")
set(PARTICLE_VERT_SPV "${SHADER_BIN_DIR}/particle.vert.spv")
set(PARTICLE_TASK_SPV "${SHADER_BIN_DIR}/particle.task.spv")
set(PARTICLE_MESH_SPV "${SHADER_BIN_DIR}/particle.mesh.spv")
set(PARTICLE_FRAG_SPV "${SHADER_BIN_DIR}/particle.frag.spv")
set(PARTICLE_COMP_SPV "${SHADER_BIN_DIR}/particle.comp.spv")
set(BACKGROUND_VERT_SPV "${SHADER_BIN_DIR}/background.vert.spv")
set(BACKGROUND_FRAG_SPV "${SHADER_BIN_DIR}/background.frag.spv")
set(MLP_COMP_SPV "${SHADER_BIN_DIR}/mlp.comp.spv")
set(ENTITY_UPDATE_COMP_SPV "${SHADER_BIN_DIR}/entity_update.comp.spv")
set(ENTITY_CULL_COMP_SPV "${SHADER_BIN_DIR}/entity_cull.comp.spv")
set(WRITE_TLAS_COMP_SPV "${SHADER_BIN_DIR}/write_tlas_instances.comp.spv")
set(ENTITY_TASK_SPV "${SHADER_BIN_DIR}/entity.task.spv")
set(ENTITY_MESH_SPV "${SHADER_BIN_DIR}/entity.mesh.spv")
set(ENTITY_FRAG_SPV "${SHADER_BIN_DIR}/entity.frag.spv")

add_custom_command(
    OUTPUT "${VERT_SPV}"
    COMMAND "${GLSLC_EXECUTABLE}" -fshader-stage=vert --target-env=vulkan1.3
            "${SHADER_SRC_DIR}/sprite.vert" -o "${VERT_SPV}"
    DEPENDS "${SHADER_SRC_DIR}/sprite.vert"
    COMMENT "Compiling sprite.vert"
    VERBATIM
)
add_custom_command(
    OUTPUT "${FRAG_SPV}"
    COMMAND "${GLSLC_EXECUTABLE}" -fshader-stage=frag --target-env=vulkan1.3
            "${SHADER_SRC_DIR}/sprite.frag" -o "${FRAG_SPV}"
    DEPENDS "${SHADER_SRC_DIR}/sprite.frag"
    COMMENT "Compiling sprite.frag"
    VERBATIM
)
add_custom_command(
    OUTPUT "${PARTICLE_VERT_SPV}"
    COMMAND "${GLSLC_EXECUTABLE}" -fshader-stage=vert --target-env=vulkan1.3
            "${SHADER_SRC_DIR}/particle.vert" -o "${PARTICLE_VERT_SPV}"
    DEPENDS "${SHADER_SRC_DIR}/particle.vert"
    COMMENT "Compiling particle.vert"
    VERBATIM
)
# Task/mesh shaders target Vulkan 1.2 (SPIR-V 1.5): glslc emits OpExecutionMode
# LocalSize for them, whereas --target-env=vulkan1.3 emits SPIR-V 1.6 LocalSizeId
# which would additionally require the maintenance4 feature.
add_custom_command(
    OUTPUT "${PARTICLE_TASK_SPV}"
    COMMAND "${GLSLC_EXECUTABLE}" -fshader-stage=task --target-env=vulkan1.2
            "${SHADER_SRC_DIR}/particle.task" -o "${PARTICLE_TASK_SPV}"
    DEPENDS "${SHADER_SRC_DIR}/particle.task"
    COMMENT "Compiling particle.task"
    VERBATIM
)
add_custom_command(
    OUTPUT "${PARTICLE_MESH_SPV}"
    COMMAND "${GLSLC_EXECUTABLE}" -fshader-stage=mesh --target-env=vulkan1.2
            "${SHADER_SRC_DIR}/particle.mesh" -o "${PARTICLE_MESH_SPV}"
    DEPENDS "${SHADER_SRC_DIR}/particle.mesh"
    COMMENT "Compiling particle.mesh"
    VERBATIM
)
add_custom_command(
    OUTPUT "${PARTICLE_FRAG_SPV}"
    COMMAND "${GLSLC_EXECUTABLE}" -fshader-stage=frag --target-env=vulkan1.3
            "${SHADER_SRC_DIR}/particle.frag" -o "${PARTICLE_FRAG_SPV}"
    DEPENDS "${SHADER_SRC_DIR}/particle.frag"
    COMMENT "Compiling particle.frag"
    VERBATIM
)
add_custom_command(
    OUTPUT "${PARTICLE_COMP_SPV}"
    COMMAND "${GLSLC_EXECUTABLE}" -fshader-stage=comp --target-env=vulkan1.3
            "${SHADER_SRC_DIR}/particle.comp" -o "${PARTICLE_COMP_SPV}"
    DEPENDS "${SHADER_SRC_DIR}/particle.comp"
    COMMENT "Compiling particle.comp"
    VERBATIM
)
add_custom_command(
    OUTPUT "${BACKGROUND_VERT_SPV}"
    COMMAND "${GLSLC_EXECUTABLE}" -fshader-stage=vert --target-env=vulkan1.3
            "${SHADER_SRC_DIR}/background.vert" -o "${BACKGROUND_VERT_SPV}"
    DEPENDS "${SHADER_SRC_DIR}/background.vert"
    COMMENT "Compiling background.vert"
    VERBATIM
)
add_custom_command(
    OUTPUT "${BACKGROUND_FRAG_SPV}"
    COMMAND "${GLSLC_EXECUTABLE}" -fshader-stage=frag --target-env=vulkan1.3
            "${SHADER_SRC_DIR}/background.frag" -o "${BACKGROUND_FRAG_SPV}"
    DEPENDS "${SHADER_SRC_DIR}/background.frag"
    COMMENT "Compiling background.frag"
    VERBATIM
)
add_custom_command(
    OUTPUT "${MLP_COMP_SPV}"
    COMMAND "${GLSLC_EXECUTABLE}" -fshader-stage=comp --target-env=vulkan1.3
            "${SHADER_SRC_DIR}/mlp.comp" -o "${MLP_COMP_SPV}"
    DEPENDS "${SHADER_SRC_DIR}/mlp.comp"
    COMMENT "Compiling mlp.comp"
    VERBATIM
)
add_custom_command(
    OUTPUT "${ENTITY_UPDATE_COMP_SPV}"
    COMMAND "${GLSLC_EXECUTABLE}" -fshader-stage=comp --target-env=vulkan1.3
            "${SHADER_SRC_DIR}/entity_update.comp" -o "${ENTITY_UPDATE_COMP_SPV}"
    DEPENDS "${SHADER_SRC_DIR}/entity_update.comp"
    COMMENT "Compiling entity_update.comp"
    VERBATIM
)
add_custom_command(
    OUTPUT "${ENTITY_CULL_COMP_SPV}"
    COMMAND "${GLSLC_EXECUTABLE}" -fshader-stage=comp --target-env=vulkan1.3
            "${SHADER_SRC_DIR}/entity_cull.comp" -o "${ENTITY_CULL_COMP_SPV}"
    DEPENDS "${SHADER_SRC_DIR}/entity_cull.comp"
    COMMENT "Compiling entity_cull.comp"
    VERBATIM
)
add_custom_command(
    OUTPUT "${WRITE_TLAS_COMP_SPV}"
    COMMAND "${GLSLC_EXECUTABLE}" -fshader-stage=comp --target-env=vulkan1.3
            "${SHADER_SRC_DIR}/write_tlas_instances.comp" -o "${WRITE_TLAS_COMP_SPV}"
    DEPENDS "${SHADER_SRC_DIR}/write_tlas_instances.comp"
    COMMENT "Compiling write_tlas_instances.comp"
    VERBATIM
)
# Task/mesh shaders target Vulkan 1.2 (SPIR-V 1.5): same LocalSize reason as
# particle.task / particle.mesh above.
add_custom_command(
    OUTPUT "${ENTITY_TASK_SPV}"
    COMMAND "${GLSLC_EXECUTABLE}" -fshader-stage=task --target-env=vulkan1.2
            "${SHADER_SRC_DIR}/entity.task" -o "${ENTITY_TASK_SPV}"
    DEPENDS "${SHADER_SRC_DIR}/entity.task"
    COMMENT "Compiling entity.task"
    VERBATIM
)
add_custom_command(
    OUTPUT "${ENTITY_MESH_SPV}"
    COMMAND "${GLSLC_EXECUTABLE}" -fshader-stage=mesh --target-env=vulkan1.2
            "${SHADER_SRC_DIR}/entity.mesh" -o "${ENTITY_MESH_SPV}"
    DEPENDS "${SHADER_SRC_DIR}/entity.mesh"
    COMMENT "Compiling entity.mesh"
    VERBATIM
)
# entity.frag uses discard: target Vulkan 1.2 (SPIR-V 1.5) so it does not require
# VkPhysicalDeviceVulkan13Features::shaderDemoteToHelperInvocation (same as particle.frag).
add_custom_command(
    OUTPUT "${ENTITY_FRAG_SPV}"
    COMMAND "${GLSLC_EXECUTABLE}" -fshader-stage=frag --target-env=vulkan1.2
            "${SHADER_SRC_DIR}/entity.frag" -o "${ENTITY_FRAG_SPV}"
    DEPENDS "${SHADER_SRC_DIR}/entity.frag"
    COMMENT "Compiling entity.frag"
    VERBATIM
)
add_custom_target(shaders ALL DEPENDS
    "${VERT_SPV}" "${FRAG_SPV}"
    "${PARTICLE_VERT_SPV}" "${PARTICLE_TASK_SPV}" "${PARTICLE_MESH_SPV}"
    "${PARTICLE_FRAG_SPV}" "${PARTICLE_COMP_SPV}"
    "${BACKGROUND_VERT_SPV}" "${BACKGROUND_FRAG_SPV}" "${MLP_COMP_SPV}"
    "${ENTITY_UPDATE_COMP_SPV}" "${ENTITY_CULL_COMP_SPV}" "${WRITE_TLAS_COMP_SPV}"
    "${ENTITY_TASK_SPV}" "${ENTITY_MESH_SPV}" "${ENTITY_FRAG_SPV}")

# --- Executable -------------------------------------------------------------
add_executable(vulkan_and_game
    src/main.cpp
    src/game.cpp
    src/audio.cpp
    src/stb_image_impl.cpp
)
add_dependencies(vulkan_and_game shaders)

target_include_directories(vulkan_and_game PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/third_party" "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(vulkan_and_game PRIVATE Vulkan::Vulkan glfw)

if(MSVC)
    target_compile_options(vulkan_and_game PRIVATE /W4 /permissive-)
    target_compile_definitions(vulkan_and_game PRIVATE _CRT_SECURE_NO_WARNINGS)
    set_source_files_properties(src/stb_image_impl.cpp PROPERTIES COMPILE_OPTIONS "/w")
else()
    target_compile_options(vulkan_and_game PRIVATE -Wall -Wextra)
    set_source_files_properties(src/stb_image_impl.cpp PROPERTIES COMPILE_OPTIONS "-w")
endif()

# Keep the SPIR-V files and textures next to the executable:
#   <exe_dir>/shaders/*.spv
#   <exe_dir>/textures/sprite.png
add_custom_command(
    TARGET vulkan_and_game POST_BUILD
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
            "${SHADER_BIN_DIR}" "$<TARGET_FILE_DIR:vulkan_and_game>/shaders"
    COMMAND "${CMAKE_COMMAND}" -E copy_directory
            "${CMAKE_CURRENT_SOURCE_DIR}/textures" "$<TARGET_FILE_DIR:vulkan_and_game>/textures"
    COMMENT "Copying SPIR-V shaders and textures next to the executable"
)

# --- Optional pure-C++ game logic regression tests (Step 16b) ----------------
# OFF by default: build.bat / the normal build stays exactly the same.
# See tests/README.md.
option(BUILD_GAME_LOGIC_TEST "Build tests/game_logic_test.cpp (pure C++ game logic, no Vulkan)" OFF)
if(BUILD_GAME_LOGIC_TEST)
    add_executable(game_logic_test
        tests/game_logic_test.cpp
        src/game.cpp
    )
    target_include_directories(game_logic_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
    if(MSVC)
        target_compile_options(game_logic_test PRIVATE /W4 /permissive-)
    else()
        target_compile_options(game_logic_test PRIVATE -Wall -Wextra)
    endif()
endif()
