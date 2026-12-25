// Vulkan sprite on Windows (GLFW + validation layers).
//
// Base 10-step plan:
//   1. environment / vulkaninfo      -> see README.md
//   2. instance + instance layers    -> createInstance()
//   3. physical device selection     -> pickPhysicalDevice()
//   4. logical device + queue        -> createLogicalDevice()
//   5. GLFW window + surface         -> initWindow(), createSurface()
//   6. swapchain                     -> createSwapchain()
//   7. render pass + framebuffers    -> createRenderPass(), createFramebuffers()
//   8. shaders + pipeline            -> createGraphicsPipeline()
//   9. command buffers + draw loop   -> recordCommandBuffer(), render()
//  10. synchronization              -> createSyncObjects(), render()
//
// Extensions:
//   * vertex buffer + index buffer   -> createVertexBuffer(), createIndexBuffer()
//   * uniform buffer + descriptor set-> createUniformBuffers(), createDescriptorSetLayout(),
//                                       createDescriptorPool(), createDescriptorSets()
//   * texture + sampler              -> createTextures(), loadTexture(), createTextureSampler()
//   * input + game loop with dt      -> mainLoop(), updateGame(dt), render()
//                                       WASD / arrow keys, Esc to quit
//   * multiple sprites + camera      -> CameraUBO (viewProj, 1/frame), PushConstants
//                                       (model per sprite), Entity array,
//                                       draw loop in recordCommandBuffer()
//   * AABB collision + enemy FSM     -> src/game.h + src/game.cpp (pure C++, no Vulkan):
//                                       Idle/Patrol/Chase/Attack, tint via push constants
//   * bindless textures              -> descriptor indexing (runtime sampler2D[] array,
//                                       PARTIALLY_BOUND_BIT), textureIndex in push constants
//   * compute particles              -> particle.comp writes a runtime-sized particle SSBO
//                                       (--particle-count, default 16384; binding 2);
//                                       barrier COMPUTE->VERTEX; particle.vert reads it
//                                       via gl_InstanceIndex (instanced quad draw), GPU
//                                       timestamps measure the dispatch time per frame
//   * ray tracing (ray query)        -> VK_KHR_ray_query: inline ray query in fragment shaders;
//                                       BLAS = unit box (sprite quad extruded above/below the
//                                       floor), TLAS = 6 + K instances in 2 slots written on
//                                       the GPU; binding 3 = TLAS; shadows (N jittered rays
//                                       over the light disk) + --reflections (planar floor
//                                       reflection rays shaded through the bindless textures)
//   * enemy MLP (compute shader)     -> mlp.comp: 8 -> 24 -> 16 -> 4 MLP (ReLU + softmax) in
//                                       a Vulkan compute shader, one invocation per enemy;
//                                       weights fixed in C++ -> SSBO; launched ~10 Hz, async
//                                       fence + staging readback; argmax drives enemy state,
//                                       C++ FSM stays as reference + fallback (--fsm)
//   * mesh + task shader particles   -> VK_EXT_mesh_shader: particle.task emits 256 mesh
//                                       workgroups, particle.mesh expands 64 particles per
//                                       workgroup from the SSBO into quads (4 vertices +
//                                       2 triangles each), particle.frag + additive blend
//                                       unchanged; vkCmdDrawMeshTasksEXT replaces the
//                                       instanced particle.vert draw (--legacy-particles keeps
//                                       the old pipeline as A/B fallback)
//   * multi-thread command recording -> 2 worker threads with their own command pools record
//                                       secondary command buffers (background + sprite range
//                                       on worker 0, sprite range + particle mesh draw on
//                                       worker 1) while main records compute + TLAS in the
//                                       primary buffer; primary executes the secondaries
//                                       (plus the Step 17 UI text secondary) in the render
//                                       pass, one submit on the graphics queue
//   * GPU-driven entities            -> runtime K decorative entities (--entity-count,
//                                       default 4096): compute entity_update (SSBO
//                                       simulation + bounce) -> entity_cull (screen bounds,
//                                       atomic visible list + indirect args) -> task/mesh
//                                       shader indirect draw (64 entities/workgroup,
//                                       bindless texture + hue tint)
//   * GPU-written TLAS instances     -> write_tlas_instances.comp writes all 6 + K
//                                       VkAccelerationStructureInstanceKHR (6 CPU
//                                       gameplay + K decorative) into a device-local SSBO
//                                       that is also a TLAS build input (BUILD on first
//                                       slot use / forced rebuild / instance count change,
//                                       UPDATE otherwise); ray queries traverse all 6 + K
//   * Step 17 UI text                -> bitmap font atlas (textures/font_atlas.png,
//                                       slot 4, 16x6 cells of 32x32, ASCII 0x20..0x7F) drawn
//                                       with the sprite pipeline via a 112-byte push constant
//                                       (added uiFlags + uvRect) into a main-thread secondary
//                                       executed after both workers: HP, TIME, YOU WIN/LOSE
//                                       and the controls hint

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>
#include <windows.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "stb_image.h"
#include "audio.h"
#include "game.h"
#include "sub_allocator.h"  // Step 13a

namespace {

// Step 13a: define missing Vulkan function pointer type for memory budget.
using PFN_vkGetPhysicalDeviceMemoryBudgetPropertiesEXT = void (VKAPI_PTR *)(
    VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2*);

// Step 13a: global sub-allocator (avoids VulkanApp member changes).
static step13::SubAllocator* g_subAlloc = nullptr;
static bool g_memBudgetAvailable = false;

using game::AABB;
using game::distance;
using game::Entity;
using game::EnemyState;
using game::EntityKind;
using game::enemyStateName;
using game::fsmNextState;
using game::keepInsideView;
using game::makeAABB;
using game::overlaps;
using game::setEnemyState;
using game::updateEnemy;
using game::updateEnemyBehavior;
using game::Vec2;
using game::ViewBounds;

constexpr uint32_t kWidth = 1280;
constexpr uint32_t kHeight = 720;
constexpr int kMaxFramesInFlight = 2;
constexpr float kPi = 3.14159265358979323846f;

// Bindless textures: the descriptor array has kMaxTextures slots (MAX_TEXTURES in
// the shader), only kTextureCount of them are bound; the rest stay unbound thanks
// to VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT.
constexpr uint32_t kMaxTextures = 8;

// Fixed texture slots (order matches kTextureFiles).
constexpr uint32_t kTexturePlayer = 0;
constexpr uint32_t kTextureEnemyIdle = 1;   // Idle + Patrol
constexpr uint32_t kTextureEnemyChase = 2;  // Chase + Attack
constexpr uint32_t kTextureObstacle = 3;
constexpr uint32_t kSpriteTextureCount = 4; // slots 0..3: decorative entity textures
constexpr uint32_t kTextureFont = 4;        // Step 17: UI bitmap font atlas
constexpr uint32_t kTextureCount = 5;
static_assert(kTextureFont == kSpriteTextureCount,
              "font atlas must be the next slot after the sprite textures");
static_assert(kTextureCount <= kMaxTextures, "Texture count must fit MAX_TEXTURES slots");

// Step 17: bitmap font atlas (textures/font_atlas.png, generated by
// tools/generate_font.py; metadata in tools/font_atlas.json). 16 x 6 cells of
// 32 x 32 px, ASCII 0x20..0x7F, white glyphs on a transparent background.
// Glyphs are centred horizontally and share one vertical anchor (Pillow "mm"),
// so the monospace horizontal advance is the only spacing metric needed:
// advance = kFontAdvanceRatio * on-screen cell height.
constexpr uint32_t kFontColumns = 16;
constexpr uint32_t kFontRows = 6;
constexpr uint32_t kFontCellPx = 32;         // atlas pixels per cell (square)
constexpr uint32_t kFontFirstChar = 0x20;
constexpr uint32_t kFontLastChar = 0x7F;
constexpr uint32_t kFontGlyphCount = kFontColumns * kFontRows;
static_assert(kFontGlyphCount == kFontLastChar - kFontFirstChar + 1,
              "font atlas grid must cover exactly ASCII 0x20..0x7F");
// tools/font_atlas.json: consolab.ttf 26 px, advance_px = 14.0, cell_px = 32.
constexpr float kFontAdvanceRatio = 14.0f / static_cast<float>(kFontCellPx);

constexpr const char* kTextureFiles[kTextureCount] = {
    "textures/player.png",
    "textures/enemy_idle.png",
    "textures/enemy_chase.png",
    "textures/obstacle.png",
    "textures/font_atlas.png",
};

// Compute particles (step 5): one SSBO shared by particle.comp (write) and
// particle.vert / particle.mesh (read). Runtime count (--particle-count, default
// 16384; 32 bytes each = 512 KiB at the default).
constexpr uint32_t kDefaultParticleCount = 16384;
constexpr uint32_t kMaxSupportedParticleCount = 1048576;
constexpr uint32_t kParticleWorkgroupSize = 256;

// Step 8 (VK_EXT_mesh_shader): mesh shader particle budget. One invocation emits
// one particle quad (4 vertices, 2 triangles); 64 invocations -> 256 vertices and
// 128 triangles per workgroup (RX 7600 limits: 256 mesh output vertices and 256
// mesh output primitives). The task shader launches ceil(particleCount / 64) mesh
// workgroups from a single task workgroup.
constexpr uint32_t kParticleMeshInvocations = 64;
static_assert(kParticleMeshInvocations * 4 <= 256 &&
                  kParticleMeshInvocations * 2 <= 256,
              "64 particles/workgroup must fit 256 mesh output vertices and 256 primitives");

// Step 8 (multi-thread recording): 2 worker threads own one command pool each
// and record one secondary command buffer per worker and frame in flight.
constexpr uint32_t kRecordingWorkerCount = 2;
constexpr size_t kRecordingEntitySplit = 3;  // worker 0: entities[0..2], worker 1: [3..5]
static_assert(kRecordingWorkerCount == 2, "entity split assumes exactly two workers");
static_assert(kRecordingEntitySplit * 2 == 6, "expected 6 entities (1 player + 4 enemies + 1 object)");
constexpr uint32_t kMaxAttackSources = 4;  // the 4 FSM enemies (entities_[1..4])

// Step 9 (Hướng B - GPU-driven entities): decorative sprites simulated, culled
// and drawn entirely on the GPU. Runtime count (--entity-count, default 4096;
// 16384 and 65536 supported). One batch = 64 entities = 1 task workgroup -> 1
// mesh workgroup of 64 invocations (4 vertices + 2 triangles each).
constexpr uint32_t kDefaultEntityCount = 4096;
constexpr uint32_t kMaxSupportedEntityCount = 262144;
constexpr uint32_t kDecorativeBatchSize = 64;
constexpr uint32_t kEntityUpdateWorkgroupSize = 64;
constexpr uint32_t kEntityCullWorkgroupSize = 256;  // 1 workgroup loops over all entities
constexpr uint32_t kTlasWriteWorkgroupSize = 64;
constexpr uint32_t kEntityFlagTinted = 1u << 0;     // random hue tint in entity.mesh
constexpr VkDeviceSize kEntityIndirectArgsOffset = 0;  // VkDrawMeshTasksIndirectCommandEXT at args[0..11]

// Step 11: RT sampling defaults / flags.
constexpr uint32_t kDefaultRtSamples = 4;       // 1 (A/B baseline), 2, 4, 8
constexpr float kLightDiskRadius = 0.16f;       // world-space radius of the light disk for soft shadows
constexpr uint32_t kMaxReflectionBlurRays = 2;  // extra rays when --rt-samples is small

// Step 12: RT LOD / decimation for decorative entities (mass scale optimization).
constexpr uint32_t kDefaultRtEntityLod = 512;   // max decorative entities with full RT shading (0 = all)
constexpr float kDefaultRtLodThreshold = 0.0f;  // screen-space area threshold (pixels^2); 0 = use count-based
constexpr uint32_t kDefaultRtDecimation = 1;    // pixel decimation for decorative (1=full, 2=2x2 block, 4=4x4)

// Step 15: Reflection decimation (floor background reflections only).
constexpr uint32_t kDefaultReflectionDecimation = 1;  // 1=full, 2=2x2 checkerboard, 4=4x4 block

// Step 13a: memory budget logging interval (frames).
constexpr uint32_t kMemoryBudgetLogInterval = 60;

// Step 9 (per-stage GPU timestamps) + Step 11 (fragment/mesh / RT pass): one
// start/end pair per stage per frame slot.
constexpr uint32_t kStageParticleCompute = 0;
constexpr uint32_t kStageEntityUpdate = 1;
constexpr uint32_t kStageEntityCull = 2;
constexpr uint32_t kStageWriteTlas = 3;
constexpr uint32_t kStageTlasBuild = 4;
constexpr uint32_t kStageFragment = 5;
constexpr uint32_t kStageMesh = 6;
constexpr uint32_t kStageCount = 7;
constexpr uint32_t kStageQueriesPerSlot = kStageCount * 2;
constexpr uint32_t kStageLogInterval = 60;  // log per-stage GPU + CPU profile every N frames

// Step 11 (CPU frame profiling): per-phase wall times averaged over a 60-frame window.
constexpr uint32_t kCpuPhaseSetup = 0;      // game/MLP + slot prep (timestamps, UBO, gameplay upload)
constexpr uint32_t kCpuPhaseFenceWait = 1;  // vkWaitForFences(slot)
constexpr uint32_t kCpuPhaseAcquire = 2;    // vkAcquireNextImageKHR
constexpr uint32_t kCpuPhaseRecord = 3;     // primary recording + waiting for the 2 workers
constexpr uint32_t kCpuPhaseSubmit = 4;     // vkQueueSubmit
constexpr uint32_t kCpuPhasePresent = 5;    // vkQueuePresentKHR (+ resize recreate)
constexpr uint32_t kCpuPhaseFrame = 6;      // whole loop iteration wall time
constexpr uint32_t kCpuPhaseCount = 7;

// Step 10: TLAS update mode (BUILD vs UPDATE)
enum class TlasUpdateMode {
    Build,    // VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR
    Update    // VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
};
constexpr TlasUpdateMode kDefaultTlasMode = TlasUpdateMode::Update;
constexpr VkBuildAccelerationStructureFlagBitsKHR kTlasBuildFlags =
    VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
// For UPDATE mode, we can use PREFER_FAST_BUILD since we're rebuilding from scratch instances
constexpr VkBuildAccelerationStructureFlagBitsKHR kTlasUpdateFlags =
    VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;

// Ray tracing (step 6 + 9 + 11): VK_KHR_ray_query, inline in the fragment shaders
// (no ray tracing pipeline). Each entity is a unit box (the sprite quad footprint
// extruded from z = -kRtBoxThickness/2 below the floor to z = +scale *
// kRtBoxReflectionScale above it) in the TLAS. Shadow rays travel in the z = 0
// plane (inside every box) toward the orbiting point light stored in
// CameraUBO::light; floor reflection rays (--reflections) leave z = 0 upward and
// hit the extruded side walls / top faces of the same boxes.
constexpr float kRtBoxThickness = 0.12f;         // slab bottom (z = -0.06 keeps z = 0 inside)
constexpr float kRtBoxReflectionScale = 1.0f;    // wall height above floor = scale * this
constexpr float kLightOrbitSpeed = 0.55f;    // radians / second
constexpr float kLightOrbitRadiusX = 1.38f;
constexpr float kLightOrbitRadiusY = 0.66f;
constexpr float kLightIntensity = 1.0f;

// Enemy policy MLP (step 7): 8 inputs -> 24 ReLU -> 16 ReLU -> 4 softmax
// (Idle, Patrol, Chase, Attack), 684 floats = 2736 bytes. Evaluated by
// mlp.comp in one workgroup of 4 invocations (one per enemy) at 10 Hz; the
// CPU reads the 4 probability vectors back through a staging buffer and logs
// them against the C++ FSM reference. FSM stays as fallback (--fsm or invalid
// GPU result). Weights were trained offline with tools/train_enemy_mlp.py on
// the FSM transition table and are embedded here as fixed constants.
constexpr uint32_t kMlpEnemyCount = kMaxAttackSources;  // 4 enemies = entities_[1..4]
constexpr uint32_t kMlpInputCount = 8;
constexpr uint32_t kMlpHidden1 = 24;
constexpr uint32_t kMlpHidden2 = 16;
constexpr uint32_t kMlpOutputCount = 4;  // Idle, Patrol, Chase, Attack (same order as EnemyState)
constexpr uint32_t kMlpWeightCount =
    kMlpHidden1 * kMlpInputCount + kMlpHidden1 +
    kMlpHidden2 * kMlpHidden1 + kMlpHidden2 +
    kMlpOutputCount * kMlpHidden2 + kMlpOutputCount;
constexpr float kMlpDecisionPeriod = 0.1f;      // ~10 Hz decision rate (seconds)
constexpr float kMlpFallbackConfidence = 0.34f; // below this the FSM fallback decides
constexpr uint32_t kMlpTimestampBase = kMaxFramesInFlight * kStageQueriesPerSlot;
constexpr uint32_t kTimestampQueryCount = kMlpTimestampBase + 2;
static_assert(sizeof(EnemyState) == sizeof(int32_t), "EnemyState must be int-sized (MLP output)");

// Gameplay / camera constants (world units at z = 0).
constexpr float kPlayerSpeed = 1.25f;      // world units per second
constexpr float kPlayerScale = 0.9f;       // quad is [-0.5, 0.5] -> half size 0.45
constexpr float kCameraDistance = 2.4f;
constexpr float kFovYDegrees = 45.0f;
constexpr float kMaxDeltaTime = 0.1f;      // clamp after stalls / dragging the window

const std::vector<const char*> kValidationLayers = {
    "VK_LAYER_KHRONOS_validation",
};

#ifdef NDEBUG
constexpr bool kEnableValidationLayers = false;
#else
constexpr bool kEnableValidationLayers = true;
#endif

void check(VkResult result, const char* what) {
    if (result != VK_SUCCESS) {
        throw std::runtime_error(std::string(what) + " failed (VkResult = " +
                                 std::to_string(static_cast<int>(result)) + ")");
    }
}

std::string versionString(uint32_t version) {
    return std::to_string(VK_VERSION_MAJOR(version)) + "." +
           std::to_string(VK_VERSION_MINOR(version)) + "." +
           std::to_string(VK_VERSION_PATCH(version));
}

const char* deviceTypeString(VkPhysicalDeviceType type) {
    switch (type) {
        case VK_PHYSICAL_DEVICE_TYPE_OTHER: return "OTHER";
        case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: return "INTEGRATED_GPU";
        case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: return "DISCRETE_GPU";
        case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: return "VIRTUAL_GPU";
        case VK_PHYSICAL_DEVICE_TYPE_CPU: return "CPU";
        default: return "UNKNOWN";
    }
}

std::string queueFlagsString(VkQueueFlags flags) {
    std::string text;
    auto add = [&](VkQueueFlags bit, const char* name) {
        if ((flags & bit) != 0) {
            if (!text.empty()) text += "|";
            text += name;
        }
    };
    add(VK_QUEUE_GRAPHICS_BIT, "GRAPHICS");
    add(VK_QUEUE_COMPUTE_BIT, "COMPUTE");
    add(VK_QUEUE_TRANSFER_BIT, "TRANSFER");
    add(VK_QUEUE_SPARSE_BINDING_BIT, "SPARSE");
    add(VK_QUEUE_PROTECTED_BIT, "PROTECTED");
    return text.empty() ? "NONE" : text;
}

const char* formatName(VkFormat format) {
    switch (format) {
        case VK_FORMAT_B8G8R8A8_SRGB: return "VK_FORMAT_B8G8R8A8_SRGB";
        case VK_FORMAT_B8G8R8A8_UNORM: return "VK_FORMAT_B8G8R8A8_UNORM";
        case VK_FORMAT_R8G8B8A8_SRGB: return "VK_FORMAT_R8G8B8A8_SRGB";
        case VK_FORMAT_R8G8B8A8_UNORM: return "VK_FORMAT_R8G8B8A8_UNORM";
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return "VK_FORMAT_A2B10G10R10_UNORM_PACK32";
        default: return "VK_FORMAT_OTHER";
    }
}

const char* presentModeName(VkPresentModeKHR mode) {
    switch (mode) {
        case VK_PRESENT_MODE_IMMEDIATE_KHR: return "IMMEDIATE";
        case VK_PRESENT_MODE_MAILBOX_KHR: return "MAILBOX";
        case VK_PRESENT_MODE_FIFO_KHR: return "FIFO";
        case VK_PRESENT_MODE_FIFO_RELAXED_KHR: return "FIFO_RELAXED";
        default: return "OTHER";
    }
}

const char* severityName(VkDebugUtilsMessageSeverityFlagBitsEXT severity) {
    switch (severity) {
        case VK_DEBUG_UTILS_MESSAGE_SEVERITY_VERBOSE_BIT_EXT: return "VERBOSE";
        case VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT: return "INFO";
        case VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT: return "WARNING";
        case VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT: return "ERROR";
        default: return "UNKNOWN";
    }
}

VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT /*types*/,
    const VkDebugUtilsMessengerCallbackDataEXT* data,
    void* /*userData*/) {
    std::cerr << "[Vulkan " << severityName(severity) << "] "
              << (data->pMessage != nullptr ? data->pMessage : "(no message)") << "\n";
    return VK_FALSE;
}

std::vector<char> readFile(const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + path.string());
    }
    const std::streamsize size = file.tellg();
    std::vector<char> buffer(static_cast<size_t>(size));
    file.seekg(0);
    file.read(buffer.data(), size);
    return buffer;
}

std::filesystem::path executableDir() {
    std::array<char, 1024> buffer{};
    const DWORD length = GetModuleFileNameA(nullptr, buffer.data(),
                                            static_cast<DWORD>(buffer.size()));
    if (length == 0) {
        return std::filesystem::current_path();
    }
    return std::filesystem::path(std::string(buffer.data(), length)).parent_path();
}

std::filesystem::path findAsset(const std::string& relativePath) {
    const std::vector<std::filesystem::path> candidates = {
        executableDir() / relativePath,
        std::filesystem::current_path() / relativePath,
    };
    for (const auto& path : candidates) {
        if (std::filesystem::exists(path)) {
            return path;
        }
    }
    std::string message = "Asset not found: " + relativePath + ". Looked in:";
    for (const auto& path : candidates) {
        message += "\n  " + path.string();
    }
    throw std::runtime_error(message);
}

// ---------------------------------------------------------------- math (column-major, GLSL-compatible)

struct Mat4 {
    float m[4][4];
};

struct Vec3 {
    float x;
    float y;
    float z;
};

struct Vec4 {
    float r;
    float g;
    float b;
    float a;
};

// Static camera looking down -Z at the z = 0 gameplay plane.
struct Camera {
    Vec3 eye{0.0f, 0.0f, kCameraDistance};
    Vec3 target{0.0f, 0.0f, 0.0f};
    Vec3 up{0.0f, 1.0f, 0.0f};
    float fovYDegrees = kFovYDegrees;
    float nearPlane = 0.1f;
    float farPlane = 100.0f;
};

Mat4 identityMatrix() {
    Mat4 r{};
    r.m[0][0] = 1.0f;
    r.m[1][1] = 1.0f;
    r.m[2][2] = 1.0f;
    r.m[3][3] = 1.0f;
    return r;
}

Mat4 multiply(const Mat4& a, const Mat4& b) {
    Mat4 r{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += a.m[k][row] * b.m[col][k];
            }
            r.m[col][row] = sum;
        }
    }
    return r;
}

Mat4 translationMatrix(float x, float y, float z) {
    Mat4 r = identityMatrix();
    r.m[3][0] = x;
    r.m[3][1] = y;
    r.m[3][2] = z;
    return r;
}

Mat4 scaleMatrix(float s) {
    Mat4 r = identityMatrix();
    r.m[0][0] = s;
    r.m[1][1] = s;
    r.m[2][2] = s;
    return r;
}

Mat4 rotationZMatrix(float angle) {
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    Mat4 r = identityMatrix();
    r.m[0][0] = c;
    r.m[0][1] = s;
    r.m[1][0] = -s;
    r.m[1][1] = c;
    return r;
}

// Right-handed perspective for Vulkan: depth range [0, 1], Y flipped for Vulkan NDC.
Mat4 perspectiveMatrix(float fovYRadians, float aspect, float nearPlane, float farPlane) {
    Mat4 r{};
    const float f = 1.0f / std::tan(fovYRadians * 0.5f);
    r.m[0][0] = f / aspect;
    r.m[1][1] = -f;
    r.m[2][2] = farPlane / (nearPlane - farPlane);
    r.m[2][3] = -1.0f;
    r.m[3][2] = (farPlane * nearPlane) / (nearPlane - farPlane);
    return r;
}

Vec3 subtract(const Vec3& a, const Vec3& b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

float dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3 cross(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x,
    };
}

Vec3 normalize(const Vec3& v) {
    const float length = std::sqrt(dot(v, v));
    if (length <= 0.0f) {
        return {0.0f, 0.0f, 0.0f};
    }
    return {v.x / length, v.y / length, v.z / length};
}

Mat4 lookAtMatrix(const Vec3& eye, const Vec3& center, const Vec3& up) {
    const Vec3 f = normalize(subtract(center, eye));
    const Vec3 s = normalize(cross(f, up));
    const Vec3 u = cross(s, f);

    Mat4 r = identityMatrix();
    r.m[0][0] = s.x;
    r.m[1][0] = s.y;
    r.m[2][0] = s.z;
    r.m[0][1] = u.x;
    r.m[1][1] = u.y;
    r.m[2][1] = u.z;
    r.m[0][2] = -f.x;
    r.m[1][2] = -f.y;
    r.m[2][2] = -f.z;
    r.m[3][0] = -dot(s, eye);
    r.m[3][1] = -dot(u, eye);
    r.m[3][2] = dot(f, eye);
    return r;
}

// ---------------------------------------------------------------- GPU data structs

struct Vertex {
    float pos[2];
    float color[3];
    float texCoord[2];
};

// Camera uniform block: view * projection + the orbiting ray-traced point light,
// one per frame in flight, shared by the sprites, particles and background.
struct alignas(16) CameraUBO {
    Mat4 viewProj;      // offset 0,  64 bytes
    Vec4 light;         // offset 64, 16 bytes: xy = light position, z = intensity, w = time
    Vec4 rtParams;      // offset 80, 16 bytes: x = rt samples, y = reflections, z = light disk radius, w = time
    Vec4 reflParams;    // offset 96, 16 bytes: x = reflection decimation (1/2/4), y/z/w = reserved
};
static_assert(sizeof(CameraUBO) == 112, "CameraUBO must be 112 bytes (mat4 + vec4 light + vec4 rtParams + vec4 reflParams)");
static_assert(offsetof(CameraUBO, light) == 64, "CameraUBO::light must be at offset 64");
static_assert(offsetof(CameraUBO, rtParams) == 80, "CameraUBO::rtParams must be at offset 80");
static_assert(offsetof(CameraUBO, reflParams) == 96, "CameraUBO::reflParams must be at offset 96");

// Per-sprite push constants (112 bytes): model matrix = T * Rz * S (vertex stage),
// state tint colour and bindless texture index (fragment stage) plus, since
// Step 17, a UI flag and a uvRect sub-rectangle for bitmap-font glyphs:
//   64 (model) + 16 (tint) + 4 (textureIndex) + 4 (uiFlags) + 8 (padding)
//   + 16 (uvRect) = 112 bytes - a 16-byte multiple, still below the guaranteed
//   128-byte minimum. Offsets match the GLSL `layout(push_constant)` block in
//   sprite.vert / sprite.frag.
// uiFlags bit 0 = 1 selects the unlit UI path (model written straight to NDC,
// fragment skips lighting/ray queries); normal sprites pass uiFlags = 0 and
// uvRect = (0, 0, 1, 1), which keeps the pre-Step-17 behaviour bit-identical.
struct alignas(16) PushConstants {
    Mat4 model;             // offset 0,  64 bytes
    Vec4 tint;              // offset 64, 16 bytes
    int32_t textureIndex;   // offset 80, 4 bytes -> index into textures[]
    int32_t uiFlags;        // offset 84, 4 bytes: bit 0 = unlit UI text (Step 17)
    int32_t padding[2];     // offset 88, 8 bytes
    Vec4 uvRect;            // offset 96, 16 bytes: xy = uvMin, zw = uvMax (0,0,1,1 = full texture)
};

static_assert(sizeof(PushConstants) == 112,
              "Push constant block must be 64 + 16 + 4 + 4 + 8 + 16 = 112 bytes");
static_assert(sizeof(PushConstants) <= 128,
              "Push constant block must fit the guaranteed 128-byte minimum");
static_assert(alignof(PushConstants) == 16, "Push constant block must stay 16-byte aligned");
static_assert(offsetof(PushConstants, model) == 0, "model must be at offset 0");
static_assert(offsetof(PushConstants, tint) == 64, "tint must be at offset 64");
static_assert(offsetof(PushConstants, textureIndex) == 80, "textureIndex must be at offset 80");
static_assert(offsetof(PushConstants, uiFlags) == 84, "uiFlags must be at offset 84");
static_assert(offsetof(PushConstants, uvRect) == 96, "uvRect must be at offset 96");

// One bindless texture slot: GPU image + memory + image view.
struct Texture {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};

// One GPU particle (std430, 32 bytes): written by particle.comp, read by particle.vert.
struct Particle {
    Vec2 pos;    // offset 0:  world position on the z = 0 plane
    Vec2 vel;    // offset 8:  world velocity (units / second)
    float life;  // offset 16: seconds remaining; <= 0 respawns the particle
    float seed;  // offset 20: random [0, 1) fixed per particle
    float size;  // offset 24: half-extent of the quad in world units
    float type;  // offset 28: 0 = plasma attracted to player, 1 = drifting ember
};
static_assert(sizeof(Particle) == 32, "Particle must match the std430 layout (32 bytes)");
static_assert(offsetof(Particle, life) == 16, "Particle::life must be at offset 16");
static_assert(offsetof(Particle, type) == 28, "Particle::type must be at offset 28");

// Step 9: one GPU-driven decorative entity (std430, 64 bytes). Written by
// entity_update.comp, read by entity_cull.comp, write_tlas_instances.comp and
// entity.mesh. The same layout is reused for the small CPU-uploaded gameplay
// SSBO (6 entities) read by write_tlas_instances.comp.
struct alignas(16) EntityGPU {
    Vec2 pos;               // offset 0:  world position on z = 0
    Vec2 vel;               // offset 8:  world velocity (units / second)
    float rot;              // offset 16: rotation around Z (radians)
    float rotSpeed;         // offset 20: radians / second
    float scale;            // offset 24: quad edge length in world units
    uint32_t textureIndex;  // offset 28: bindless texture slot 0..3
    uint32_t flags;         // offset 32: bit 0 = random hue tint (entity.mesh)
    uint32_t pad[7];        // offset 36: pad to 64 bytes
};
static_assert(sizeof(EntityGPU) == 64, "EntityGPU must match the std430 layout (64 bytes)");
static_assert(offsetof(EntityGPU, rot) == 16, "EntityGPU::rot must be at offset 16");
static_assert(offsetof(EntityGPU, scale) == 24, "EntityGPU::scale must be at offset 24");
static_assert(offsetof(EntityGPU, textureIndex) == 28,
              "EntityGPU::textureIndex must be at offset 28");
static_assert(offsetof(EntityGPU, flags) == 32, "EntityGPU::flags must be at offset 32");

// Step 9: entity draw arguments stored in the indirect args buffer (32 bytes):
// offset 0 = VkDrawMeshTasksIndirectCommandEXT {groupCountX, Y, Z} so the draw
// reads it at offset 0; offset 12 = visibleCount (read by entity.task and copied
// to a host-coherent staging buffer for logging).
struct EntityDrawArgs {
    uint32_t groupCountX;   // offset 0
    uint32_t groupCountY;   // offset 4
    uint32_t groupCountZ;   // offset 8
    uint32_t visibleCount;  // offset 12
    uint32_t pad0;          // offset 16
    uint32_t pad1;          // offset 20
    uint32_t pad2;          // offset 24
    uint32_t pad3;          // offset 28
};
static_assert(sizeof(EntityDrawArgs) == 32, "EntityDrawArgs must be 32 bytes");
static_assert(offsetof(EntityDrawArgs, visibleCount) == 12,
              "visibleCount must be at offset 12");
static_assert(sizeof(VkDrawMeshTasksIndirectCommandEXT) == 12,
              "VkDrawMeshTasksIndirectCommandEXT must be 3 x uint32_t");
static_assert(kEntityIndirectArgsOffset == 0, "indirect args offset must be 0");

// Step 9: compute push constants (all 16 bytes). Offsets match the GLSL blocks.
struct EntityUpdatePushConstants {
    Vec4 params;  // x = dt, y = time, z = view half width, w = view half height
};
static_assert(sizeof(EntityUpdatePushConstants) == 16,
              "EntityUpdatePushConstants must be 16 bytes");
struct EntityCullPushConstants {
    Vec4 bounds;  // xy = view half width / half height
};
static_assert(sizeof(EntityCullPushConstants) == 16, "EntityCullPushConstants must be 16 bytes");
struct TlasWritePushConstants {
    uint32_t blasAddressLo;  // BLAS device address, low 32 bits
    uint32_t blasAddressHi;  // BLAS device address, high 32 bits
    uint32_t gameplayCount;  // 6 CPU-uploaded gameplay entities
    uint32_t totalCount;     // 6 + entityCount (runtime, --entity-count)
};
static_assert(sizeof(TlasWritePushConstants) == 16, "TlasWritePushConstants must be 16 bytes");
static_assert(offsetof(TlasWritePushConstants, gameplayCount) == 8,
              "gameplayCount must be at offset 8");
static_assert(offsetof(TlasWritePushConstants, totalCount) == 12,
              "totalCount must be at offset 12");

// Compute pass push constants (96 bytes, 16-byte aligned): per-frame simulation inputs.
struct alignas(16) ComputePushConstants {
    Vec4 player;                       // offset 0:  xy = player pos, z = dt, w = elapsed time
    Vec4 bounds;                       // offset 16: xy = view half width / half height
    Vec4 attacks[kMaxAttackSources];   // offset 32: xy = enemy pos, z = attacking (0/1), w = pulse
};
static_assert(sizeof(ComputePushConstants) == 96,
              "Compute push constant block must be 16 + 16 + 4 * 16 = 96 bytes");
static_assert(alignof(ComputePushConstants) == 16, "Compute push constants must be 16-byte aligned");
static_assert(offsetof(ComputePushConstants, bounds) == 16, "bounds must be at offset 16");
static_assert(offsetof(ComputePushConstants, attacks) == 32, "attacks must be at offset 32");

// Step 8: push constants for particle.task (8 bytes). The task shader copies
// particleCount into the task payload and emits workgroupCount mesh workgroups
// with EmitMeshTasksEXT(workgroupCount, 1, 1); vkCmdDrawMeshTasksEXT itself only
// launches 1 task workgroup.
struct ParticleMeshPushConstants {
    uint32_t particleCount;   // offset 0
    uint32_t workgroupCount;  // offset 4
};
static_assert(sizeof(ParticleMeshPushConstants) == 8,
              "ParticleMeshPushConstants must be 2 * uint32_t = 8 bytes");
static_assert(offsetof(ParticleMeshPushConstants, workgroupCount) == 4,
              "workgroupCount must be at offset 4");

// Enemy MLP (step 7) per-enemy input/output slot (std430, 64 bytes, 16-byte
// aligned). CPU writes inputA/inputB, mlp.comp writes prob/action, then the
// whole array is copied to a host-visible staging buffer for readback.
struct alignas(16) MlpEnemyIo {
    Vec4 inputA;          // offset 0:  x[0..3] = distNorm, angleNorm, stateTimeNorm, playerMoving
    Vec4 inputB;          // offset 16: x[4..7] = one-hot current enemy state
    Vec4 prob;            // offset 32: softmax probabilities (Idle, Patrol, Chase, Attack)
    int32_t action;       // offset 48: argmax(prob), 0..3
    int32_t pad[3];       // offset 52: pad to 64 bytes
};
static_assert(sizeof(MlpEnemyIo) == 64, "MlpEnemyIo must match the std430 layout (64 bytes)");
static_assert(offsetof(MlpEnemyIo, prob) == 32, "MlpEnemyIo::prob must be at offset 32");
static_assert(offsetof(MlpEnemyIo, action) == 48, "MlpEnemyIo::action must be at offset 48");

// Flat weight layout matching shaders/mlp.comp (neuron-major rows):
// W1[24][8], b1[24], W2[16][24], b2[16], W3[4][16], b3[4].
constexpr uint32_t kMlpOffW1 = 0;
constexpr uint32_t kMlpOffB1 = kMlpOffW1 + kMlpHidden1 * kMlpInputCount;    // 192
constexpr uint32_t kMlpOffW2 = kMlpOffB1 + kMlpHidden1;                     // 216
constexpr uint32_t kMlpOffB2 = kMlpOffW2 + kMlpHidden2 * kMlpHidden1;       // 600
constexpr uint32_t kMlpOffW3 = kMlpOffB2 + kMlpHidden2;                     // 616
constexpr uint32_t kMlpOffB3 = kMlpOffW3 + kMlpOutputCount * kMlpHidden2;   // 680
static_assert(kMlpOffB3 + kMlpOutputCount == kMlpWeightCount, "MLP weight offsets must add up");
static_assert(kMlpOffW1 == 0 && kMlpOffB1 == 192 && kMlpOffW2 == 216 &&
                  kMlpOffB2 == 600 && kMlpOffW3 == 616 && kMlpOffB3 == 680,
              "MLP weight offsets must match the constants in shaders/mlp.comp");

constexpr std::array<float, kMlpWeightCount> kMlpWeights = {{
    1.118874f, -0.04359234f, -0.002475405f, 1.621794f, 0.09341744f, -0.06293289f,
    -0.3960939f, -0.1033313f, 0.1866526f, 0.04508718f, -0.7863182f, 0.003877343f,
    1.071158f, 0.6533014f, 0.708267f, 1.073825f, -0.9370079f, -0.01001357f,
    -0.097571f, 0.6569617f, -0.157927f, 0.5514754f, 0.5605874f, 0.5880027f,
    -0.1690039f, 1.20355e-05f, -0.2055788f, -1.566867f, 0.438969f, 1.105135f,
    0.3232739f, 0.8469382f, -0.6918922f, -0.009863327f, -0.01518193f, -0.08839243f,
    1.205311f, 0.3774665f, -0.7018158f, 0.6119213f, -1.529352f, -0.0397564f,
    0.06166552f, 0.5321922f, 0.5787788f, 0.9891739f, 0.773315f, 0.621148f,
    -1.224599f, 0.01173363f, 0.01247803f, -0.2352398f, 0.8350873f, 0.04920773f,
    -1.008448f, 0.8544795f, -0.4793387f, 0.6395676f, -0.7365381f, -0.7026831f,
    0.1436198f, -0.365983f, -0.08573278f, -0.2401424f, 0.8415067f, 0.05227944f,
    -0.0005556496f, 0.3317277f, 1.13312f, 0.3963249f, -0.1461067f, -0.7032823f,
    -0.8344644f, 1.310581f, -0.3384151f, -0.4503132f, -0.07100292f, -0.1129031f,
    0.03126969f, 0.3681817f, -1.462297f, 0.004743697f, -0.03883757f, 1.477219f,
    -0.1246272f, -0.1175971f, -0.120624f, -0.06054798f, 0.7222811f, -0.6758102f,
    0.1751983f, 0.3261338f, 0.04410917f, 0.08442416f, 0.02808744f, -0.2432456f,
    1.255985f, -0.002465066f, -0.07434008f, -0.09931133f, -2.825635f, 0.02151159f,
    -0.02260366f, 0.09104334f, -0.717601f, 0.0008029323f, 0.01351199f, -0.3146868f,
    0.1797743f, 0.6622479f, 0.8895094f, 0.2803677f, -0.9871431f, 0.09320477f,
    1.349708f, -0.08048817f, 0.2608193f, 0.9300037f, 1.082065f, 0.2435559f,
    1.075986f, 0.09919626f, 1.218447f, 0.2334274f, -0.5807734f, 0.1560451f,
    -0.6839254f, 0.3504998f, 2.537785f, 0.2055952f, 0.3084969f, -0.8591653f,
    -0.109578f, 0.4740341f, 0.152771f, 0.4161773f, -0.6875777f, 0.03831333f,
    1.048986f, 0.3102521f, 0.09570425f, 1.102885f, -0.08644571f, 1.209673f,
    1.106817f, -0.01281459f, -0.1668389f, 1.362827f, -1.352413f, -0.001373494f,
    0.3685303f, 0.3954187f, -0.09866076f, -0.1820015f, 1.230272f, 0.614868f,
    -0.2738865f, -0.3905981f, -0.5548645f, -0.1094959f, -0.1397326f, -0.2373174f,
    0.7869091f, 0.09140573f, -0.8157309f, 0.3756077f, 1.50112f, 0.7877027f,
    2.036331f, 0.01424593f, 0.9318355f, 0.2197652f, -0.9778651f, -0.3996345f,
    -0.2239835f, -1.080214f, 0.8263639f, -0.08000051f, -0.4583626f, 0.8923025f,
    1.681665f, 0.07519157f, 0.07936965f, 0.1526565f, -0.7010411f, 0.003951702f,
    -0.02920336f, 1.038334f, 1.032688f, 0.4647677f, -0.5797159f, 0.140238f,
    0.1008404f, 0.7068499f, 0.6299317f, 0.5544099f, 0.5595198f, 0.9820047f,
    0.646282f, -0.2897299f, -0.02113557f, 0.0613471f, 0.1980752f, -0.2038278f,
    -0.2445847f, 0.5508631f, 0.9028765f, -0.08992132f, -0.1307356f, 0.5827878f,
    -0.02457311f, -0.3495705f, 0.6237095f, -0.09320213f, 0.3794666f, 0.3185051f,
    0.9962783f, 0.2912919f, -0.07323539f, 0.02493587f, 0.1585169f, -0.5451256f,
    -1.575975f, 0.4411132f, 0.9919365f, 0.1361411f, -1.706489f, 0.3980858f,
    1.458376f, -0.7221581f, -0.526047f, 0.8427081f, 1.203743f, -0.2912915f,
    0.9752903f, 0.3884569f, 0.4739475f, 1.248315f, 0.6593627f, -0.2339809f,
    0.3268571f, 0.9084445f, 0.4420554f, 0.308956f, 0.3333559f, -0.1522946f,
    0.8531968f, 0.9652359f, 0.1516733f, 0.149568f, 1.079313f, 0.2763825f,
    -0.08897708f, 0.499758f, 0.1255311f, -0.1498271f, 0.3750501f, -0.2022493f,
    0.1589846f, -0.1587281f, -0.1898757f, -0.2108542f, 0.5596318f, 0.504689f,
    0.1930299f, -0.01066008f, 0.1493963f, 0.02737271f, -0.3878464f, 0.1574145f,
    -0.3561511f, -0.05261777f, -0.2863606f, -0.2023869f, -0.3150613f, -0.1133932f,
    -0.6281883f, -0.02499147f, -0.08712997f, -0.4791699f, 0.119873f, -0.3884997f,
    -0.4087618f, -0.2686202f, -0.2404174f, -0.01664181f, 0.2595232f, 0.001765058f,
    -0.05147065f, -0.1653575f, 0.8274797f, 0.7763298f, 0.9290003f, 2.096639f,
    2.381052f, 0.3570758f, 0.5594303f, 0.244223f, 2.459885f, -0.09421392f,
    -0.5493935f, 1.465591f, 1.194011f, -0.004382208f, -0.1583814f, 1.06252f,
    -0.2431607f, -0.3212656f, 0.9971436f, -0.3503437f, 0.1024835f, 0.7609488f,
    0.03823148f, -0.235419f, 0.7511984f, 0.3561234f, -0.146161f, 0.8392123f,
    0.4371798f, 0.2354138f, -0.4367833f, 0.1666216f, 1.043507f, -0.02096569f,
    -0.369001f, 0.7861293f, 0.529066f, -0.03277594f, -0.1609584f, -0.2358331f,
    -0.3730351f, 0.06079252f, -0.1924374f, -0.8316002f, -0.426912f, 0.455981f,
    -0.6765825f, -0.2101151f, 0.5641519f, 0.03822114f, 0.1679499f, 0.8247542f,
    0.8230051f, 0.06286663f, -0.1465122f, 0.1492019f, 0.6657137f, -0.1211075f,
    -0.4059736f, 0.7458135f, 0.6427903f, -0.5762858f, -0.6256002f, 0.3741984f,
    -0.1643285f, 0.2725386f, -0.1330716f, -0.6637827f, -0.1373428f, 0.2122265f,
    1.085702f, 0.04254686f, -0.5459904f, 0.165843f, 0.004345842f, -0.9011909f,
    -0.3079415f, 0.3905504f, -0.1216001f, 0.05380225f, -0.1850767f, 0.07990269f,
    0.9325884f, -0.5920469f, -0.00336908f, 0.6955425f, 1.028297f, 0.2798146f,
    0.4092626f, 0.5045411f, 0.7524799f, 0.8300884f, 0.4254339f, 0.2794422f,
    -0.8162035f, 0.3717748f, 1.268518f, 0.3190244f, 0.3819905f, 1.097237f,
    1.02142f, 0.3641654f, -0.1234886f, 0.3313107f, 0.6085963f, -0.33476f,
    -0.7398326f, 1.581938f, 1.009406f, 0.3461847f, -0.8826605f, 0.7465677f,
    -0.1288998f, 0.2070534f, 0.8112915f, -0.5696607f, -0.3444275f, 0.5575563f,
    0.1230338f, 1.355825f, 0.6552081f, 0.6351376f, 0.5414622f, 1.167852f,
    0.8592564f, -0.004249635f, 0.1215244f, 0.3962983f, 1.470612f, -0.09077861f,
    -0.7554086f, 1.015704f, 0.1110632f, -0.4282122f, 0.0539688f, -0.03681369f,
    0.1805931f, -0.3878627f, 0.3653635f, -0.5379564f, 0.6220715f, 0.3611391f,
    1.148778f, 0.08433f, -1.325964f, -0.4190465f, -0.6520558f, -1.346408f,
    -1.26862f, -0.1931063f, 0.2072752f, 0.4386683f, -1.50785f, 0.9617479f,
    1.011116f, -1.030424f, -0.4159265f, 0.3495233f, 1.25091f, 0.09257374f,
    0.5398658f, -0.2106572f, -0.06117568f, 1.122388f, 0.5934338f, 0.1432652f,
    0.1166356f, 0.04013675f, 1.231979f, 0.7964475f, 0.5533564f, 1.242769f,
    1.143846f, 0.229604f, -0.3972995f, 0.06071511f, 2.222006f, -0.5212013f,
    -0.6645829f, 1.831986f, 0.8531341f, 0.02892514f, -0.635492f, 0.7822839f,
    -0.5142163f, 0.4127595f, 0.6548891f, -0.6899463f, -0.339345f, 0.0269642f,
    -0.5189159f, 0.5091655f, 1.648231f, 0.8191523f, 1.23708f, 1.431404f,
    1.46642f, 0.1004545f, -0.4348f, 0.02493699f, 2.561972f, -0.2068175f,
    -0.2969397f, 1.270726f, 1.154605f, -0.6046822f, -0.5430828f, 0.4049854f,
    -0.4604673f, -0.06105866f, 0.4273381f, -1.014578f, 0.1648519f, 0.8446974f,
    -0.2976101f, 0.05077815f, 0.5955874f, 0.08737338f, 0.5982592f, 0.9485454f,
    0.3785367f, -0.4198397f, -0.1531849f, 0.2475235f, 0.6194576f, -0.1870408f,
    -1.902724f, 0.8695672f, 0.7322682f, -0.2363324f, -0.8225699f, 0.2608339f,
    -0.451781f, -0.07487168f, 0.2236183f, -1.076593f, -0.5454048f, 0.1904572f,
    -0.08778958f, 0.6933376f, 0.7913959f, 0.4190256f, 0.8189461f, 1.027298f,
    0.8460288f, 0.2805827f, 0.01364767f, -0.02127466f, 0.7836489f, -0.04419234f,
    -1.296517f, 0.8400664f, 1.02305f, -0.3908589f, -1.015516f, 0.4300946f,
    0.314031f, -0.0698547f, -0.2204531f, -0.4598957f, -0.07120526f, 0.6295037f,
    -0.1517908f, -1.039853f, -0.04261089f, -0.3035728f, -0.8033443f, -0.6007288f,
    -0.6585596f, -0.4017102f, -0.5454632f, 0.2397737f, -0.5992873f, -0.05534123f,
    1.153989f, 0.1164289f, 0.7890032f, 0.6850515f, 0.4272478f, 1.30018f,
    0.7453138f, 0.7532466f, 0.9477752f, 0.5144438f, -1.04485f, -0.1881505f,
    -0.1620572f, -1.341742f, -0.2753339f, -0.8559998f, -0.631307f, 0.4926699f,
    -0.2938271f, -0.04071768f, -0.125273f, 0.04119773f, -0.03964565f, -0.1607225f,
    0.5571015f, -0.3483556f, 0.8083976f, 0.7942279f, 0.2702808f, 0.8634428f,
    -0.1558102f, 0.9786136f, 0.6556652f, 0.3491981f, -0.5673253f, -0.5332527f,
    0.1503813f, 0.1764471f, -0.1129534f, 0.6025797f, -0.04296265f, -0.01448639f,
    0.2570021f, 0.5524177f, 0.3530513f, 0.05781898f, 0.5638568f, 0.6635429f,
    0.1503879f, 0.2857164f, -0.03306394f, -0.292821f, 0.9615032f, 0.3580292f,
    -0.3184894f, -1.828297f, -0.09326292f, -0.07649801f, 0.2641519f, -0.9871129f,
    0.7958302f, 1.123216f, -2.515903f, -5.560469f, 0.04914692f, -4.270568f,
    -5.018439f, -4.603852f, 0.7253764f, -0.2572491f, 0.1579074f, -0.3308599f,
    -0.2664218f, -0.1216952f, 0.74339f, -3.476333f, -1.699334f, 0.9853659f,
    -2.764382f, -4.917039f, -1.078999f, -3.909542f, 0.6613557f, 0.5449034f,
    -0.4678624f, 0.6295258f, -0.2628882f, 0.6166108f, -1.705366f, -4.874451f,
    0.2215712f, 0.05490853f, 1.281605f, -0.1719723f, 1.088465f, 0.9044042f,
    -4.686161f, -0.8754982f, 0.4438395f, 0.03538424f, -1.996311f, -0.2161887f,
    0.1441462f, 0.4885876f, 1.506392f, 3.415499f, -1.042106f, 1.760946f,
    0.5385038f, -1.662585f, 1.365599f, 1.512098f, 5.178636f, 1.297299f,
    -0.3397751f, 0.451668f, -0.02531784f, -0.008969772f, 0.4461838f, -0.3293843f,
}};

// One enemy's MLP decision with the CPU-side context used for logging and for
// comparing against the C++ FSM reference.
struct MlpDecision {
    EnemyState stateBefore = EnemyState::Idle;     // state when the GPU job was submitted
    EnemyState fsmSuggestion = EnemyState::Idle;   // what the C++ FSM would choose now
    EnemyState mlpAction = EnemyState::Idle;       // GPU argmax(prob)
    Vec4 prob{0.0f, 0.0f, 0.0f, 0.0f};             // GPU softmax probabilities
    float dist = 0.0f;                             // world distance at submission
    float stateTimeNorm = 0.0f;                    // stateTime / idleDuration at submission
    float simTime = 0.0f;                          // simulationTime_ at submission
    float confidence = 0.0f;                       // prob[mlpAction]
    bool valid = false;                            // passes sanity checks + confidence threshold
};

// Ray tracing geometry: one BLAS = unit box [-0.5, 0.5]^3 made of 6 faces x 4
// vertices (24 vertices, 12 triangles). Winding is counter-clockwise when viewed
// from outside, so the geometric normal cross(b - a, c - a) points outward; a
// ray that starts inside the box (a sprite fragment) only meets back-facing exit
// faces, which gl_RayFlagsCullBackFaceEXT ignores (no self-shadowing).
struct RtVertex {
    float x;
    float y;
    float z;
};

constexpr std::array<RtVertex, 24> kRtBoxVertices = {{
    // +X face
    {0.5f, -0.5f, -0.5f}, {0.5f, 0.5f, -0.5f}, {0.5f, 0.5f, 0.5f}, {0.5f, -0.5f, 0.5f},
    // -X face
    {-0.5f, -0.5f, 0.5f}, {-0.5f, 0.5f, 0.5f}, {-0.5f, 0.5f, -0.5f}, {-0.5f, -0.5f, -0.5f},
    // +Y face
    {-0.5f, 0.5f, -0.5f}, {-0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, -0.5f},
    // -Y face
    {-0.5f, -0.5f, 0.5f}, {-0.5f, -0.5f, -0.5f}, {0.5f, -0.5f, -0.5f}, {0.5f, -0.5f, 0.5f},
    // +Z face
    {-0.5f, -0.5f, 0.5f}, {0.5f, -0.5f, 0.5f}, {0.5f, 0.5f, 0.5f}, {-0.5f, 0.5f, 0.5f},
    // -Z face
    {0.5f, -0.5f, -0.5f}, {-0.5f, -0.5f, -0.5f}, {-0.5f, 0.5f, -0.5f}, {0.5f, 0.5f, -0.5f},
}};

constexpr std::array<uint32_t, 36> kRtBoxIndices = {
    0,  1,  2,  0,  2,  3,     // +X
    4,  5,  6,  4,  6,  7,     // -X
    8,  9,  10, 8,  10, 11,    // +Y
    12, 13, 14, 12, 14, 15,    // -Y
    16, 17, 18, 16, 18, 19,    // +Z
    20, 21, 22, 20, 22, 23,    // -Z
};
constexpr uint32_t kRtBoxPrimitiveCount = 12;
constexpr uint32_t kRtEntityInstanceCount = 6;  // entities_ (1 player + 4 enemies + 1 object)
// Step 9/11: the TLAS holds the 6 gameplay entities + runtime entityCount_
// decorative entities (default 4096 -> 4102 instances), written each frame by
// write_tlas_instances.comp. The total count is computed at runtime from
// --entity-count; when it changes the TLAS build mode switches to BUILD and then
// returns to UPDATE on the following frame.
// The GLSL shader writes VkAccelerationStructureInstanceKHR as 3 vec4 rows +
// 2 packed uint32 words + the 64-bit BLAS reference (lo, hi): verify the layout
// used by write_tlas_instances.comp matches the Vulkan struct on this ABI.
static_assert(sizeof(VkAccelerationStructureInstanceKHR) == 64,
              "VkAccelerationStructureInstanceKHR must be 64 bytes");
static_assert(offsetof(VkAccelerationStructureInstanceKHR, transform) == 0,
              "instance transform must be at offset 0");
static_assert(offsetof(VkAccelerationStructureInstanceKHR, accelerationStructureReference) == 56,
              "instance accelerationStructureReference must be at offset 56");

// Ray tracing entry points, resolved through vkGetDeviceProcAddr (no static
// linking to beta/optional KHR RT symbols in the loader import library).
struct RayTracingFunctions {
    PFN_vkCreateAccelerationStructureKHR createAccelerationStructure = nullptr;
    PFN_vkDestroyAccelerationStructureKHR destroyAccelerationStructure = nullptr;
    PFN_vkGetAccelerationStructureBuildSizesKHR getBuildSizes = nullptr;
    PFN_vkCmdBuildAccelerationStructuresKHR cmdBuildAccelerationStructures = nullptr;
    PFN_vkGetAccelerationStructureDeviceAddressKHR getAccelerationStructureDeviceAddress =
        nullptr;
    PFN_vkGetBufferDeviceAddress getBufferDeviceAddress = nullptr;
    // Loaded only to log that the ray tracing pipeline path is also available.
    PFN_vkCreateRayTracingPipelinesKHR createRayTracingPipelines = nullptr;
    PFN_vkCmdTraceRaysKHR cmdTraceRays = nullptr;
    bool rayTracingPipelineAvailable = false;
};

// ---------------------------------------------------------------- state colours / entity factories

// Enemy FSM colour (multiplied with the texture in the fragment shader):
// Idle grey, Patrol blue, Chase yellow, Attack red. Player/object stay white.
Vec4 enemyStateTint(EnemyState state) {
    switch (state) {
        case EnemyState::Idle: return {0.50f, 0.50f, 0.55f, 1.0f};
        case EnemyState::Patrol: return {0.35f, 0.70f, 1.00f, 1.0f};
        case EnemyState::Chase: return {1.00f, 0.85f, 0.20f, 1.0f};
        case EnemyState::Attack: return {1.00f, 0.20f, 0.15f, 1.0f};
        case EnemyState::Dead: return {0.25f, 0.25f, 0.25f, 1.0f};
    }
    return {1.0f, 1.0f, 1.0f, 1.0f};
}

// Fixed bindless texture slot per entity: the player keeps player.png, the object
// keeps obstacle.png, and an enemy switches between enemy_idle.png and
// enemy_chase.png depending on its FSM state.
uint32_t entityTextureIndex(const Entity& entity) {
    switch (entity.kind) {
        case EntityKind::Player:
            return kTexturePlayer;
        case EntityKind::Enemy:
            return (entity.state == EnemyState::Chase || entity.state == EnemyState::Attack)
                ? kTextureEnemyChase
                : kTextureEnemyIdle;
        case EntityKind::Object:
            return kTextureObstacle;
    }
    return kTextureObstacle;
}

Entity makePlayerEntity(int hp = 3) {
    Entity entity;
    entity.kind = EntityKind::Player;
    entity.pos = {0.0f, 0.0f};
    entity.baseScale = kPlayerScale;
    entity.scale = kPlayerScale;
    entity.hp = hp;
    entity.maxHp = hp;
    return entity;
}

Entity makeEnemyEntity(Vec2 home, float baseScale, float rot, float rotSpeed,
                       float patrolRange, float patrolSpeed, float chaseSpeed,
                       float idleDuration, int hp = 3) {
    Entity entity;
    entity.kind = EntityKind::Enemy;
    entity.pos = home;
    entity.home = home;
    entity.baseScale = baseScale;
    entity.scale = baseScale;
    entity.rot = rot;
    entity.rotSpeed = rotSpeed;
    entity.state = EnemyState::Idle;
    entity.stateTime = 0.0f;
    entity.patrolRange = patrolRange;
    entity.patrolSpeed = patrolSpeed;
    entity.patrolDir = (home.x <= 0.0f) ? 1.0f : -1.0f;  // first patrol toward the centre
    entity.chaseSpeed = chaseSpeed;
    entity.detectRadius = 1.00f;
    entity.attackRadius = 0.55f;
    entity.idleDuration = idleDuration;
    entity.hp = hp;
    entity.maxHp = hp;
    return entity;
}

Entity makeObjectEntity(Vec2 pos, float baseScale, float rot, float rotSpeed) {
    Entity entity;
    entity.kind = EntityKind::Object;
    entity.pos = pos;
    entity.baseScale = baseScale;
    entity.scale = baseScale;
    entity.rot = rot;
    entity.rotSpeed = rotSpeed;
    return entity;
}

// Step 13a: log VK_EXT_memory_budget heap budget/usage.
// Use vkGetPhysicalDeviceMemoryProperties2 with VkPhysicalDeviceMemoryBudgetPropertiesEXT in pNext chain.
// This avoids needing the vkGetPhysicalDeviceMemoryBudgetPropertiesEXT function which may not be
// exposed by the loader even when the extension is supported.
static void logMemoryBudgetStatic(VkPhysicalDevice pd) {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
    budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
    VkPhysicalDeviceMemoryProperties2 memProps2{};
    memProps2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
    memProps2.pNext = &budget;
    vkGetPhysicalDeviceMemoryProperties2(pd, &memProps2);

    std::cout << "[MemoryBudget] Heaps: " << memProps2.memoryProperties.memoryHeapCount << "\n";
    for (uint32_t i = 0; i < memProps2.memoryProperties.memoryHeapCount; ++i) {
        const VkDeviceSize b = budget.heapBudget[i];
        const VkDeviceSize u = budget.heapUsage[i];
        const bool deviceLocal =
            (memProps2.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
        const double pct = b > 0 ? 100.0 * static_cast<double>(u) / static_cast<double>(b) : 0.0;
        std::cout << "  Heap " << i << (deviceLocal ? " (VRAM)" : " (host)")
                  << ": budget=" << (b / (1024 * 1024)) << " MB, "
                  << "usage=" << (u / (1024 * 1024)) << " MB, "
                  << "usage%=" << std::fixed << std::setprecision(2) << pct << "%"
                  << std::defaultfloat << std::setprecision(6);
        if (pct > 85.0) std::cout << "  ** WARNING >85% **";
        std::cout << "\n";
    }
}

struct QueueFamilyIndices {
    std::optional<uint32_t> graphics;
    std::optional<uint32_t> present;

    bool complete() const { return graphics.has_value() && present.has_value(); }
};

struct SwapchainSupportDetails {
    VkSurfaceCapabilitiesKHR capabilities{};
    std::vector<VkSurfaceFormatKHR> formats;
    std::vector<VkPresentModeKHR> presentModes;
};

class VulkanApp {
public:
    explicit VulkanApp(int maxFrames, bool mlpEnabled, bool forceLegacyParticles,
                       bool noVsync, bool tlasRebuild, uint32_t rtSamples,
                       bool reflections, uint32_t entityCount, uint32_t particleCount,
                       uint32_t rtEntityLod, float rtLodThreshold, uint32_t rtDecimation,
                       uint32_t reflectionDecimation, bool useDescriptorBuffer,
                       int playerHp, int enemyHp, float invulnTime, float respawnTime,
                       float fireCooldown, float bulletSpeed, float bulletLife, float surviveTime)
        : rtSamples_(rtSamples),
          reflections_(reflections),
          entityCount_(entityCount),
          particleCount_(particleCount),
          rtEntityLod_(rtEntityLod),
          rtLodThreshold_(rtLodThreshold),
          rtDecimation_(rtDecimation),
          reflectionDecimation_(reflectionDecimation),
          particleWorkgroups_((particleCount + kParticleWorkgroupSize - 1) /
                              kParticleWorkgroupSize),
          particleMeshWorkgroups_((particleCount + kParticleMeshInvocations - 1) /
                                  kParticleMeshInvocations),
          entityUpdateWorkgroups_((entityCount + kEntityUpdateWorkgroupSize - 1) /
                                  kEntityUpdateWorkgroupSize),
          totalTlasInstanceCount_(kRtEntityInstanceCount + entityCount),
          tlasWriteWorkgroups_((totalTlasInstanceCount_ + kTlasWriteWorkgroupSize - 1) /
                               kTlasWriteWorkgroupSize),
          // Step 16: gameplay parameters (declared before entities_ so the
          // entity factories seed HP from --player-hp / --enemy-hp)
          playerHp_(playerHp),
          enemyHp_(enemyHp),
          invulnTime_(invulnTime),
          respawnTime_(respawnTime),
          fireCooldown_(fireCooldown),
          bulletSpeed_(bulletSpeed),
          bulletLife_(bulletLife),
          surviveTime_(surviveTime),
          fireCooldownTimer_(0.0f),
          gameTime_(0.0f),
          gameState_(game::GameState::Playing),
          maxFrames_(maxFrames),
          mlpEnabled_(mlpEnabled),
          forceLegacyParticles_(forceLegacyParticles),
          noVsync_(noVsync),
          tlasRebuild_(tlasRebuild),
          useDescriptorBuffer_(useDescriptorBuffer) {}

    void run() {
        try {
            initWindow();
            initVulkan();
            mainLoop();
        } catch (...) {
            cleanup();
            throw;
        }
        cleanup();
    }

    // Step 17: audio engine (initialised after Vulkan device is ready)
    AudioEngine audioEngineMember_;

private:
    // ---------------------------------------------------------------- window
    void initWindow() {
        if (glfwInit() != GLFW_TRUE) {
            throw std::runtime_error("glfwInit() failed");
        }
        glfwInitialized_ = true;

        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        glfwWindowHint(GLFW_RESIZABLE, GLFW_TRUE);

        window_ = glfwCreateWindow(static_cast<int>(kWidth), static_cast<int>(kHeight),
                                   "Vulkan Sprite", nullptr, nullptr);
        if (window_ == nullptr) {
            throw std::runtime_error("glfwCreateWindow() failed");
        }

        glfwSetWindowUserPointer(window_, this);
        glfwSetFramebufferSizeCallback(window_, framebufferResizeCallback);
    }

    static void framebufferResizeCallback(GLFWwindow* window, int /*width*/, int /*height*/) {
        auto* app = static_cast<VulkanApp*>(glfwGetWindowUserPointer(window));
        if (app != nullptr) {
            app->framebufferResized_ = true;
        }
    }

    // ---------------------------------------------------------------- Vulkan
    void initVulkan() {
        createInstance();
        setupDebugMessenger();
        createSurface();
        pickPhysicalDevice();
        createLogicalDevice();

        // Step 13a: init sub-allocator (device-local blocks only)
        g_subAlloc = new step13::SubAllocator();
        g_subAlloc->init(device_);
        step13::setPhysicalDevice(*g_subAlloc, physicalDevice_);

        // Step 13a: probe VK_EXT_memory_budget
        g_memBudgetAvailable = deviceExtensionSupported(
            physicalDevice_, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
        std::cout << "VK_EXT_memory_budget: "
                  << (g_memBudgetAvailable ? "available" : "not available") << "\n";

        createSwapchain();
        createImageViews();
        // Step 14: no render pass / framebuffers (dynamic rendering)
        createDescriptorSetLayout();
        createPipelineCache();      // Step 10: load cache BEFORE creating any pipeline so it seeds them
        createGraphicsPipeline();
        createBackgroundPipeline();  // ray-traced floor
        createParticlePipeline();    // particle task+mesh
        createEntityPipeline();      // Step 9: task+mesh+frag for GPU-driven entities
        createComputePipeline();     // depends on descriptorSetLayout_
        createEntityComputePipelines();  // Step 9: entity_update + entity_cull + write_tlas_instances
        createMlpPipeline();         // enemy policy MLP compute pipeline (own layout: weights + IO)
        createCommandPool();
        createRayTracingAccelerationStructures();  // BLAS + 2 TLAS slots (uses commandPool_)
        createTextureSampler();
        createTextures();
        createVertexBuffer();
        createIndexBuffer();
        createUniformBuffers();
        createParticleBuffer();    // SSBO must exist before createDescriptorSets()
        createEntityBuffers();     // Step 9: entity/visible/indirect/gameplay SSBOs (after swapchain)
        createMlpResources();      // weights + IO + staging buffers, upload weights, decision cmd/fence
        createDescriptorPool();
        createDescriptorSets();
        createMlpDescriptorSet();
        createTimestampQueryPool();
        createCommandBuffers();
        createRecordingWorkers();  // per-worker command pools + secondary command buffers + threads
        createSyncObjects();

        // Step 18: bring the audio engine up once the Vulkan device is ready.
        audio_init(&audioEngineMember_);
    }

    // Step 2: instance + list instance layers.
    void createInstance() {
        uint32_t loaderVersion = 0;
        if (vkEnumerateInstanceVersion(&loaderVersion) == VK_SUCCESS) {
            std::cout << "Vulkan loader version: " << versionString(loaderVersion) << "\n";
        }

        uint32_t layerCount = 0;
        check(vkEnumerateInstanceLayerProperties(&layerCount, nullptr),
              "vkEnumerateInstanceLayerProperties");
        std::vector<VkLayerProperties> availableLayers(layerCount);
        check(vkEnumerateInstanceLayerProperties(&layerCount, availableLayers.data()),
              "vkEnumerateInstanceLayerProperties");

        std::cout << "\nInstance layers (" << layerCount << "):\n";
        for (const auto& layer : availableLayers) {
            std::cout << "  - " << layer.layerName << "  (spec "
                      << versionString(layer.specVersion) << ", impl "
                      << versionString(layer.implementationVersion) << ")\n";
        }

        useValidationLayers_ = kEnableValidationLayers;
        if (useValidationLayers_) {
            const bool found = std::any_of(
                availableLayers.begin(), availableLayers.end(), [](const VkLayerProperties& layer) {
                    return std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0;
                });
            if (!found) {
                std::cerr << "\nWARNING: VK_LAYER_KHRONOS_validation was not found.\n"
                             "         Validation is disabled for this run.\n"
                             "         MSYS2: set VK_LAYER_PATH to ucrt64/bin in your MSYS2 install\n"
                             "         Vulkan SDK: run from a Vulkan SDK environment.\n";
                useValidationLayers_ = false;
            }
        }

        const std::vector<const char*> extensions = getRequiredExtensions();
        std::cout << "\nInstance extensions (" << extensions.size() << "):\n";
        for (const char* extension : extensions) {
            std::cout << "  - " << extension << "\n";
        }

        VkApplicationInfo appInfo{};
        appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        appInfo.pApplicationName = "Vulkan Sprite";
        appInfo.applicationVersion = VK_MAKE_VERSION(1, 1, 0);
        appInfo.pEngineName = "None";
        appInfo.engineVersion = VK_MAKE_VERSION(1, 0, 0);
        appInfo.apiVersion = VK_API_VERSION_1_3;

        VkInstanceCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        createInfo.pApplicationInfo = &appInfo;
        createInfo.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
        createInfo.ppEnabledExtensionNames = extensions.data();

        VkDebugUtilsMessengerCreateInfoEXT debugCreateInfo{};
        if (useValidationLayers_) {
            createInfo.enabledLayerCount = static_cast<uint32_t>(kValidationLayers.size());
            createInfo.ppEnabledLayerNames = kValidationLayers.data();
            populateDebugMessengerCreateInfo(debugCreateInfo);
            createInfo.pNext = &debugCreateInfo;
            std::cout << "\nValidation layer enabled: VK_LAYER_KHRONOS_validation\n";
        }

        check(vkCreateInstance(&createInfo, nullptr, &instance_), "vkCreateInstance");
        std::cout << "VkInstance created.\n";
    }

    std::vector<const char*> getRequiredExtensions() const {
        uint32_t glfwExtensionCount = 0;
        const char** glfwExtensions = glfwGetRequiredInstanceExtensions(&glfwExtensionCount);
        if (glfwExtensions == nullptr) {
            throw std::runtime_error("glfwGetRequiredInstanceExtensions() returned null");
        }

        std::vector<const char*> extensions(glfwExtensions,
                                            glfwExtensions + glfwExtensionCount);
        if (useValidationLayers_) {
            extensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        }
        return extensions;
    }

    static void populateDebugMessengerCreateInfo(
        VkDebugUtilsMessengerCreateInfoEXT& createInfo) {
        createInfo = {};
        createInfo.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        createInfo.messageSeverity =
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        createInfo.messageType =
            VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        createInfo.pfnUserCallback = debugCallback;
    }

    void setupDebugMessenger() {
        if (!useValidationLayers_) {
            return;
        }

        auto createMessenger = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance_, "vkCreateDebugUtilsMessengerEXT"));
        destroyDebugUtilsMessenger_ = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance_, "vkDestroyDebugUtilsMessengerEXT"));
        if (createMessenger == nullptr || destroyDebugUtilsMessenger_ == nullptr) {
            std::cerr << "WARNING: debug messenger functions are not available.\n";
            return;
        }

        VkDebugUtilsMessengerCreateInfoEXT createInfo{};
        populateDebugMessengerCreateInfo(createInfo);
        check(createMessenger(instance_, &createInfo, nullptr, &debugMessenger_),
              "vkCreateDebugUtilsMessengerEXT");
        std::cout << "Debug messenger created.\n";
    }

    // Step 5 (surface): GLFW owns the Win32 window, Vulkan gets a VkSurfaceKHR.
    void createSurface() {
        check(glfwCreateWindowSurface(instance_, window_, nullptr, &surface_),
              "glfwCreateWindowSurface");
        std::cout << "VkSurfaceKHR created from GLFW window.\n";
    }

    // Step 3: enumerate devices, print details, pick the best usable one.
    void pickPhysicalDevice() {
        uint32_t deviceCount = 0;
        check(vkEnumeratePhysicalDevices(instance_, &deviceCount, nullptr),
              "vkEnumeratePhysicalDevices");
        if (deviceCount == 0) {
            throw std::runtime_error("No Vulkan-capable physical device found");
        }

        std::vector<VkPhysicalDevice> devices(deviceCount);
        check(vkEnumeratePhysicalDevices(instance_, &deviceCount, devices.data()),
              "vkEnumeratePhysicalDevices");

        std::cout << "\nPhysical devices (" << deviceCount << "):\n";
        VkPhysicalDevice bestDevice = VK_NULL_HANDLE;
        int bestScore = -1;

        for (size_t i = 0; i < devices.size(); ++i) {
            VkPhysicalDeviceProperties properties{};
            vkGetPhysicalDeviceProperties(devices[i], &properties);

            std::cout << "  [" << i << "] " << properties.deviceName << "\n";
            std::cout << "      type        : " << deviceTypeString(properties.deviceType) << "\n";
            std::cout << "      apiVersion  : " << versionString(properties.apiVersion) << "\n";
            std::cout << "      driver      : 0x" << std::hex << properties.driverVersion
                      << std::dec << " (vendor 0x" << std::hex << properties.vendorID
                      << ", device 0x" << properties.deviceID << std::dec << ")\n";

            const QueueFamilyIndices indices = findQueueFamilies(devices[i], true);
            const bool hasSwapchain =
                deviceExtensionSupported(devices[i], VK_KHR_SWAPCHAIN_EXTENSION_NAME);
            std::cout << "      swapchain   : " << (hasSwapchain ? "yes" : "no") << "\n";

            if (!indices.complete() || !hasSwapchain) {
                std::cout << "      -> skipped (needs graphics + present + swapchain)\n";
                continue;
            }

            // Preference order: discrete GPU over integrated, then the newest
            // Vulkan API the device reports. No vendor/model specific bonus.
            int score = 100;
            if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                score += 100;
            }
            if (properties.apiVersion >= VK_API_VERSION_1_3) {
                score += 10;
            }
            std::cout << "      -> usable, score = " << score << "\n";

            if (score > bestScore) {
                bestScore = score;
                bestDevice = devices[i];
            }
        }

        if (bestDevice == VK_NULL_HANDLE) {
            throw std::runtime_error(
                "No physical device supports graphics + present + swapchain");
        }

        physicalDevice_ = bestDevice;
        queueFamilies_ = findQueueFamilies(physicalDevice_, false);

        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(physicalDevice_, &properties);
        std::cout << "\nSelected physical device: " << properties.deviceName << "\n";
        std::cout << "  graphics queue family = " << *queueFamilies_.graphics << "\n";
        std::cout << "  present  queue family = " << *queueFamilies_.present << "\n";
    }

    QueueFamilyIndices findQueueFamilies(VkPhysicalDevice device, bool verbose) const {
        QueueFamilyIndices indices;

        uint32_t familyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(device, &familyCount, nullptr);
        std::vector<VkQueueFamilyProperties> families(familyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(device, &familyCount, families.data());

        for (uint32_t i = 0; i < familyCount; ++i) {
            VkBool32 presentSupport = VK_FALSE;
            if (surface_ != VK_NULL_HANDLE) {
                check(vkGetPhysicalDeviceSurfaceSupportKHR(device, i, surface_,
                                                           &presentSupport),
                      "vkGetPhysicalDeviceSurfaceSupportKHR");
            }

            if (verbose) {
                std::cout << "      queue family " << i << ": count = "
                          << families[i].queueCount
                          << ", flags = " << queueFlagsString(families[i].queueFlags)
                          << ", present = " << (presentSupport == VK_TRUE ? "yes" : "no")
                          << "\n";
            }

            if ((families[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0 &&
                !indices.graphics.has_value()) {
                indices.graphics = i;
            }
            if (presentSupport == VK_TRUE && !indices.present.has_value()) {
                indices.present = i;
            }
        }

        return indices;
    }

    static bool deviceExtensionSupported(VkPhysicalDevice device, const char* name) {
        uint32_t extensionCount = 0;
        vkEnumerateDeviceExtensionProperties(device, nullptr, &extensionCount, nullptr);
        std::vector<VkExtensionProperties> extensions(extensionCount);
        vkEnumerateDeviceExtensionProperties(device, nullptr, &extensionCount,
                                             extensions.data());
        return std::any_of(extensions.begin(), extensions.end(),
                           [name](const VkExtensionProperties& extension) {
                               return std::strcmp(extension.extensionName, name) == 0;
                           });
    }

    // Step 4: logical device with one graphics queue and one present queue.
    void createLogicalDevice() {
        std::set<uint32_t> uniqueFamilies = {
            *queueFamilies_.graphics,
            *queueFamilies_.present,
        };

        const float priority = 1.0f;
        std::vector<VkDeviceQueueCreateInfo> queueCreateInfos;
        queueCreateInfos.reserve(uniqueFamilies.size());
        for (uint32_t family : uniqueFamilies) {
            VkDeviceQueueCreateInfo queueCreateInfo{};
            queueCreateInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
            queueCreateInfo.queueFamilyIndex = family;
            queueCreateInfo.queueCount = 1;
            queueCreateInfo.pQueuePriorities = &priority;
            queueCreateInfos.push_back(queueCreateInfo);
        }

        // Bindless textures need descriptor indexing: a runtime-sized sampler2D[]
        // array, non-uniform indexing of sampled images and partially bound
        // descriptor arrays (unused slots stay unbound).
        // Ray tracing (ray query) needs VK_KHR_acceleration_structure +
        // VK_KHR_ray_query + bufferDeviceAddress + deferred host operations.
        // Step 14: probe Vulkan 1.3 features (dynamicRendering, synchronization2)
        VkPhysicalDeviceVulkan13Features supported13{};
        supported13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        VkPhysicalDeviceVulkan12Features supported12{};
        supported12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        supported12.pNext = &supported13;
        VkPhysicalDeviceRayTracingPipelineFeaturesKHR supportedRtp{};
        supportedRtp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR;
        supportedRtp.pNext = &supported12;
        VkPhysicalDeviceRayQueryFeaturesKHR supportedRq{};
        supportedRq.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
        supportedRq.pNext = &supportedRtp;
        VkPhysicalDeviceAccelerationStructureFeaturesKHR supportedAs{};
        supportedAs.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
        supportedAs.pNext = &supportedRq;
        // Step 11 probe: VK_EXT_descriptor_buffer availability is logged only
        // (no descriptor-buffer implementation in this step).
        VkPhysicalDeviceDescriptorBufferFeaturesEXT supportedDescriptorBuffer{};
        supportedDescriptorBuffer.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT;
        supportedDescriptorBuffer.pNext = &supportedAs;
        VkPhysicalDeviceMeshShaderFeaturesEXT supportedMesh{};
        supportedMesh.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;
        supportedMesh.pNext = &supportedDescriptorBuffer;
        VkPhysicalDeviceFeatures2 supported2{};
        supported2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        supported2.pNext = &supportedMesh;
        vkGetPhysicalDeviceFeatures2(physicalDevice_, &supported2);

        std::cout << "\nVulkan 1.3 features:\n"
                  << "  dynamicRendering      = " << supported13.dynamicRendering << "\n"
                  << "  synchronization2      = " << supported13.synchronization2 << "\n";
        if (!supported13.dynamicRendering || !supported13.synchronization2) {
            throw std::runtime_error(
                "Device does not support Vulkan 1.3 dynamicRendering or synchronization2 "
                "(required for Step 14)");
        }

        std::cout << "\nDescriptor indexing (bindless) support:\n"
                  << "  descriptorIndexing                        = "
                  << supported12.descriptorIndexing << "\n"
                  << "  runtimeDescriptorArray                    = "
                  << supported12.runtimeDescriptorArray << "\n"
                  << "  shaderSampledImageArrayNonUniformIndexing = "
                  << supported12.shaderSampledImageArrayNonUniformIndexing << "\n"
                  << "  descriptorBindingPartiallyBound           = "
                  << supported12.descriptorBindingPartiallyBound << "\n";

        if (!supported12.descriptorIndexing ||
            !supported12.runtimeDescriptorArray ||
            !supported12.shaderSampledImageArrayNonUniformIndexing ||
            !supported12.descriptorBindingPartiallyBound) {
            throw std::runtime_error(
                "Device does not support the descriptor indexing features required "
                "for bindless textures");
        }

        const bool rtExtensions =
            deviceExtensionSupported(physicalDevice_,
                                     VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
            deviceExtensionSupported(physicalDevice_, VK_KHR_RAY_QUERY_EXTENSION_NAME) &&
            deviceExtensionSupported(physicalDevice_,
                                     VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME) &&
            deviceExtensionSupported(physicalDevice_,
                                     VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);
        std::cout << "\nRay tracing support (VK_KHR_ray_query):\n"
                  << "  VK_KHR_acceleration_structure        = "
                  << deviceExtensionSupported(
                         physicalDevice_, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME)
                  << "\n"
                  << "  VK_KHR_ray_query                     = "
                  << deviceExtensionSupported(physicalDevice_, VK_KHR_RAY_QUERY_EXTENSION_NAME)
                  << "\n"
                  << "  VK_KHR_deferred_host_operations      = "
                  << deviceExtensionSupported(physicalDevice_,
                                             VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME)
                  << "\n"
                  << "  VK_KHR_buffer_device_address         = "
                  << deviceExtensionSupported(physicalDevice_,
                                             VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME)
                  << "\n"
                  << "  accelerationStructure (feature)      = "
                  << supportedAs.accelerationStructure << "\n"
                  << "  rayQuery (feature)                   = " << supportedRq.rayQuery << "\n"
                  << "  bufferDeviceAddress (Vulkan 1.2)     = "
                  << supported12.bufferDeviceAddress << "\n"
                  << "  rayTracingPipeline (feature)         = "
                  << supportedRtp.rayTracingPipeline
                  << " (not required: inline ray query path)\n"
                  << "  VK_EXT_descriptor_buffer (log only)  = "
                  << (deviceExtensionSupported(physicalDevice_,
                                              VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME)
                          ? "available"
                          : "unavailable")
                  << " (feature=" << supportedDescriptorBuffer.descriptorBuffer
                  << ", not enabled/used)\n";

        if (!rtExtensions || !supportedAs.accelerationStructure || !supportedRq.rayQuery ||
            !supported12.bufferDeviceAddress) {
            throw std::runtime_error(
                "Device does not support VK_KHR_ray_query + VK_KHR_acceleration_structure "
                "requirements");
        }

        // Step 8: probe VK_EXT_mesh_shader (taskShader + meshShader are both
        // required for the particle task/mesh pipeline). If the extension or a
        // feature is missing, fall back to the legacy particle.vert instanced
        // pipeline instead of pretending mesh shaders are active.
        const bool meshExtension =
            deviceExtensionSupported(physicalDevice_, VK_EXT_MESH_SHADER_EXTENSION_NAME);
        VkPhysicalDeviceMeshShaderPropertiesEXT meshProps{};
        meshProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 meshDeviceProps{};
        meshDeviceProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        meshDeviceProps.pNext = &meshProps;
        vkGetPhysicalDeviceProperties2(physicalDevice_, &meshDeviceProps);

        meshShaderAvailable_ = meshExtension && supportedMesh.taskShader &&
                               supportedMesh.meshShader;
        useMeshParticles_ = meshShaderAvailable_ && !forceLegacyParticles_;
        // Step 9: the decorative entities are drawn by the entity.task +
        // entity.mesh indirect pipeline, so VK_EXT_mesh_shader is required even
        // when --legacy-particles selects the old particle.vert path.
        if (!meshShaderAvailable_) {
            throw std::runtime_error(
                "Step 9 requires VK_EXT_mesh_shader with taskShader + meshShader for the "
                "GPU-driven entity pipeline");
        }
        std::cout << "\nMesh shader support (VK_EXT_mesh_shader):\n"
                  << "  VK_EXT_mesh_shader                   = " << meshExtension << "\n"
                  << "  taskShader (feature)                 = " << supportedMesh.taskShader << "\n"
                  << "  meshShader (feature)                 = " << supportedMesh.meshShader << "\n"
                  << "  multiviewMeshShader                  = "
                  << supportedMesh.multiviewMeshShader << "\n"
                  << "  primitiveFragmentShadingRateMeshShader = "
                  << supportedMesh.primitiveFragmentShadingRateMeshShader << "\n"
                  << "  meshShaderQueries                    = " << supportedMesh.meshShaderQueries
                  << "\n"
                  << "  maxTaskWorkGroupInvocations          = "
                  << meshProps.maxTaskWorkGroupInvocations << "\n"
                  << "  maxTaskWorkGroupCount                = ["
                  << meshProps.maxTaskWorkGroupCount[0] << ", "
                  << meshProps.maxTaskWorkGroupCount[1] << ", "
                  << meshProps.maxTaskWorkGroupCount[2] << "]\n"
                  << "  maxTaskPayloadSize                   = " << meshProps.maxTaskPayloadSize
                  << " bytes\n"
                  << "  maxMeshWorkGroupInvocations          = "
                  << meshProps.maxMeshWorkGroupInvocations << "\n"
                  << "  maxMeshOutputVertices                = " << meshProps.maxMeshOutputVertices
                  << "\n"
                  << "  maxMeshOutputPrimitives              = "
                  << meshProps.maxMeshOutputPrimitives << "\n"
                  << "  maxMeshOutputMemorySize              = "
                  << meshProps.maxMeshOutputMemorySize << " bytes\n"
                  << "  maxMeshPayloadAndSharedMemorySize    = "
                  << meshProps.maxMeshPayloadAndSharedMemorySize << " bytes\n"
                  << "  particle budget                      = 1 task workgroup -> "
                  << particleMeshWorkgroups_ << " mesh workgroups, "
                  << kParticleMeshInvocations << " invocations x 4 vertices = "
                  << (kParticleMeshInvocations * 4) << " vertices, "
                  << (kParticleMeshInvocations * 2) << " triangles per workgroup\n";
        if (meshProps.maxMeshWorkGroupInvocations < kParticleMeshInvocations ||
            meshProps.maxMeshOutputVertices < kParticleMeshInvocations * 4 ||
            meshProps.maxMeshOutputPrimitives < kParticleMeshInvocations * 2 ||
            meshProps.maxMeshWorkGroupInvocations < kDecorativeBatchSize ||
            meshProps.maxMeshOutputVertices < kDecorativeBatchSize * 4 ||
            meshProps.maxMeshOutputPrimitives < kDecorativeBatchSize * 2) {
            throw std::runtime_error(
                "VK_EXT_mesh_shader limits are too small for the 64-entity mesh batches");
        }
        std::cout << "  -> taskShader + meshShader available: entity.task + entity.mesh "
                     "indirect pipeline ENABLED ("
                  << entityCount_ << " GPU-driven decorative entities, "
                  << kDecorativeBatchSize << " per mesh workgroup); particle.task + "
                     "particle.mesh pipeline "
                  << (useMeshParticles_ ? "ENABLED"
                                        : "replaced by legacy particle.vert (--legacy-particles)")
                  << ".\n";

        VkPhysicalDeviceMeshShaderFeaturesEXT enabledMesh{};
        enabledMesh.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT;
        enabledMesh.taskShader = VK_TRUE;
        enabledMesh.meshShader = VK_TRUE;

        // Step 13b: descriptor buffer features
        VkPhysicalDeviceDescriptorBufferFeaturesEXT enabledDescriptorBuffer{};
        enabledDescriptorBuffer.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT;
        enabledDescriptorBuffer.descriptorBuffer = VK_TRUE;
        enabledDescriptorBuffer.pNext = &enabledMesh;

        VkPhysicalDeviceAccelerationStructureFeaturesKHR enabledAs{};
        enabledAs.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
        enabledAs.accelerationStructure = VK_TRUE;
        enabledAs.pNext = useDescriptorBuffer_ ? static_cast<void*>(&enabledDescriptorBuffer) : static_cast<void*>(&enabledMesh);

        VkPhysicalDeviceRayQueryFeaturesKHR enabledRq{};
        enabledRq.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
        enabledRq.rayQuery = VK_TRUE;
        enabledRq.pNext = &enabledAs;

        VkPhysicalDeviceVulkan13Features enabled13{};
        enabled13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        enabled13.dynamicRendering = VK_TRUE;
        enabled13.synchronization2 = VK_TRUE;
        enabled13.pNext = &enabledRq;

        VkPhysicalDeviceVulkan12Features enabled12{};
        enabled12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        enabled12.descriptorIndexing = VK_TRUE;
        enabled12.runtimeDescriptorArray = VK_TRUE;
        enabled12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
        enabled12.descriptorBindingPartiallyBound = VK_TRUE;
        enabled12.bufferDeviceAddress = VK_TRUE;
        enabled12.timelineSemaphore = VK_TRUE;  // Step 10: timeline semaphore (Vulkan 1.2 feature)
        enabled12.pNext = &enabled13;

        VkPhysicalDeviceFeatures2 enabledFeatures{};
        enabledFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        enabledFeatures.pNext = &enabled12;

        std::vector<const char*> deviceExtensions = {
            VK_KHR_SWAPCHAIN_EXTENSION_NAME,
            VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
            VK_KHR_RAY_QUERY_EXTENSION_NAME,
            VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
            VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME,
            VK_EXT_MESH_SHADER_EXTENSION_NAME,  // Step 9: always enabled (entity pipeline)
            VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME,  // Step 10: timeline semaphore
            VK_EXT_MEMORY_BUDGET_EXTENSION_NAME,  // Step 13a: memory budget
        };
        // Step 13b: experimental descriptor buffer for UBO+TLAS
        if (useDescriptorBuffer_) {
            if (deviceExtensionSupported(physicalDevice_, VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME)) {
                deviceExtensions.push_back(VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME);
                std::cout << "VK_EXT_descriptor_buffer: enabled\n";
            } else {
                std::cout << "VK_EXT_descriptor_buffer: not supported, falling back to descriptor sets\n";
                useDescriptorBuffer_ = false;
            }
        }

        VkDeviceCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        createInfo.pNext = &enabledFeatures;
        createInfo.queueCreateInfoCount =
            static_cast<uint32_t>(queueCreateInfos.size());
        createInfo.pQueueCreateInfos = queueCreateInfos.data();
        createInfo.pEnabledFeatures = nullptr;  // features are passed via enabledFeatures
        createInfo.enabledExtensionCount =
            static_cast<uint32_t>(deviceExtensions.size());
        createInfo.ppEnabledExtensionNames = deviceExtensions.data();

        check(vkCreateDevice(physicalDevice_, &createInfo, nullptr, &device_),
              "vkCreateDevice");

        vkGetDeviceQueue(device_, *queueFamilies_.graphics, 0, &graphicsQueue_);
        vkGetDeviceQueue(device_, *queueFamilies_.present, 0, &presentQueue_);

        std::cout << "VkDevice created with VK_KHR_swapchain + descriptor indexing "
                     "(bindless textures) + VK_KHR_acceleration_structure + "
                     "VK_KHR_ray_query + VK_KHR_buffer_device_address + "
                     "VK_EXT_mesh_shader (taskShader + meshShader"
                  << (useMeshParticles_ ? ", particles task+mesh"
                                        : ", particles legacy via --legacy-particles")
                  << "; entity task+mesh always active)"
                  << " + VK_KHR_timeline_semaphore"
                  << " + VK_EXT_memory_budget"
                  << "; queues retrieved.\n";

        loadRayTracingFunctions();
        loadMeshShaderFunctions();
    }

    // Step 8: resolve vkCmdDrawMeshTasksEXT through vkGetDeviceProcAddr (the
    // VK_EXT_mesh_shader entry point is not statically imported).
    void loadMeshShaderFunctions() {
        cmdDrawMeshTasks_ = reinterpret_cast<PFN_vkCmdDrawMeshTasksEXT>(
            vkGetDeviceProcAddr(device_, "vkCmdDrawMeshTasksEXT"));
        cmdDrawMeshTasksIndirect_ = reinterpret_cast<PFN_vkCmdDrawMeshTasksIndirectEXT>(
            vkGetDeviceProcAddr(device_, "vkCmdDrawMeshTasksIndirectEXT"));
        std::cout << "Mesh shader functions via vkGetDeviceProcAddr:\n"
                  << "  vkCmdDrawMeshTasksEXT         = "
                  << (cmdDrawMeshTasks_ != nullptr ? "loaded" : "NULL") << "\n"
                  << "  vkCmdDrawMeshTasksIndirectEXT = "
                  << (cmdDrawMeshTasksIndirect_ != nullptr ? "loaded" : "NULL") << "\n";
        if (cmdDrawMeshTasks_ == nullptr || cmdDrawMeshTasksIndirect_ == nullptr) {
            throw std::runtime_error(
                "vkCmdDrawMeshTasksEXT / vkCmdDrawMeshTasksIndirectEXT is null although "
                "VK_EXT_mesh_shader was enabled");
        }
    }

    // Resolve the ray tracing / acceleration structure entry points through
    // vkGetDeviceProcAddr (the KHR RT functions are not statically imported).
    void loadRayTracingFunctions() {
        auto load = [this](const char* name) {
            return vkGetDeviceProcAddr(device_, name);
        };
        rt_.createAccelerationStructure =
            reinterpret_cast<PFN_vkCreateAccelerationStructureKHR>(
                load("vkCreateAccelerationStructureKHR"));
        rt_.destroyAccelerationStructure =
            reinterpret_cast<PFN_vkDestroyAccelerationStructureKHR>(
                load("vkDestroyAccelerationStructureKHR"));
        rt_.getBuildSizes = reinterpret_cast<PFN_vkGetAccelerationStructureBuildSizesKHR>(
            load("vkGetAccelerationStructureBuildSizesKHR"));
        rt_.cmdBuildAccelerationStructures =
            reinterpret_cast<PFN_vkCmdBuildAccelerationStructuresKHR>(
                load("vkCmdBuildAccelerationStructuresKHR"));
        rt_.getAccelerationStructureDeviceAddress =
            reinterpret_cast<PFN_vkGetAccelerationStructureDeviceAddressKHR>(
                load("vkGetAccelerationStructureDeviceAddressKHR"));
        rt_.getBufferDeviceAddress =
            reinterpret_cast<PFN_vkGetBufferDeviceAddress>(load("vkGetBufferDeviceAddress"));
        rt_.createRayTracingPipelines = reinterpret_cast<PFN_vkCreateRayTracingPipelinesKHR>(
            load("vkCreateRayTracingPipelinesKHR"));
        rt_.cmdTraceRays =
            reinterpret_cast<PFN_vkCmdTraceRaysKHR>(load("vkCmdTraceRaysKHR"));

        const bool coreOk = rt_.createAccelerationStructure != nullptr &&
                            rt_.destroyAccelerationStructure != nullptr &&
                            rt_.getBuildSizes != nullptr &&
                            rt_.cmdBuildAccelerationStructures != nullptr &&
                            rt_.getAccelerationStructureDeviceAddress != nullptr &&
                            rt_.getBufferDeviceAddress != nullptr;
        std::cout << "Ray tracing functions via vkGetDeviceProcAddr:\n"
                  << "  vkCreateAccelerationStructureKHR        = "
                  << (rt_.createAccelerationStructure != nullptr) << "\n"
                  << "  vkCmdBuildAccelerationStructuresKHR     = "
                  << (rt_.cmdBuildAccelerationStructures != nullptr) << "\n"
                  << "  vkGetAccelerationStructureBuildSizesKHR = "
                  << (rt_.getBuildSizes != nullptr) << "\n"
                  << "  vkGetAccelerationStructureDeviceAddressKHR = "
                  << (rt_.getAccelerationStructureDeviceAddress != nullptr) << "\n"
                  << "  vkGetBufferDeviceAddress                = "
                  << (rt_.getBufferDeviceAddress != nullptr) << "\n";
        if (!coreOk) {
            throw std::runtime_error(
                "Failed to resolve VK_KHR_acceleration_structure / ray query entry points");
        }
        rt_.rayTracingPipelineAvailable =
            rt_.createRayTracingPipelines != nullptr && rt_.cmdTraceRays != nullptr;
        std::cout << "  vkCreateRayTracingPipelinesKHR / vkCmdTraceRaysKHR = "
                  << (rt_.rayTracingPipelineAvailable ? "available (unused)" : "unavailable")
                  << "\n";
    }

    // Step 6: swapchain with B8G8R8A8_SRGB and FIFO.
    void createSwapchain() {
        const SwapchainSupportDetails support = querySwapchainSupport(physicalDevice_);

        std::cout << "\nSurface capabilities:\n";
        std::cout << "  minImageCount = " << support.capabilities.minImageCount
                  << ", maxImageCount = " << support.capabilities.maxImageCount << "\n";
        std::cout << "  currentExtent = " << support.capabilities.currentExtent.width
                  << "x" << support.capabilities.currentExtent.height << "\n";
        std::cout << "  supportedCompositeAlpha = 0x" << std::hex
                  << support.capabilities.supportedCompositeAlpha << std::dec << "\n";

        const VkSurfaceFormatKHR surfaceFormat = chooseSwapSurfaceFormat(support.formats);
        const VkPresentModeKHR presentMode = chooseSwapPresentMode(support.presentModes);
        const VkExtent2D extent = chooseSwapExtent(support.capabilities);

        uint32_t imageCount = support.capabilities.minImageCount + 1;
        if (support.capabilities.maxImageCount > 0 &&
            imageCount > support.capabilities.maxImageCount) {
            imageCount = support.capabilities.maxImageCount;
        }

        VkSwapchainCreateInfoKHR createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
        createInfo.surface = surface_;
        createInfo.minImageCount = imageCount;
        createInfo.imageFormat = surfaceFormat.format;
        createInfo.imageColorSpace = surfaceFormat.colorSpace;
        createInfo.imageExtent = extent;
        createInfo.imageArrayLayers = 1;
        createInfo.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

        const uint32_t queueFamilyIndices[] = {
            *queueFamilies_.graphics,
            *queueFamilies_.present,
        };
        if (queueFamilyIndices[0] != queueFamilyIndices[1]) {
            createInfo.imageSharingMode = VK_SHARING_MODE_CONCURRENT;
            createInfo.queueFamilyIndexCount = 2;
            createInfo.pQueueFamilyIndices = queueFamilyIndices;
        } else {
            createInfo.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        }

        createInfo.preTransform = support.capabilities.currentTransform;
        createInfo.compositeAlpha = chooseCompositeAlpha(support.capabilities);
        createInfo.presentMode = presentMode;
        createInfo.clipped = VK_TRUE;
        createInfo.oldSwapchain = VK_NULL_HANDLE;

        check(vkCreateSwapchainKHR(device_, &createInfo, nullptr, &swapchain_),
              "vkCreateSwapchainKHR");

        uint32_t swapchainImageCount = 0;
        check(vkGetSwapchainImagesKHR(device_, swapchain_, &swapchainImageCount, nullptr),
              "vkGetSwapchainImagesKHR");
        swapchainImages_.resize(swapchainImageCount);
        check(vkGetSwapchainImagesKHR(device_, swapchain_, &swapchainImageCount,
                                      swapchainImages_.data()),
              "vkGetSwapchainImagesKHR");

        swapchainFormat_ = surfaceFormat.format;
        swapchainExtent_ = extent;

        std::cout << "Swapchain created: " << swapchainImageCount << " images, "
                  << formatName(swapchainFormat_) << " ("
                  << static_cast<int>(swapchainFormat_) << "), "
                  << presentModeName(presentMode) << ", "
                  << swapchainExtent_.width << "x" << swapchainExtent_.height << "\n";
    }

    static VkSurfaceFormatKHR chooseSwapSurfaceFormat(
        const std::vector<VkSurfaceFormatKHR>& formats) {
        if (formats.empty()) {
            throw std::runtime_error("Surface reports no formats");
        }
        for (const auto& format : formats) {
            if (format.format == VK_FORMAT_B8G8R8A8_SRGB &&
                format.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                return format;
            }
        }
        std::cerr << "WARNING: B8G8R8A8_SRGB is not available; using "
                  << formatName(formats.front().format) << ".\n";
        return formats.front();
    }

    VkPresentModeKHR chooseSwapPresentMode(
        const std::vector<VkPresentModeKHR>& presentModes) const {
        if (noVsync_) {
            // Prefer MAILBOX (triple buffering, low latency) then IMMEDIATE (no sync)
            for (VkPresentModeKHR mode : presentModes) {
                if (mode == VK_PRESENT_MODE_MAILBOX_KHR) {
                    std::cout << "  Present mode: MAILBOX (--no-vsync)\n";
                    return mode;
                }
            }
            for (VkPresentModeKHR mode : presentModes) {
                if (mode == VK_PRESENT_MODE_IMMEDIATE_KHR) {
                    std::cout << "  Present mode: IMMEDIATE (--no-vsync)\n";
                    return mode;
                }
            }
            std::cout << "  WARNING: MAILBOX/IMMEDIATE not supported, falling back to FIFO\n";
        }
        // Default: FIFO (vsync)
        for (VkPresentModeKHR mode : presentModes) {
            if (mode == VK_PRESENT_MODE_FIFO_KHR) {
                if (noVsync_) {
                    std::cout << "  WARNING: MAILBOX/IMMEDIATE not supported, using FIFO\n";
                }
                return mode;
            }
        }
        return VK_PRESENT_MODE_FIFO_KHR;
    }

    static VkCompositeAlphaFlagBitsKHR chooseCompositeAlpha(
        const VkSurfaceCapabilitiesKHR& capabilities) {
        const VkCompositeAlphaFlagBitsKHR candidates[] = {
            VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
            VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR,
            VK_COMPOSITE_ALPHA_PRE_MULTIPLIED_BIT_KHR,
            VK_COMPOSITE_ALPHA_POST_MULTIPLIED_BIT_KHR,
        };
        for (VkCompositeAlphaFlagBitsKHR candidate : candidates) {
            if ((capabilities.supportedCompositeAlpha & candidate) != 0) {
                return candidate;
            }
        }
        return VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    }

    VkExtent2D chooseSwapExtent(const VkSurfaceCapabilitiesKHR& capabilities) const {
        if (capabilities.currentExtent.width !=
            std::numeric_limits<uint32_t>::max()) {
            return capabilities.currentExtent;
        }

        int width = 0;
        int height = 0;
        glfwGetFramebufferSize(window_, &width, &height);

        VkExtent2D actualExtent = {
            static_cast<uint32_t>(std::max(width, 1)),
            static_cast<uint32_t>(std::max(height, 1)),
        };
        actualExtent.width = std::clamp(actualExtent.width,
                                        capabilities.minImageExtent.width,
                                        capabilities.maxImageExtent.width);
        actualExtent.height = std::clamp(actualExtent.height,
                                         capabilities.minImageExtent.height,
                                         capabilities.maxImageExtent.height);
        return actualExtent;
    }

    SwapchainSupportDetails querySwapchainSupport(VkPhysicalDevice device) const {
        SwapchainSupportDetails details;
        check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device, surface_,
                                                        &details.capabilities),
              "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");

        uint32_t formatCount = 0;
        check(vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface_, &formatCount, nullptr),
              "vkGetPhysicalDeviceSurfaceFormatsKHR");
        details.formats.resize(formatCount);
        if (formatCount > 0) {
            check(vkGetPhysicalDeviceSurfaceFormatsKHR(device, surface_, &formatCount,
                                                       details.formats.data()),
                  "vkGetPhysicalDeviceSurfaceFormatsKHR");
        }

        uint32_t presentModeCount = 0;
        check(vkGetPhysicalDeviceSurfacePresentModesKHR(device, surface_,
                                                        &presentModeCount, nullptr),
              "vkGetPhysicalDeviceSurfacePresentModesKHR");
        details.presentModes.resize(presentModeCount);
        if (presentModeCount > 0) {
            check(vkGetPhysicalDeviceSurfacePresentModesKHR(
                      device, surface_, &presentModeCount, details.presentModes.data()),
                  "vkGetPhysicalDeviceSurfacePresentModesKHR");
        }
        return details;
    }

    void createImageViews() {
        swapchainImageViews_.resize(swapchainImages_.size());
        for (size_t i = 0; i < swapchainImages_.size(); ++i) {
            VkImageViewCreateInfo createInfo{};
            createInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            createInfo.image = swapchainImages_[i];
            createInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
            createInfo.format = swapchainFormat_;
            createInfo.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
            createInfo.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
            createInfo.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
            createInfo.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
            createInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            createInfo.subresourceRange.baseMipLevel = 0;
            createInfo.subresourceRange.levelCount = 1;
            createInfo.subresourceRange.baseArrayLayer = 0;
            createInfo.subresourceRange.layerCount = 1;

            check(vkCreateImageView(device_, &createInfo, nullptr,
                                    &swapchainImageViews_[i]),
                  "vkCreateImageView");
        }
        std::cout << "Created " << swapchainImageViews_.size() << " image views.\n";
    }

    // Step 7: render pass that clears the swapchain image.
    // Step 14: dynamic rendering - no render pass needed
    void createRenderPass() {
        // Intentionally empty - using VK_KHR_dynamic_rendering instead
        std::cout << "Render pass skipped (using dynamic rendering).\n";
    }

    // Descriptor set layout shared by the graphics, background, particle, compute
    // and ray query shaders:
    //   binding 0 = camera UBO + orbiting light (vertex + fragment shaders)
    //   binding 1 = bindless combined image sampler array with kMaxTextures slots
    //               (fragment shader, runtime-sized sampler2D[], PARTIALLY_BOUND_BIT)
    //   binding 2 = particle storage buffer (compute shader writes, particle vertex
    //               shader reads; runtime particleCount_ x 32 bytes)
    //   binding 3 = top-level acceleration structure for VK_KHR_ray_query (sprite.frag,
    //               entity.frag, background.frag; one TLAS per frame in flight)
    //   binding 4 = Step 9 decorative entity SSBO (entityCount_ x EntityGPU, compute + mesh)
    //   binding 5 = Step 9 visible index list (compute writes, task + mesh read)
    //   binding 6 = Step 9 indirect draw args (visibleCount + mesh task args; compute
    //               writes, task reads, vkCmdDrawMeshTasksIndirectEXT consumes it)
    //   binding 7 = Step 9 gameplay entity SSBO (6 CPU-uploaded entities, compute read)
    //   binding 8 = Step 9 GPU-written TLAS instance buffer (6 + entityCount_ instances,
    //               compute writes; TLAS build consumes it through its device address)
    void createDescriptorSetLayout() {
        // Step 8/9: particle.mesh and entity.mesh read the camera UBO (binding 0),
        // so include MESH stage in those bindings. VK_EXT_mesh_shader is always
        // enabled in Step 9 (entity pipeline), particle.mesh is used when
        // useMeshParticles_ is active (legacy particles use VERTEX).
        const VkShaderStageFlags meshStage = VK_SHADER_STAGE_MESH_BIT_EXT;
        const VkShaderStageFlags particleMeshStage =
            useMeshParticles_ ? VK_SHADER_STAGE_MESH_BIT_EXT : 0;

        VkDescriptorSetLayoutBinding uboBinding{};
        uboBinding.binding = 0;
        uboBinding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        uboBinding.descriptorCount = 1;
        uboBinding.stageFlags =
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT | meshStage;

        VkDescriptorSetLayoutBinding textureBinding{};
        textureBinding.binding = 1;
        textureBinding.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        textureBinding.descriptorCount = kMaxTextures;  // maximum size of textures[]
        textureBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutBinding particleBinding{};
        particleBinding.binding = 2;
        particleBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        particleBinding.descriptorCount = 1;
        particleBinding.stageFlags =
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT | particleMeshStage;

        VkDescriptorSetLayoutBinding tlasBinding{};
        tlasBinding.binding = 3;
        tlasBinding.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        tlasBinding.descriptorCount = 1;
        tlasBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutBinding entityBinding{};
        entityBinding.binding = 4;
        entityBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        entityBinding.descriptorCount = 1;
        // Step 11: FRAGMENT_BIT lets floor reflections read textureIndex/flags of a
        // hit decorative entity through its instanceCustomIndex.
        entityBinding.stageFlags =
            VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_MESH_BIT_EXT |
            VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutBinding visibleBinding{};
        visibleBinding.binding = 5;
        visibleBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        visibleBinding.descriptorCount = 1;
        visibleBinding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT |
                                    VK_SHADER_STAGE_TASK_BIT_EXT |
                                    VK_SHADER_STAGE_MESH_BIT_EXT;

        VkDescriptorSetLayoutBinding indirectBinding{};
        indirectBinding.binding = 6;
        indirectBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        indirectBinding.descriptorCount = 1;
        indirectBinding.stageFlags =
            VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_TASK_BIT_EXT;

        VkDescriptorSetLayoutBinding gameplayBinding{};
        gameplayBinding.binding = 7;
        gameplayBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        gameplayBinding.descriptorCount = 1;
        gameplayBinding.stageFlags =
            VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

        VkDescriptorSetLayoutBinding tlasInstancesBinding{};
        tlasInstancesBinding.binding = 8;
        tlasInstancesBinding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        tlasInstancesBinding.descriptorCount = 1;
        tlasInstancesBinding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;

        const VkDescriptorSetLayoutBinding bindings[] = {
            uboBinding, textureBinding, particleBinding, tlasBinding,
            entityBinding, visibleBinding, indirectBinding, gameplayBinding,
            tlasInstancesBinding,
        };
        const VkDescriptorBindingFlags bindingFlags[] = {
            0,
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
            0, 0, 0, 0, 0, 0, 0,
        };
        VkDescriptorSetLayoutBindingFlagsCreateInfo bindingFlagsInfo{};
        bindingFlagsInfo.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        bindingFlagsInfo.bindingCount = static_cast<uint32_t>(std::size(bindings));
        bindingFlagsInfo.pBindingFlags = bindingFlags;

        VkDescriptorSetLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layoutInfo.pNext = &bindingFlagsInfo;
        layoutInfo.bindingCount = static_cast<uint32_t>(std::size(bindings));
        layoutInfo.pBindings = bindings;

        check(vkCreateDescriptorSetLayout(device_, &layoutInfo, nullptr,
                                          &descriptorSetLayout_),
              "vkCreateDescriptorSetLayout");
        std::cout << "Descriptor set layout created (9 bindings: 0 camera UBO (vertex+fragment+mesh), "
                     "1 bindless sampler2D["
                  << kMaxTextures
                  << "] (PARTIALLY_BOUND_BIT), 2 particle SSBO (vertex+compute"
                  << (useMeshParticles_ ? "+mesh" : "")
                  << "), 3 TLAS (fragment), 4 entity SSBO (compute+mesh+fragment), 5 visible "
                     "list (compute+task+mesh), 6 entity indirect args (compute+task), 7 gameplay "
                     "entity SSBO (compute+fragment), 8 GPU-written TLAS instance buffer "
                     "(compute)).\n";
    }

    static VkVertexInputBindingDescription vertexBindingDescription() {
        VkVertexInputBindingDescription description{};
        description.binding = 0;
        description.stride = sizeof(Vertex);
        description.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
        return description;
    }

    static std::array<VkVertexInputAttributeDescription, 3> vertexAttributeDescriptions() {
        return {{
            {0, 0, VK_FORMAT_R32G32_SFLOAT,
             static_cast<uint32_t>(offsetof(Vertex, pos))},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT,
             static_cast<uint32_t>(offsetof(Vertex, color))},
            {2, 0, VK_FORMAT_R32G32_SFLOAT,
             static_cast<uint32_t>(offsetof(Vertex, texCoord))},
        }};
    }

    // Step 8: GLSL -> SPIR-V shaders + graphics pipeline with dynamic viewport/scissor.
    void createGraphicsPipeline() {
        const std::filesystem::path vertPath = findAsset("shaders/sprite.vert.spv");
        const std::filesystem::path fragPath = findAsset("shaders/sprite.frag.spv");
        std::cout << "Loading shaders:\n  " << vertPath.string() << "\n  "
                  << fragPath.string() << "\n";

        VkShaderModule vertModule = createShaderModule(readFile(vertPath));
        VkShaderModule fragModule = createShaderModule(readFile(fragPath));

        VkPipelineShaderStageCreateInfo vertStage{};
        vertStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        vertStage.stage = VK_SHADER_STAGE_VERTEX_BIT;
        vertStage.module = vertModule;
        vertStage.pName = "main";

        VkPipelineShaderStageCreateInfo fragStage{};
        fragStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        fragStage.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        fragStage.module = fragModule;
        fragStage.pName = "main";

        const VkPipelineShaderStageCreateInfo shaderStages[] = {vertStage, fragStage};

        const VkVertexInputBindingDescription bindingDescription =
            vertexBindingDescription();
        const std::array<VkVertexInputAttributeDescription, 3> attributeDescriptions =
            vertexAttributeDescriptions();

        VkPipelineVertexInputStateCreateInfo vertexInput{};
        vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vertexInput.vertexBindingDescriptionCount = 1;
        vertexInput.pVertexBindingDescriptions = &bindingDescription;
        vertexInput.vertexAttributeDescriptionCount =
            static_cast<uint32_t>(attributeDescriptions.size());
        vertexInput.pVertexAttributeDescriptions = attributeDescriptions.data();

        VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
        inputAssembly.sType =
            VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        inputAssembly.primitiveRestartEnable = VK_FALSE;

        VkPipelineViewportStateCreateInfo viewportState{};
        viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        viewportState.viewportCount = 1;
        viewportState.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rasterizer{};
        rasterizer.sType =
            VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rasterizer.depthClampEnable = VK_FALSE;
        rasterizer.rasterizerDiscardEnable = VK_FALSE;
        rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
        rasterizer.lineWidth = 1.0f;
        rasterizer.cullMode = VK_CULL_MODE_NONE;
        rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rasterizer.depthBiasEnable = VK_FALSE;

        VkPipelineMultisampleStateCreateInfo multisampling{};
        multisampling.sType =
            VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        multisampling.sampleShadingEnable = VK_FALSE;

        // Straight-alpha blending so the sprite's transparent corners stay transparent.
        VkPipelineColorBlendAttachmentState colorBlendAttachment{};
        colorBlendAttachment.blendEnable = VK_TRUE;
        colorBlendAttachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        colorBlendAttachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        colorBlendAttachment.colorBlendOp = VK_BLEND_OP_ADD;
        colorBlendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        colorBlendAttachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        colorBlendAttachment.alphaBlendOp = VK_BLEND_OP_ADD;
        colorBlendAttachment.colorWriteMask =
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

        VkPipelineColorBlendStateCreateInfo colorBlending{};
        colorBlending.sType =
            VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        colorBlending.logicOpEnable = VK_FALSE;
        colorBlending.attachmentCount = 1;
        colorBlending.pAttachments = &colorBlendAttachment;

        const VkDynamicState dynamicStates[] = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
        };
        VkPipelineDynamicStateCreateInfo dynamicState{};
        dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynamicState.dynamicStateCount = 2;
        dynamicState.pDynamicStates = dynamicStates;

        // 112-byte push constants per sprite: model (vertex) + tint + textureIndex
        // + uiFlags + uvRect (fragment; Step 17 added uiFlags + uvRect).
        const VkPushConstantRange pushConstantRange{
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            0,
            sizeof(PushConstants),
        };

        VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
        pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipelineLayoutInfo.setLayoutCount = 1;
        pipelineLayoutInfo.pSetLayouts = &descriptorSetLayout_;
        pipelineLayoutInfo.pushConstantRangeCount = 1;
        pipelineLayoutInfo.pPushConstantRanges = &pushConstantRange;
        check(vkCreatePipelineLayout(device_, &pipelineLayoutInfo, nullptr,
                                     &pipelineLayout_),
              "vkCreatePipelineLayout");

        // Step 14: dynamic rendering - use VkPipelineRenderingCreateInfo instead of renderPass
        VkPipelineRenderingCreateInfo renderingInfo{};
        renderingInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        renderingInfo.colorAttachmentCount = 1;
        renderingInfo.pColorAttachmentFormats = &swapchainFormat_;

        VkGraphicsPipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pipelineInfo.pNext = &renderingInfo;
        pipelineInfo.stageCount = 2;
        pipelineInfo.pStages = shaderStages;
        pipelineInfo.pVertexInputState = &vertexInput;
        pipelineInfo.pInputAssemblyState = &inputAssembly;
        pipelineInfo.pViewportState = &viewportState;
        pipelineInfo.pRasterizationState = &rasterizer;
        pipelineInfo.pMultisampleState = &multisampling;
        pipelineInfo.pColorBlendState = &colorBlending;
        pipelineInfo.pDynamicState = &dynamicState;
        pipelineInfo.layout = pipelineLayout_;
        pipelineInfo.renderPass = VK_NULL_HANDLE;
        pipelineInfo.subpass = 0;
        pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;

        check(vkCreateGraphicsPipelines(device_, pipelineCache_, 1, &pipelineInfo,
                                        nullptr, &graphicsPipeline_),
              "vkCreateGraphicsPipelines");

        vkDestroyShaderModule(device_, fragModule, nullptr);
        vkDestroyShaderModule(device_, vertModule, nullptr);

        std::cout << "Graphics pipeline created (push constants: 112-byte model + tint + "
                     "textureIndex + uiFlags + uvRect).\n";
    }

    // Step 6 (ray tracing): full-screen floor pass drawn before the sprites.
    // background.frag casts one VK_KHR_ray_query shadow ray per pixel from the
    // floor toward the orbiting light (TLAS, binding 3) and draws the ray-traced
    // 2D shadows + warm light pool. No vertex buffer, no push constants.
    void createBackgroundPipeline() {
        const std::filesystem::path vertPath = findAsset("shaders/background.vert.spv");
        const std::filesystem::path fragPath = findAsset("shaders/background.frag.spv");
        std::cout << "Loading background shaders:\n  " << vertPath.string() << "\n  "
                  << fragPath.string() << "\n";

        VkShaderModule vertModule = createShaderModule(readFile(vertPath));
        VkShaderModule fragModule = createShaderModule(readFile(fragPath));

        VkPipelineShaderStageCreateInfo vertStage{};
        vertStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        vertStage.stage = VK_SHADER_STAGE_VERTEX_BIT;
        vertStage.module = vertModule;
        vertStage.pName = "main";

        VkPipelineShaderStageCreateInfo fragStage{};
        fragStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        fragStage.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        fragStage.module = fragModule;
        fragStage.pName = "main";

        const VkPipelineShaderStageCreateInfo shaderStages[] = {vertStage, fragStage};

        VkPipelineVertexInputStateCreateInfo vertexInput{};
        vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

        VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
        inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineViewportStateCreateInfo viewportState{};
        viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        viewportState.viewportCount = 1;
        viewportState.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rasterizer{};
        rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rasterizer.depthClampEnable = VK_FALSE;
        rasterizer.rasterizerDiscardEnable = VK_FALSE;
        rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
        rasterizer.lineWidth = 1.0f;
        rasterizer.cullMode = VK_CULL_MODE_NONE;
        rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rasterizer.depthBiasEnable = VK_FALSE;

        VkPipelineMultisampleStateCreateInfo multisampling{};
        multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        multisampling.sampleShadingEnable = VK_FALSE;

        VkPipelineColorBlendAttachmentState colorBlendAttachment{};
        colorBlendAttachment.blendEnable = VK_FALSE;
        colorBlendAttachment.colorWriteMask =
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

        VkPipelineColorBlendStateCreateInfo colorBlending{};
        colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        colorBlending.logicOpEnable = VK_FALSE;
        colorBlending.attachmentCount = 1;
        colorBlending.pAttachments = &colorBlendAttachment;

        const VkDynamicState dynamicStates[] = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
        };
        VkPipelineDynamicStateCreateInfo dynamicState{};
        dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynamicState.dynamicStateCount = 2;
        dynamicState.pDynamicStates = dynamicStates;

        VkPipelineLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &descriptorSetLayout_;
        check(vkCreatePipelineLayout(device_, &layoutInfo, nullptr,
                                     &backgroundPipelineLayout_),
              "vkCreatePipelineLayout");

        // Step 14: dynamic rendering - use VkPipelineRenderingCreateInfo instead of renderPass
        VkPipelineRenderingCreateInfo renderingInfo{};
        renderingInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        renderingInfo.colorAttachmentCount = 1;
        renderingInfo.pColorAttachmentFormats = &swapchainFormat_;

        VkGraphicsPipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pipelineInfo.pNext = &renderingInfo;
        pipelineInfo.stageCount = 2;
        pipelineInfo.pStages = shaderStages;
        pipelineInfo.pVertexInputState = &vertexInput;
        pipelineInfo.pInputAssemblyState = &inputAssembly;
        pipelineInfo.pViewportState = &viewportState;
        pipelineInfo.pRasterizationState = &rasterizer;
        pipelineInfo.pMultisampleState = &multisampling;
        pipelineInfo.pColorBlendState = &colorBlending;
        pipelineInfo.pDynamicState = &dynamicState;
        pipelineInfo.layout = backgroundPipelineLayout_;
        pipelineInfo.renderPass = VK_NULL_HANDLE;
        pipelineInfo.subpass = 0;
        pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;

        check(vkCreateGraphicsPipelines(device_, pipelineCache_, 1, &pipelineInfo,
                                        nullptr, &backgroundPipeline_),
              "vkCreateGraphicsPipelines");

        vkDestroyShaderModule(device_, fragModule, nullptr);
        vkDestroyShaderModule(device_, vertModule, nullptr);

        std::cout << "Background pipeline created (full-screen floor, ray-traced 2D "
                     "shadows, 3 vertices from gl_VertexIndex).\n";
    }

    VkShaderModule createShaderModule(const std::vector<char>& code) const {
        VkShaderModuleCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        createInfo.codeSize = code.size();
        createInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());

        VkShaderModule module = VK_NULL_HANDLE;
        check(vkCreateShaderModule(device_, &createInfo, nullptr, &module),
              "vkCreateShaderModule");
        return module;
    }

    // Step 5 + 8 (particle graphics pipeline):
    //  * VK_EXT_mesh_shader (default when supported): particle.task ->
    //    particle.mesh -> particle.frag. vkCmdDrawMeshTasksEXT(1,1,1) launches
    //    one task workgroup; the task shader emits kParticleMeshWorkgroups mesh
    //    workgroups; each mesh invocation reads one particle from the SSBO
    //    (binding 2) and emits a 4-vertex / 2-triangle quad. Additive blending
    //    and particle.frag are unchanged.
    //  * Fallback (--legacy-particles or no mesh/task support): the Step-5
    //    particle.vert instanced quad (TRIANGLE_STRIP, gl_InstanceIndex) pipeline.
    void createParticlePipeline() {
        VkShaderModule taskModule = VK_NULL_HANDLE;
        VkShaderModule meshModule = VK_NULL_HANDLE;
        VkShaderModule vertModule = VK_NULL_HANDLE;
        VkShaderModule fragModule = VK_NULL_HANDLE;
        std::array<VkPipelineShaderStageCreateInfo, 3> shaderStages{};
        uint32_t stageCount = 0;

        const std::filesystem::path fragPath = findAsset("shaders/particle.frag.spv");
        if (useMeshParticles_) {
            const std::filesystem::path taskPath = findAsset("shaders/particle.task.spv");
            const std::filesystem::path meshPath = findAsset("shaders/particle.mesh.spv");
            std::cout << "Loading particle task/mesh shaders (VK_EXT_mesh_shader):\n  "
                      << taskPath.string() << "\n  " << meshPath.string() << "\n  "
                      << fragPath.string() << "\n";

            taskModule = createShaderModule(readFile(taskPath));
            meshModule = createShaderModule(readFile(meshPath));
            fragModule = createShaderModule(readFile(fragPath));

            shaderStages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            shaderStages[0].stage = VK_SHADER_STAGE_TASK_BIT_EXT;
            shaderStages[0].module = taskModule;
            shaderStages[0].pName = "main";

            shaderStages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            shaderStages[1].stage = VK_SHADER_STAGE_MESH_BIT_EXT;
            shaderStages[1].module = meshModule;
            shaderStages[1].pName = "main";

            shaderStages[2].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            shaderStages[2].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            shaderStages[2].module = fragModule;
            shaderStages[2].pName = "main";
            stageCount = 3;
        } else {
            const std::filesystem::path vertPath = findAsset("shaders/particle.vert.spv");
            std::cout << "Loading legacy particle shaders:\n  " << vertPath.string()
                      << "\n  " << fragPath.string() << "\n";

            vertModule = createShaderModule(readFile(vertPath));
            fragModule = createShaderModule(readFile(fragPath));

            shaderStages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            shaderStages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
            shaderStages[0].module = vertModule;
            shaderStages[0].pName = "main";

            shaderStages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            shaderStages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            shaderStages[1].module = fragModule;
            shaderStages[1].pName = "main";
            stageCount = 2;
        }

        // No vertex bindings / attributes: positions come from the particle SSBO.
        // For the mesh pipeline these states are ignored, but keep them valid.
        VkPipelineVertexInputStateCreateInfo vertexInput{};
        vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vertexInput.vertexBindingDescriptionCount = 0;
        vertexInput.vertexAttributeDescriptionCount = 0;

        VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
        inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        inputAssembly.topology = useMeshParticles_ ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
                                                   : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        inputAssembly.primitiveRestartEnable = VK_FALSE;

        VkPipelineViewportStateCreateInfo viewportState{};
        viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        viewportState.viewportCount = 1;
        viewportState.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rasterizer{};
        rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rasterizer.depthClampEnable = VK_FALSE;
        rasterizer.rasterizerDiscardEnable = VK_FALSE;
        rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
        rasterizer.lineWidth = 1.0f;
        rasterizer.cullMode = VK_CULL_MODE_NONE;
        rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rasterizer.depthBiasEnable = VK_FALSE;

        VkPipelineMultisampleStateCreateInfo multisampling{};
        multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        multisampling.sampleShadingEnable = VK_FALSE;

        // Additive blending: fragments add light on top of whatever was drawn before.
        VkPipelineColorBlendAttachmentState colorBlendAttachment{};
        colorBlendAttachment.blendEnable = VK_TRUE;
        colorBlendAttachment.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        colorBlendAttachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        colorBlendAttachment.colorBlendOp = VK_BLEND_OP_ADD;
        colorBlendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        colorBlendAttachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        colorBlendAttachment.alphaBlendOp = VK_BLEND_OP_ADD;
        colorBlendAttachment.colorWriteMask =
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

        VkPipelineColorBlendStateCreateInfo colorBlending{};
        colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        colorBlending.logicOpEnable = VK_FALSE;
        colorBlending.attachmentCount = 1;
        colorBlending.pAttachments = &colorBlendAttachment;

        const VkDynamicState dynamicStates[] = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
        };
        VkPipelineDynamicStateCreateInfo dynamicState{};
        dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynamicState.dynamicStateCount = 2;
        dynamicState.pDynamicStates = dynamicStates;

        // Same descriptor set layout as the sprite pipeline (camera UBO + SSBO).
        // The mesh/task pipeline adds an 8-byte task-stage push constant block
        // (particleCount + workgroupCount) used by particle.task.
        const VkPushConstantRange particlePushRange{
            VK_SHADER_STAGE_TASK_BIT_EXT,
            0,
            sizeof(ParticleMeshPushConstants),
        };
        VkPipelineLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &descriptorSetLayout_;
        if (useMeshParticles_) {
            layoutInfo.pushConstantRangeCount = 1;
            layoutInfo.pPushConstantRanges = &particlePushRange;
        }
        check(vkCreatePipelineLayout(device_, &layoutInfo, nullptr,
                                     &particlePipelineLayout_),
              "vkCreatePipelineLayout");

        // Step 14: dynamic rendering - use VkPipelineRenderingCreateInfo instead of renderPass
        VkPipelineRenderingCreateInfo renderingInfo{};
        renderingInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        renderingInfo.colorAttachmentCount = 1;
        renderingInfo.pColorAttachmentFormats = &swapchainFormat_;

        VkGraphicsPipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pipelineInfo.pNext = &renderingInfo;
        pipelineInfo.stageCount = stageCount;
        pipelineInfo.pStages = shaderStages.data();
        pipelineInfo.pVertexInputState = &vertexInput;
        pipelineInfo.pInputAssemblyState = &inputAssembly;
        pipelineInfo.pViewportState = &viewportState;
        pipelineInfo.pRasterizationState = &rasterizer;
        pipelineInfo.pMultisampleState = &multisampling;
        pipelineInfo.pColorBlendState = &colorBlending;
        pipelineInfo.pDynamicState = &dynamicState;
        pipelineInfo.layout = particlePipelineLayout_;
        pipelineInfo.renderPass = VK_NULL_HANDLE;
        pipelineInfo.subpass = 0;
        pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;

        check(vkCreateGraphicsPipelines(device_, pipelineCache_, 1, &pipelineInfo,
                                        nullptr, &particlePipeline_),
              "vkCreateGraphicsPipelines");

        if (fragModule != VK_NULL_HANDLE) vkDestroyShaderModule(device_, fragModule, nullptr);
        if (vertModule != VK_NULL_HANDLE) vkDestroyShaderModule(device_, vertModule, nullptr);
        if (meshModule != VK_NULL_HANDLE) vkDestroyShaderModule(device_, meshModule, nullptr);
        if (taskModule != VK_NULL_HANDLE) vkDestroyShaderModule(device_, taskModule, nullptr);

        if (useMeshParticles_) {
            std::cout << "Particle TASK+MESH graphics pipeline created (VK_EXT_mesh_shader: "
                         "particle.task -> "
                      << particleMeshWorkgroups_ << " mesh workgroups x "
                      << kParticleMeshInvocations
                      << " invocations, 4 vertices + 2 triangles per particle from SSBO, "
                         "vkCmdDrawMeshTasksEXT(1,1,1), additive blend).\n";
        } else {
            std::cout << "Particle LEGACY graphics pipeline created (particle.vert "
                         "TRIANGLE_STRIP instanced quad draw, additive blend).\n";
        }
    }

    // Step 9 (GPU-driven entities): task + mesh + fragment pipeline for the
    // decorative entities. Drawn with ONE indirect call
    // (vkCmdDrawMeshTasksIndirectEXT) whose args come from entity_cull.comp:
    //   entity.task   -> 1 task workgroup per 64-entity batch (defensive 0-emit)
    //   entity.mesh   -> 64 invocations, each expands one EntityGPU into 4 vertices
    //                    + 2 triangles, 256 vertices / 128 triangles per workgroup
    //   entity.frag   -> bindless texture + tint + RT LOD ray queries
    // No vertex buffers; per-entity data travels through SSBOs and task payload.
    // Push constants (16 bytes): LOD params for entity.frag (rtEntityLod, rtLodThreshold,
    // rtDecimation, frameIndex). Straight-alpha blending like the sprite pipeline.
    void createEntityPipeline() {
        const std::filesystem::path taskPath = findAsset("shaders/entity.task.spv");
        const std::filesystem::path meshPath = findAsset("shaders/entity.mesh.spv");
        const std::filesystem::path fragPath = findAsset("shaders/entity.frag.spv");
        std::cout << "Loading entity task/mesh shaders (Step 9 GPU-driven entities):\n  "
                  << taskPath.string() << "\n  " << meshPath.string() << "\n  "
                  << fragPath.string() << "\n";

        VkShaderModule taskModule = createShaderModule(readFile(taskPath));
        VkShaderModule meshModule = createShaderModule(readFile(meshPath));
        VkShaderModule fragModule = createShaderModule(readFile(fragPath));

        VkPipelineShaderStageCreateInfo shaderStages[3]{};
        shaderStages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        shaderStages[0].stage = VK_SHADER_STAGE_TASK_BIT_EXT;
        shaderStages[0].module = taskModule;
        shaderStages[0].pName = "main";
        shaderStages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        shaderStages[1].stage = VK_SHADER_STAGE_MESH_BIT_EXT;
        shaderStages[1].module = meshModule;
        shaderStages[1].pName = "main";
        shaderStages[2].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        shaderStages[2].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        shaderStages[2].module = fragModule;
        shaderStages[2].pName = "main";

        VkPipelineVertexInputStateCreateInfo vertexInput{};
        vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

        VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
        inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        inputAssembly.primitiveRestartEnable = VK_FALSE;

        VkPipelineViewportStateCreateInfo viewportState{};
        viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        viewportState.viewportCount = 1;
        viewportState.scissorCount = 1;

        VkPipelineRasterizationStateCreateInfo rasterizer{};
        rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rasterizer.depthClampEnable = VK_FALSE;
        rasterizer.rasterizerDiscardEnable = VK_FALSE;
        rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
        rasterizer.lineWidth = 1.0f;
        rasterizer.cullMode = VK_CULL_MODE_NONE;
        rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rasterizer.depthBiasEnable = VK_FALSE;

        VkPipelineMultisampleStateCreateInfo multisampling{};
        multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        multisampling.sampleShadingEnable = VK_FALSE;

        // Straight-alpha blending, identical to the gameplay sprite pipeline.
        VkPipelineColorBlendAttachmentState colorBlendAttachment{};
        colorBlendAttachment.blendEnable = VK_TRUE;
        colorBlendAttachment.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        colorBlendAttachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        colorBlendAttachment.colorBlendOp = VK_BLEND_OP_ADD;
        colorBlendAttachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        colorBlendAttachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        colorBlendAttachment.alphaBlendOp = VK_BLEND_OP_ADD;
        colorBlendAttachment.colorWriteMask =
            VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

        VkPipelineColorBlendStateCreateInfo colorBlending{};
        colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        colorBlending.logicOpEnable = VK_FALSE;
        colorBlending.attachmentCount = 1;
        colorBlending.pAttachments = &colorBlendAttachment;

        const VkDynamicState dynamicStates[] = {
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
        };
        VkPipelineDynamicStateCreateInfo dynamicState{};
        dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynamicState.dynamicStateCount = 2;
        dynamicState.pDynamicStates = dynamicStates;

        // Push constant for RT LOD parameters (16 bytes): visible to task, mesh, frag.
        VkPushConstantRange pushConstantRange{};
        pushConstantRange.stageFlags = VK_SHADER_STAGE_TASK_BIT_EXT |
                                       VK_SHADER_STAGE_MESH_BIT_EXT |
                                       VK_SHADER_STAGE_FRAGMENT_BIT;
        pushConstantRange.offset = 0;
        pushConstantRange.size = 16;  // uint32 rtEntityLod, float rtLodThreshold, uint32 rtDecimation, uint32 frameIndex

        VkPipelineLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &descriptorSetLayout_;
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &pushConstantRange;
        check(vkCreatePipelineLayout(device_, &layoutInfo, nullptr,
                                     &entityPipelineLayout_),
              "vkCreatePipelineLayout(entity)");

        // Step 14: dynamic rendering - use VkPipelineRenderingCreateInfo instead of renderPass
        VkPipelineRenderingCreateInfo renderingInfo{};
        renderingInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        renderingInfo.colorAttachmentCount = 1;
        renderingInfo.pColorAttachmentFormats = &swapchainFormat_;

        VkGraphicsPipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pipelineInfo.pNext = &renderingInfo;
        pipelineInfo.stageCount = 3;
        pipelineInfo.pStages = shaderStages;
        pipelineInfo.pVertexInputState = &vertexInput;
        pipelineInfo.pInputAssemblyState = &inputAssembly;
        pipelineInfo.pViewportState = &viewportState;
        pipelineInfo.pRasterizationState = &rasterizer;
        pipelineInfo.pMultisampleState = &multisampling;
        pipelineInfo.pColorBlendState = &colorBlending;
        pipelineInfo.pDynamicState = &dynamicState;
        pipelineInfo.layout = entityPipelineLayout_;
        pipelineInfo.renderPass = VK_NULL_HANDLE;
        pipelineInfo.subpass = 0;
        pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;

        check(vkCreateGraphicsPipelines(device_, pipelineCache_, 1, &pipelineInfo,
                                        nullptr, &entityPipeline_),
              "vkCreateGraphicsPipelines(entity)");

        vkDestroyShaderModule(device_, fragModule, nullptr);
        vkDestroyShaderModule(device_, meshModule, nullptr);
        vkDestroyShaderModule(device_, taskModule, nullptr);

        std::cout << "Entity TASK+MESH graphics pipeline created (entity.task -> entity.mesh -> "
                     "entity.frag, "
                  << kDecorativeBatchSize << " entities/workgroup = " << (kDecorativeBatchSize * 4)
                  << " vertices + " << (kDecorativeBatchSize * 2)
                  << " triangles, indirect args from entity_cull.comp, bindless texture + tint, "
                     "RT LOD via push constants, straight-alpha blend).\n";
    }

    // Step 5 (compute particles): standalone compute pipeline. Its pipeline layout
    // uses the shared descriptor set (binding 2 = particle SSBO) and 96 bytes of
    // compute push constants (player, dt, bounds, enemy attack sources).
    void createComputePipeline() {
        const std::filesystem::path compPath = findAsset("shaders/particle.comp.spv");
        std::cout << "Loading compute shader:\n  " << compPath.string() << "\n";

        VkShaderModule compModule = createShaderModule(readFile(compPath));

        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = compModule;
        stage.pName = "main";

        const VkPushConstantRange pushConstantRange{
            VK_SHADER_STAGE_COMPUTE_BIT,
            0,
            sizeof(ComputePushConstants),
        };
        VkPipelineLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &descriptorSetLayout_;
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &pushConstantRange;
        check(vkCreatePipelineLayout(device_, &layoutInfo, nullptr,
                                     &computePipelineLayout_),
              "vkCreatePipelineLayout");

        VkComputePipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipelineInfo.stage = stage;
        pipelineInfo.layout = computePipelineLayout_;
        pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;
        check(vkCreateComputePipelines(device_, pipelineCache_, 1, &pipelineInfo,
                                       nullptr, &computePipeline_),
              "vkCreateComputePipelines");

        vkDestroyShaderModule(device_, compModule, nullptr);
        std::cout << "Compute pipeline created (particle.comp: " << kParticleWorkgroupSize
                  << " invocations/workgroup, " << particleWorkgroups_
                  << " workgroups/frame, " << sizeof(ComputePushConstants)
                  << "-byte push constants, same graphics+compute queue family).\n";
    }

    // Step 9 (GPU-driven entities + GPU-written TLAS instances): three compute
    // pipelines sharing one layout (the shared descriptor set 0 with bindings
    // 4..8 + 16 bytes of compute push constants):
    //   entity_update.comp        -> simulate entityCount_ decorative entities
    //   entity_cull.comp          -> 1 workgroup x 256: visible list + indirect args
    //   write_tlas_instances.comp -> 6 + entityCount_ VkAccelerationStructureInstanceKHR
    void createEntityComputePipelines() {
        const VkPushConstantRange pushConstantRange{
            VK_SHADER_STAGE_COMPUTE_BIT,
            0,
            16,  // all three push blocks are 16 bytes
        };
        VkPipelineLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &descriptorSetLayout_;
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &pushConstantRange;
        check(vkCreatePipelineLayout(device_, &layoutInfo, nullptr,
                                     &entityComputePipelineLayout_),
              "vkCreatePipelineLayout(entity compute)");

        auto createPipeline = [this](const char* spvRelativePath, VkPipeline& pipeline,
                                     const char* label) {
            const std::filesystem::path path = findAsset(spvRelativePath);
            std::cout << "Loading entity compute shader (" << label << "):\n  "
                      << path.string() << "\n";
            VkShaderModule module = createShaderModule(readFile(path));
            VkPipelineShaderStageCreateInfo stage{};
            stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            stage.module = module;
            stage.pName = "main";

            VkComputePipelineCreateInfo pipelineInfo{};
            pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            pipelineInfo.stage = stage;
            pipelineInfo.layout = entityComputePipelineLayout_;
            pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;
            check(vkCreateComputePipelines(device_, pipelineCache_, 1, &pipelineInfo,
                                           nullptr, &pipeline),
                  "vkCreateComputePipelines(entity)");
            vkDestroyShaderModule(device_, module, nullptr);
        };

        createPipeline("shaders/entity_update.comp.spv", entityUpdatePipeline_, "entity_update");
        createPipeline("shaders/entity_cull.comp.spv", entityCullPipeline_, "entity_cull");
        createPipeline("shaders/write_tlas_instances.comp.spv", writeTlasPipeline_,
                       "write_tlas_instances");
        std::cout << "Entity compute pipelines created:\n"
                  << "  entity_update        : " << entityUpdateWorkgroups_ << " x "
                  << kEntityUpdateWorkgroupSize << " invocations ("
                  << entityCount_ << " decorative entities)\n"
                  << "  entity_cull          : 1 x " << kEntityCullWorkgroupSize
                  << " (visible list + indirect args, batch = " << kDecorativeBatchSize << ")\n"
                  << "  write_tlas_instances : " << tlasWriteWorkgroups_ << " x "
                  << kTlasWriteWorkgroupSize << " (" << totalTlasInstanceCount_
                  << " instances = " << kRtEntityInstanceCount << " gameplay + "
                  << entityCount_ << " decorative, 16-byte push constants).\n";
    }

    // Step 7 (enemy MLP): compute pipeline for mlp.comp. Own descriptor set
    // layout (binding 0 = weights SSBO, binding 1 = IO SSBO for the 4 enemies),
    // no push constants, no graphics state. Dispatched only ~10 times per second.
    void createMlpPipeline() {
        const std::filesystem::path compPath = findAsset("shaders/mlp.comp.spv");
        std::cout << "Loading MLP compute shader:\n  " << compPath.string() << "\n";

        VkShaderModule compModule = createShaderModule(readFile(compPath));

        const VkDescriptorSetLayoutBinding bindings[] = {
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo setLayoutInfo{};
        setLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        setLayoutInfo.bindingCount = static_cast<uint32_t>(std::size(bindings));
        setLayoutInfo.pBindings = bindings;
        check(vkCreateDescriptorSetLayout(device_, &setLayoutInfo, nullptr,
                                          &mlpDescriptorSetLayout_),
              "vkCreateDescriptorSetLayout(mlp)");

        VkPipelineLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &mlpDescriptorSetLayout_;
        check(vkCreatePipelineLayout(device_, &layoutInfo, nullptr, &mlpPipelineLayout_),
              "vkCreatePipelineLayout(mlp)");

        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = compModule;
        stage.pName = "main";

        VkComputePipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipelineInfo.stage = stage;
        pipelineInfo.layout = mlpPipelineLayout_;
        pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;
        check(vkCreateComputePipelines(device_, pipelineCache_, 1, &pipelineInfo, nullptr,
                                       &mlpPipeline_),
              "vkCreateComputePipelines(mlp)");

        vkDestroyShaderModule(device_, compModule, nullptr);
        std::cout << "MLP compute pipeline created (mlp.comp: " << kMlpInputCount << " -> "
                  << kMlpHidden1 << " -> " << kMlpHidden2 << " -> " << kMlpOutputCount
                  << ", ReLU + softmax, " << kMlpEnemyCount
                  << " invocations in 1 workgroup = 4 enemies/dispatch, " << kMlpWeightCount
                  << " weights = " << kMlpWeightCount * sizeof(float) << " bytes in SSBO).\n";
    }

    // Step 7 (continued): one framebuffer per swapchain image.
    // Step 14: dynamic rendering - no framebuffers needed
    void createFramebuffers() {
        // Intentionally empty - using VK_KHR_dynamic_rendering instead
        std::cout << "Framebuffers skipped (using dynamic rendering).\n";
    }

    void createCommandPool() {
        VkCommandPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        poolInfo.queueFamilyIndex = *queueFamilies_.graphics;

        check(vkCreateCommandPool(device_, &poolInfo, nullptr, &commandPool_),
              "vkCreateCommandPool");
        std::cout << "Command pool created.\n";
    }

    // ---------------------------------------------------------------- buffer helpers

    std::optional<uint32_t> tryFindMemoryType(uint32_t typeFilter,
                                              VkMemoryPropertyFlags properties) const {
        VkPhysicalDeviceMemoryProperties memoryProperties{};
        vkGetPhysicalDeviceMemoryProperties(physicalDevice_, &memoryProperties);

        for (uint32_t i = 0; i < memoryProperties.memoryTypeCount; ++i) {
            if ((typeFilter & (1u << i)) != 0 &&
                (memoryProperties.memoryTypes[i].propertyFlags & properties) == properties) {
                return i;
            }
        }
        return std::nullopt;
    }

    uint32_t findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags properties) const {
        const std::optional<uint32_t> index = tryFindMemoryType(typeFilter, properties);
        if (!index.has_value()) {
            throw std::runtime_error("Failed to find a suitable memory type");
        }
        return *index;
    }

    void createBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                      VkMemoryPropertyFlags properties, VkBuffer& buffer,
                      VkDeviceMemory& memory) {
        VkBufferCreateInfo bufferInfo{};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = size;
        bufferInfo.usage = usage;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        check(vkCreateBuffer(device_, &bufferInfo, nullptr, &buffer), "vkCreateBuffer");

        VkMemoryRequirements memoryRequirements{};
        vkGetBufferMemoryRequirements(device_, buffer, &memoryRequirements);

        // Step 13a: try sub-allocator for pure device-local buffers (not mapped,
        // not HOST_VISIBLE). Sub-allocated buffers set memory = VK_NULL_HANDLE so
        // cleanup() skips vkFreeMemory (SubAllocator::destroy() frees blocks).
        const bool deviceLocalOnly =
            (properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0 &&
            (properties & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0;
        if (g_subAlloc != nullptr && deviceLocalOnly) {
            step13::SubAllocation sub{};
            if (g_subAlloc->allocate(memoryRequirements, sub)) {
                check(vkBindBufferMemory(device_, buffer, sub.memory, sub.offset),
                      "vkBindBufferMemory(sub-alloc)");
                memory = VK_NULL_HANDLE;  // cleanup skips vkFreeMemory
                totalDeviceAllocated_ += memoryRequirements.size;
                return;
            }
            std::cout << "[SubAlloc] fallback to vkAllocateMemory (" << size << " B)\n";
        }

        VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = memoryRequirements.size;
        allocInfo.memoryTypeIndex =
            findMemoryType(memoryRequirements.memoryTypeBits, properties);

        check(vkAllocateMemory(device_, &allocInfo, nullptr, &memory),
              "vkAllocateMemory");
        check(vkBindBufferMemory(device_, buffer, memory, 0), "vkBindBufferMemory");

        // Step 10: track memory allocations
        if ((properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
            totalDeviceAllocated_ += memoryRequirements.size;
        } else {
            totalHostAllocated_ += memoryRequirements.size;
        }
    }

    VkCommandBuffer beginSingleTimeCommands() const {
        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandPool = commandPool_;
        allocInfo.commandBufferCount = 1;

        VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
        check(vkAllocateCommandBuffers(device_, &allocInfo, &commandBuffer),
              "vkAllocateCommandBuffers");

        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(commandBuffer, &beginInfo),
              "vkBeginCommandBuffer");
        return commandBuffer;
    }

    void endSingleTimeCommands(VkCommandBuffer commandBuffer) const {
        check(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer");

        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &commandBuffer;

        check(vkQueueSubmit(graphicsQueue_, 1, &submitInfo, VK_NULL_HANDLE),
              "vkQueueSubmit");
        check(vkQueueWaitIdle(graphicsQueue_), "vkQueueWaitIdle");

        vkFreeCommandBuffers(device_, commandPool_, 1, &commandBuffer);
    }

    // Step 14: synchronization2 helper - convert old-style barrier to vkCmdPipelineBarrier2
    // The VkMemoryBarrier2/VkImageMemoryBarrier2 structures already contain srcStageMask/dstStageMask
    void cmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                             uint32_t memoryBarrierCount,
                             const VkMemoryBarrier2* pMemoryBarriers,
                             uint32_t bufferMemoryBarrierCount,
                             const VkBufferMemoryBarrier2* pBufferMemoryBarriers,
                             uint32_t imageMemoryBarrierCount,
                             const VkImageMemoryBarrier2* pImageMemoryBarriers) const {
        VkDependencyInfo dependencyInfo{};
        dependencyInfo.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dependencyInfo.memoryBarrierCount = memoryBarrierCount;
        dependencyInfo.pMemoryBarriers = pMemoryBarriers;
        dependencyInfo.bufferMemoryBarrierCount = bufferMemoryBarrierCount;
        dependencyInfo.pBufferMemoryBarriers = pBufferMemoryBarriers;
        dependencyInfo.imageMemoryBarrierCount = imageMemoryBarrierCount;
        dependencyInfo.pImageMemoryBarriers = pImageMemoryBarriers;
        vkCmdPipelineBarrier2(commandBuffer, &dependencyInfo);
    }

    // Overload for memory barriers only (most common case)
    void cmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                             const VkMemoryBarrier2& memoryBarrier) const {
        VkDependencyInfo dependencyInfo{};
        dependencyInfo.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dependencyInfo.memoryBarrierCount = 1;
        dependencyInfo.pMemoryBarriers = &memoryBarrier;
        vkCmdPipelineBarrier2(commandBuffer, &dependencyInfo);
    }

    // Overload for image memory barriers only
    void cmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                             const VkImageMemoryBarrier2& imageMemoryBarrier) const {
        VkDependencyInfo dependencyInfo{};
        dependencyInfo.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dependencyInfo.imageMemoryBarrierCount = 1;
        dependencyInfo.pImageMemoryBarriers = &imageMemoryBarrier;
        vkCmdPipelineBarrier2(commandBuffer, &dependencyInfo);
    }

    void copyBuffer(VkBuffer source, VkBuffer destination, VkDeviceSize size) const {
        VkCommandBuffer commandBuffer = beginSingleTimeCommands();
        VkBufferCopy copyRegion{};
        copyRegion.size = size;
        vkCmdCopyBuffer(commandBuffer, source, destination, 1, &copyRegion);
        endSingleTimeCommands(commandBuffer);
    }

    // ---------------------------------------------------------------- vertex / index buffers

    void createVertexBuffer() {
        const VkDeviceSize size = sizeof(Vertex) * vertices_.size();

        VkBuffer stagingBuffer = VK_NULL_HANDLE;
        VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
        createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                     stagingBuffer, stagingMemory);

        void* data = nullptr;
        check(vkMapMemory(device_, stagingMemory, 0, size, 0, &data), "vkMapMemory");
        std::memcpy(data, vertices_.data(), static_cast<size_t>(size));
        vkUnmapMemory(device_, stagingMemory);

        createBuffer(size,
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                         VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, vertexBuffer_,
                     vertexBufferMemory_);

        copyBuffer(stagingBuffer, vertexBuffer_, size);

        vkDestroyBuffer(device_, stagingBuffer, nullptr);
        vkFreeMemory(device_, stagingMemory, nullptr);

        std::cout << "Vertex buffer created: " << vertices_.size() << " vertices, "
                  << size << " bytes.\n";
    }

    void createIndexBuffer() {
        const VkDeviceSize size = sizeof(uint32_t) * indices_.size();

        VkBuffer stagingBuffer = VK_NULL_HANDLE;
        VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
        createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                     stagingBuffer, stagingMemory);

        void* data = nullptr;
        check(vkMapMemory(device_, stagingMemory, 0, size, 0, &data), "vkMapMemory");
        std::memcpy(data, indices_.data(), static_cast<size_t>(size));
        vkUnmapMemory(device_, stagingMemory);

        createBuffer(size,
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                         VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, indexBuffer_,
                     indexBufferMemory_);

        copyBuffer(stagingBuffer, indexBuffer_, size);

        vkDestroyBuffer(device_, stagingBuffer, nullptr);
        vkFreeMemory(device_, stagingMemory, nullptr);

        std::cout << "Index buffer created: " << indices_.size() << " indices, "
                  << size << " bytes.\n";
    }

    // ---------------------------------------------------------------- texture + sampler

    void createImage(uint32_t width, uint32_t height, VkFormat format,
                     VkImageTiling tiling, VkImageUsageFlags usage,
                     VkMemoryPropertyFlags properties, VkImage& image,
                     VkDeviceMemory& imageMemory) {
        VkImageCreateInfo imageInfo{};
        imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        imageInfo.imageType = VK_IMAGE_TYPE_2D;
        imageInfo.extent.width = width;
        imageInfo.extent.height = height;
        imageInfo.extent.depth = 1;
        imageInfo.mipLevels = 1;
        imageInfo.arrayLayers = 1;
        imageInfo.format = format;
        imageInfo.tiling = tiling;
        imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        imageInfo.usage = usage;
        imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
        imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        check(vkCreateImage(device_, &imageInfo, nullptr, &image), "vkCreateImage");

        VkMemoryRequirements memoryRequirements{};
        vkGetImageMemoryRequirements(device_, image, &memoryRequirements);

        VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = memoryRequirements.size;
        allocInfo.memoryTypeIndex =
            findMemoryType(memoryRequirements.memoryTypeBits, properties);

        check(vkAllocateMemory(device_, &allocInfo, nullptr, &imageMemory),
              "vkAllocateMemory");
        check(vkBindImageMemory(device_, image, imageMemory, 0), "vkBindImageMemory");
    }

    void transitionImageLayout(VkImage image, VkImageLayout oldLayout,
                               VkImageLayout newLayout) const {
        VkCommandBuffer commandBuffer = beginSingleTimeCommands();

        VkImageMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barrier.oldLayout = oldLayout;
        barrier.newLayout = newLayout;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = image;
        barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barrier.subresourceRange.baseMipLevel = 0;
        barrier.subresourceRange.levelCount = 1;
        barrier.subresourceRange.baseArrayLayer = 0;
        barrier.subresourceRange.layerCount = 1;

        VkPipelineStageFlags sourceStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        VkPipelineStageFlags destinationStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;

        if (oldLayout == VK_IMAGE_LAYOUT_UNDEFINED &&
            newLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
            barrier.srcAccessMask = 0;
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            sourceStage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
            destinationStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        } else if (oldLayout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL &&
                   newLayout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            sourceStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            destinationStage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        } else {
            throw std::runtime_error("Unsupported image layout transition");
        }

        // Step 14: synchronization2 - use vkCmdPipelineBarrier2 with VkDependencyInfo
        VkImageMemoryBarrier2 barrier2{};
        barrier2.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        barrier2.srcStageMask = sourceStage;
        barrier2.dstStageMask = destinationStage;
        barrier2.srcAccessMask = barrier.srcAccessMask;
        barrier2.dstAccessMask = barrier.dstAccessMask;
        barrier2.oldLayout = barrier.oldLayout;
        barrier2.newLayout = barrier.newLayout;
        barrier2.srcQueueFamilyIndex = barrier.srcQueueFamilyIndex;
        barrier2.dstQueueFamilyIndex = barrier.dstQueueFamilyIndex;
        barrier2.image = barrier.image;
        barrier2.subresourceRange = barrier.subresourceRange;
        cmdPipelineBarrier2(commandBuffer, barrier2);
        endSingleTimeCommands(commandBuffer);
    }

    void copyBufferToImage(VkBuffer buffer, VkImage image, uint32_t width,
                           uint32_t height) const {
        VkCommandBuffer commandBuffer = beginSingleTimeCommands();

        VkBufferImageCopy region{};
        region.bufferOffset = 0;
        region.bufferRowLength = 0;
        region.bufferImageHeight = 0;
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.mipLevel = 0;
        region.imageSubresource.baseArrayLayer = 0;
        region.imageSubresource.layerCount = 1;
        region.imageOffset = {0, 0, 0};
        region.imageExtent = {width, height, 1};

        vkCmdCopyBufferToImage(commandBuffer, buffer, image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
        endSingleTimeCommands(commandBuffer);
    }

    // Loads one PNG into a device-local RGBA8 image + view and appends it to
    // textures_. Its position in the vector is the bindless index used by draws.
    void loadTexture(const char* relativePath) {
        const uint32_t slot = static_cast<uint32_t>(textures_.size());
        const std::filesystem::path path = findAsset(relativePath);

        int texWidth = 0;
        int texHeight = 0;
        int texChannels = 0;
        stbi_uc* pixels = stbi_load(path.string().c_str(), &texWidth, &texHeight,
                                    &texChannels, STBI_rgb_alpha);
        if (pixels == nullptr) {
            const char* reason = stbi_failure_reason();
            throw std::runtime_error("Failed to load texture " + path.string() + ": " +
                                     (reason != nullptr ? reason : "unknown error"));
        }

        const uint32_t width = static_cast<uint32_t>(texWidth);
        const uint32_t height = static_cast<uint32_t>(texHeight);
        const VkDeviceSize imageSize =
            static_cast<VkDeviceSize>(width) * static_cast<VkDeviceSize>(height) * 4;

        VkBuffer stagingBuffer = VK_NULL_HANDLE;
        VkDeviceMemory stagingMemory = VK_NULL_HANDLE;
        createBuffer(imageSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                     stagingBuffer, stagingMemory);

        void* data = nullptr;
        check(vkMapMemory(device_, stagingMemory, 0, imageSize, 0, &data),
              "vkMapMemory");
        std::memcpy(data, pixels, static_cast<size_t>(imageSize));
        vkUnmapMemory(device_, stagingMemory);
        stbi_image_free(pixels);

        Texture texture;
        createImage(width, height, VK_FORMAT_R8G8B8A8_SRGB, VK_IMAGE_TILING_OPTIMAL,
                    VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, texture.image,
                    texture.memory);
        textures_.push_back(texture);  // tracked now, so cleanup() frees it on error
        Texture& stored = textures_.back();

        transitionImageLayout(stored.image, VK_IMAGE_LAYOUT_UNDEFINED,
                              VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        copyBufferToImage(stagingBuffer, stored.image, width, height);
        transitionImageLayout(stored.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

        vkDestroyBuffer(device_, stagingBuffer, nullptr);
        vkFreeMemory(device_, stagingMemory, nullptr);

        VkImageViewCreateInfo viewInfo{};
        viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image = stored.image;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = VK_FORMAT_R8G8B8A8_SRGB;
        viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        viewInfo.subresourceRange.baseMipLevel = 0;
        viewInfo.subresourceRange.levelCount = 1;
        viewInfo.subresourceRange.baseArrayLayer = 0;
        viewInfo.subresourceRange.layerCount = 1;

        check(vkCreateImageView(device_, &viewInfo, nullptr, &stored.view),
              "vkCreateImageView");

        std::cout << "  texture[" << slot << "] " << path.filename().string() << " ("
                  << texWidth << "x" << texHeight << ", " << texChannels
                  << " channels -> R8G8B8A8_SRGB)\n";
    }

    void createTextures() {
        std::cout << "Loading " << kTextureCount << " textures for " << kMaxTextures
                  << " bindless descriptor slots:\n";
        textures_.reserve(kTextureCount);
        for (const char* file : kTextureFiles) {
            loadTexture(file);
        }
        std::cout << "Bindless texture array ready: " << textures_.size() << "/"
                  << kMaxTextures << " slots bound, "
                  << (kMaxTextures - textures_.size())
                  << " slots unbound (PARTIALLY_BOUND_BIT).\n";
    }

    void createTextureSampler() {
        VkSamplerCreateInfo samplerInfo{};
        samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        samplerInfo.magFilter = VK_FILTER_LINEAR;
        samplerInfo.minFilter = VK_FILTER_LINEAR;
        samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        samplerInfo.anisotropyEnable = VK_FALSE;
        samplerInfo.maxAnisotropy = 1.0f;
        samplerInfo.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
        samplerInfo.unnormalizedCoordinates = VK_FALSE;
        samplerInfo.compareEnable = VK_FALSE;
        samplerInfo.compareOp = VK_COMPARE_OP_ALWAYS;
        samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        samplerInfo.mipLodBias = 0.0f;
        samplerInfo.minLod = 0.0f;
        samplerInfo.maxLod = 0.0f;

        check(vkCreateSampler(device_, &samplerInfo, nullptr, &textureSampler_),
              "vkCreateSampler");
        std::cout << "Texture sampler created (linear, clamp-to-edge, shared by all textures).\n";
    }

    // ---------------------------------------------------------------- compute particles (SSBO + timing)

    // Step 5: allocate the particle SSBO as HOST_VISIBLE | DEVICE_LOCAL (ReBAR on
    // the RX 7600) and upload the initial CPU particle set through a mapped pointer.
    // The compute shader owns the buffer content afterwards.
    void createParticleBuffer() {
        const VkDeviceSize size = sizeof(Particle) * particleCount_;

        VkBufferCreateInfo bufferInfo{};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = size;
        bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(device_, &bufferInfo, nullptr, &particleBuffer_),
              "vkCreateBuffer");

        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(device_, particleBuffer_, &requirements);

        // Preferred: DEVICE_LOCAL + HOST_VISIBLE (+ COHERENT) so the particles live in
        // VRAM and the CPU can still upload the initial set directly. Fall back to
        // plain host-visible memory on devices without such a memory type.
        VkMemoryPropertyFlags memoryFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        std::optional<uint32_t> memoryType =
            tryFindMemoryType(requirements.memoryTypeBits, memoryFlags);
        if (!memoryType.has_value()) {
            memoryFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            memoryType = tryFindMemoryType(requirements.memoryTypeBits, memoryFlags);
        }
        if (!memoryType.has_value()) {
            throw std::runtime_error("No HOST_VISIBLE memory type for the particle SSBO");
        }

        VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = requirements.size;
        allocInfo.memoryTypeIndex = *memoryType;
        check(vkAllocateMemory(device_, &allocInfo, nullptr, &particleBufferMemory_),
              "vkAllocateMemory");
        check(vkBindBufferMemory(device_, particleBuffer_, particleBufferMemory_, 0),
              "vkBindBufferMemory");

        // Deterministic initial particle set (same seed -> same picture every run).
        const ViewBounds bounds = viewBounds();
        std::mt19937 rng(0x5EED2026u);
        std::uniform_real_distribution<float> unit(0.0f, 1.0f);

        std::vector<Particle> initial(particleCount_);
        uint32_t plasmaCount = 0;
        uint32_t emberCount = 0;
        for (uint32_t i = 0; i < particleCount_; ++i) {
            Particle p{};
            p.type = (i % 5 < 3) ? 0.0f : 1.0f;  // 60% plasma (attracted), 40% embers
            if (p.type < 0.5f) {
                ++plasmaCount;
            } else {
                ++emberCount;
            }
            p.seed = unit(rng);
            p.size = (p.type < 0.5f) ? 0.0055f + 0.0050f * unit(rng)
                                     : 0.0065f + 0.0065f * unit(rng);
            p.pos = {(unit(rng) * 2.0f - 1.0f) * bounds.halfWidth * 0.93f,
                     (unit(rng) * 2.0f - 1.0f) * bounds.halfHeight * 0.93f};
            const float maxLife = (p.type < 0.5f) ? 5.5f : 7.0f;
            p.life = 0.4f + (maxLife - 0.4f) * unit(rng);
            const float angle = unit(rng) * 2.0f * kPi;
            const float speed = (p.type < 0.5f) ? 0.15f + 0.35f * unit(rng)
                                                : 0.04f + 0.14f * unit(rng);
            p.vel = {std::cos(angle) * speed, std::sin(angle) * speed};
            initial[i] = p;
        }

        // Initial upload: map the SSBO, copy the CPU particles once, then unmap.
        void* mapped = nullptr;
        check(vkMapMemory(device_, particleBufferMemory_, 0, size, 0, &mapped),
              "vkMapMemory");
        std::memcpy(mapped, initial.data(), static_cast<size_t>(size));
        vkUnmapMemory(device_, particleBufferMemory_);

        const bool deviceLocal = (memoryFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
        std::cout << "Particle SSBO created: " << particleCount_ << " particles x "
                  << sizeof(Particle) << " bytes = " << size << " bytes (" << plasmaCount
                  << " plasma + " << emberCount << " embers), memory = HOST_VISIBLE | "
                  << "HOST_COHERENT" << (deviceLocal ? " | DEVICE_LOCAL" : " (fallback: no DEVICE_LOCAL type)")
                  << "; initial upload " << size << " bytes via vkMapMemory.\n";
    }

    // ---------------------------------------------------------------- GPU-driven entities (step 9)

    // Step 9: buffers for the runtime-sized GPU-driven decorative entities and the
    // GPU-written TLAS instance data.
    //   entityBuffer_          (set 0 binding 4): entityCount_ x EntityGPU (256 KiB at
    //                          the 4096 default), state kept entirely on the GPU
    //                          (simulated by entity_update.comp)
    //   visibleEntityBuffer_   (set 0 binding 5): entityCount_ x uint32 visible index list
    //   entityArgsBuffer_      (set 0 binding 6): 32 B: indirect mesh args at offset 0 +
    //                          visibleCount at offset 12; STORAGE + TRANSFER_DST/SRC + INDIRECT
    //   entityArgsStaging_[i]  : 32 B host-coherent readback per frame slot (visibleCount)
    //   gameplayEntityBuffers_ (set 0 binding 7): 6 x EntityGPU host-mapped, 1 per frame
    //                          slot: the 6 gameplay entities (player + 4 FSM enemies + object)
    //                          are still simulated on the CPU (FSM + async 10 Hz MLP) and
    //                          uploaded each frame for write_tlas_instances.comp
    // The entity SSBO / gameplay SSBOs prefer DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT
    // (ReBAR on RX 7600) and fall back to host-visible memory, like the particle SSBO.
    void createEntityBuffers() {
        auto tryFind = [this](uint32_t typeBits, VkMemoryPropertyFlags flags) {
            return tryFindMemoryType(typeBits, flags);
        };

        // ---- decorative entities (SSBO, initial state uploaded once) -----------
        const VkDeviceSize entityBytes = sizeof(EntityGPU) * entityCount_;
        {
            VkBufferCreateInfo bufferInfo{};
            bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bufferInfo.size = entityBytes;
            bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            check(vkCreateBuffer(device_, &bufferInfo, nullptr, &entityBuffer_),
                  "vkCreateBuffer(entity ssbo)");

            VkMemoryRequirements requirements{};
            vkGetBufferMemoryRequirements(device_, entityBuffer_, &requirements);
            VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            std::optional<uint32_t> type =
                tryFind(requirements.memoryTypeBits, flags);
            if (!type.has_value()) {
                flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                type = tryFind(requirements.memoryTypeBits, flags);
            }
            if (!type.has_value()) {
                throw std::runtime_error("No HOST_VISIBLE memory type for the entity SSBO");
            }
            VkMemoryAllocateInfo allocInfo{};
            allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            allocInfo.allocationSize = requirements.size;
            allocInfo.memoryTypeIndex = *type;
            check(vkAllocateMemory(device_, &allocInfo, nullptr, &entityBufferMemory_),
                  "vkAllocateMemory(entity ssbo)");
            check(vkBindBufferMemory(device_, entityBuffer_, entityBufferMemory_, 0),
                  "vkBindBufferMemory(entity ssbo)");

            // Deterministic initial decorative set spread over the visible plane.
            const ViewBounds bounds = viewBounds();
            std::mt19937 rng(0xE1701E5u);
            std::uniform_real_distribution<float> unit(0.0f, 1.0f);
            std::vector<EntityGPU> initial(entityCount_);
            for (uint32_t i = 0; i < entityCount_; ++i) {
                EntityGPU e{};
                e.pos = {(unit(rng) * 2.0f - 1.0f) * bounds.halfWidth * 0.92f,
                         (unit(rng) * 2.0f - 1.0f) * bounds.halfHeight * 0.92f};
                const float angle = unit(rng) * 2.0f * kPi;
                const float speed = 0.06f + 0.16f * unit(rng);
                e.vel = {std::cos(angle) * speed, std::sin(angle) * speed};
                e.rot = unit(rng) * 2.0f * kPi;
                const float spin = 0.5f + 1.6f * unit(rng);
                e.rotSpeed = (unit(rng) < 0.5f) ? -spin : spin;
                e.scale = 0.035f + 0.030f * unit(rng);
                e.textureIndex = static_cast<uint32_t>(rng() % kSpriteTextureCount);
                // flags bit 0: random hue tint (entity.mesh); ~25% keep the raw texture.
                e.flags = (i % 4 == 0) ? 0u : kEntityFlagTinted;
                initial[i] = e;
            }
            void* mapped = nullptr;
            check(vkMapMemory(device_, entityBufferMemory_, 0, entityBytes, 0, &mapped),
                  "vkMapMemory(entity ssbo)");
            std::memcpy(mapped, initial.data(), static_cast<size_t>(entityBytes));
            vkUnmapMemory(device_, entityBufferMemory_);

            const bool deviceLocal =
                (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
            std::cout << "Entity SSBO created: " << entityCount_ << " x "
                      << sizeof(EntityGPU) << " bytes = " << entityBytes
                      << " bytes (pos/vel/rot/rotSpeed/scale/textureIndex/flags), memory = "
                         "HOST_VISIBLE | HOST_COHERENT"
                      << (deviceLocal ? " | DEVICE_LOCAL" : " (fallback: no DEVICE_LOCAL type)")
                      << "; initial upload once via vkMapMemory, then GPU-only.\n";
        }

        // ---- visible index list + indirect args (device local) -------------------
        createBuffer(sizeof(uint32_t) * entityCount_,
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, visibleEntityBuffer_,
                     visibleEntityBufferMemory_);
        createBuffer(sizeof(EntityDrawArgs),
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                         VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                         VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, entityArgsBuffer_,
                     entityArgsBufferMemory_);

        // ---- per-frame-slot host readback for visibleCount + gameplay SSBO -------
        for (uint32_t slot = 0; slot < kMaxFramesInFlight; ++slot) {
            createBuffer(sizeof(EntityDrawArgs), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         entityArgsStagingBuffers_[slot],
                         entityArgsStagingMemories_[slot]);
            check(vkMapMemory(device_, entityArgsStagingMemories_[slot], 0,
                              sizeof(EntityDrawArgs), 0,
                              &entityArgsStagingMapped_[slot]),
                  "vkMapMemory(entity args staging)");
            std::memset(entityArgsStagingMapped_[slot], 0, sizeof(EntityDrawArgs));

            const VkDeviceSize gameplayBytes = sizeof(EntityGPU) * kRtEntityInstanceCount;
            VkBufferCreateInfo bufferInfo{};
            bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bufferInfo.size = gameplayBytes;
            bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
            bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            check(vkCreateBuffer(device_, &bufferInfo, nullptr,
                                 &gameplayEntityBuffers_[slot]),
                  "vkCreateBuffer(gameplay ssbo)");
            VkMemoryRequirements requirements{};
            vkGetBufferMemoryRequirements(device_, gameplayEntityBuffers_[slot],
                                          &requirements);
            VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            std::optional<uint32_t> type = tryFind(requirements.memoryTypeBits, flags);
            if (!type.has_value()) {
                flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                type = tryFind(requirements.memoryTypeBits, flags);
            }
            if (!type.has_value()) {
                throw std::runtime_error(
                    "No HOST_VISIBLE memory type for the gameplay entity SSBO");
            }
            VkMemoryAllocateInfo allocInfo{};
            allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            allocInfo.allocationSize = requirements.size;
            allocInfo.memoryTypeIndex = *type;
            check(vkAllocateMemory(device_, &allocInfo, nullptr,
                                   &gameplayEntityMemories_[slot]),
                  "vkAllocateMemory(gameplay ssbo)");
            check(vkBindBufferMemory(device_, gameplayEntityBuffers_[slot],
                                     gameplayEntityMemories_[slot], 0),
                  "vkBindBufferMemory(gameplay ssbo)");
            check(vkMapMemory(device_, gameplayEntityMemories_[slot], 0, gameplayBytes, 0,
                              &gameplayEntityMapped_[slot]),
                  "vkMapMemory(gameplay ssbo)");
            std::memset(gameplayEntityMapped_[slot], 0, static_cast<size_t>(gameplayBytes));
        }
        std::cout << "Entity buffers created: visible list "
                  << (sizeof(uint32_t) * entityCount_)
                  << " bytes + indirect args " << sizeof(EntityDrawArgs)
                  << " bytes (STORAGE | TRANSFER_DST | TRANSFER_SRC | INDIRECT, DEVICE_LOCAL, "
                     "vkCmdFillBuffer-cleared every frame) + "
                  << kMaxFramesInFlight << " x gameplay SSBO ("
                  << (sizeof(EntityGPU) * kRtEntityInstanceCount)
                  << " bytes, HOST_VISIBLE, 6 CPU entities) + " << kMaxFramesInFlight
                  << " x args staging (" << sizeof(EntityDrawArgs)
                  << " bytes, visibleCount readback).\n";
    }

    // ---------------------------------------------------------------- enemy MLP (compute policy, step 7)

    // Step 7: allocate the three tiny MLP buffers and upload the fixed weights:
    //   weights SSBO (read-only, binding 0): 684 floats = 2736 bytes, uploaded once
    //   IO SSBO (binding 1, read/write): 4 enemies x 64 bytes = 256 bytes
    //   staging buffer: 256 bytes, destination of the GPU -> CPU readback copy
    // All three prefer DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT (ReBAR on the
    // RX 7600) and fall back to plain host-visible memory. Also allocates the
    // dedicated one-time command buffer and fence used by the async 10 Hz job.
    void createMlpResources() {
        auto createMapped = [this](VkDeviceSize size, VkBufferUsageFlags usage,
                                   VkBuffer& buffer, VkDeviceMemory& memory, void** mapped,
                                   const char* label) {
            VkBufferCreateInfo bufferInfo{};
            bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            bufferInfo.size = size;
            bufferInfo.usage = usage;
            bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            check(vkCreateBuffer(device_, &bufferInfo, nullptr, &buffer), "vkCreateBuffer(mlp)");

            VkMemoryRequirements requirements{};
            vkGetBufferMemoryRequirements(device_, buffer, &requirements);

            VkMemoryPropertyFlags flags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            std::optional<uint32_t> memoryType =
                tryFindMemoryType(requirements.memoryTypeBits, flags);
            if (!memoryType.has_value()) {
                flags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                memoryType = tryFindMemoryType(requirements.memoryTypeBits, flags);
            }
            if (!memoryType.has_value()) {
                throw std::runtime_error(std::string("No HOST_VISIBLE memory type for ") + label);
            }

            VkMemoryAllocateInfo allocInfo{};
            allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            allocInfo.allocationSize = requirements.size;
            allocInfo.memoryTypeIndex = *memoryType;
            check(vkAllocateMemory(device_, &allocInfo, nullptr, &memory), "vkAllocateMemory(mlp)");
            check(vkBindBufferMemory(device_, buffer, memory, 0), "vkBindBufferMemory(mlp)");
            check(vkMapMemory(device_, memory, 0, size, 0, mapped), "vkMapMemory(mlp)");
        };

        const VkDeviceSize weightBytes = sizeof(float) * kMlpWeightCount;
        const VkDeviceSize ioBytes = sizeof(MlpEnemyIo) * kMlpEnemyCount;

        void* weightsMapped = nullptr;
        createMapped(weightBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, mlpWeightsBuffer_,
                     mlpWeightsMemory_, &weightsMapped, "MLP weights SSBO");
        std::memcpy(weightsMapped, kMlpWeights.data(), static_cast<size_t>(weightBytes));
        vkUnmapMemory(device_, mlpWeightsMemory_);

        createMapped(ioBytes,
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                     mlpIoBuffer_, mlpIoMemory_, &mlpIoMapped_, "MLP IO SSBO");
        std::memset(mlpIoMapped_, 0, static_cast<size_t>(ioBytes));

        createMapped(ioBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, mlpStagingBuffer_,
                     mlpStagingMemory_, &mlpStagingMapped_, "MLP staging buffer");
        std::memset(mlpStagingMapped_, 0, static_cast<size_t>(ioBytes));

        VkCommandBufferAllocateInfo cmdInfo{};
        cmdInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cmdInfo.commandPool = commandPool_;
        cmdInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cmdInfo.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(device_, &cmdInfo, &mlpCommandBuffer_),
              "vkAllocateCommandBuffers(mlp)");

        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;  // starts unsignaled
        check(vkCreateFence(device_, &fenceInfo, nullptr, &mlpFence_), "vkCreateFence(mlp)");

        // Count non-zero weights just for the log (sanity check of the embedded table).
        const uint32_t nonZeroWeights = static_cast<uint32_t>(
            std::count_if(kMlpWeights.begin(), kMlpWeights.end(),
                          [](float w) { return w != 0.0f; }));
        std::cout << "MLP GPU resources created: weights " << weightBytes << " bytes ("
                  << nonZeroWeights << "/" << kMlpWeightCount
                  << " non-zero, uploaded once via vkMapMemory), IO " << ioBytes << " bytes ("
                  << kMlpEnemyCount << " enemies x " << sizeof(MlpEnemyIo)
                  << " bytes), staging " << ioBytes
                  << " bytes, async decision command buffer + fence.\n";
    }

    // GPU timestamps for the compute dispatches: 2 timestamps per frame in flight
    // for the particle dispatch (recorded every frame) + 2 timestamps for the MLP
    // inference dispatch (recorded only on ~10 Hz decision ticks).
    void createTimestampQueryPool() {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(physicalDevice_, &properties);
        timestampPeriodNs_ = static_cast<double>(properties.limits.timestampPeriod);

        uint32_t familyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice_, &familyCount, nullptr);
        std::vector<VkQueueFamilyProperties> families(familyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice_, &familyCount,
                                                 families.data());
        const uint32_t graphicsFamily = *queueFamilies_.graphics;
        const uint32_t validBits =
            graphicsFamily < families.size() ? families[graphicsFamily].timestampValidBits : 0;
        if (validBits == 0 || timestampPeriodNs_ <= 0.0) {
            std::cout << "Timestamp queries are not supported on the graphics queue; "
                         "compute dispatch timing is disabled.\n";
            return;
        }

        VkQueryPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        poolInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
        // Per frame slot: kStageCount stages x 2 timestamps + 2 MLP inference queries.
        poolInfo.queryCount = kTimestampQueryCount;
        check(vkCreateQueryPool(device_, &poolInfo, nullptr, &timestampQueryPool_),
              "vkCreateQueryPool");
        std::cout << "Timestamp query pool created (" << kTimestampQueryCount << " queries = "
                  << kMaxFramesInFlight << " slots x " << kStageCount << " stages x 2 ("
                  << particleCount_ << " particles compute, entity_update, entity_cull, "
                     "write_tlas_instances, TLAS build, fragment/RT, mesh/RT) + 2 MLP "
                     "inference, "
                  << validBits << " valid bits, timestampPeriod = " << timestampPeriodNs_
                  << " ns/tick).\n";
    }

    static const char* stageName(uint32_t stage) {
        switch (stage) {
            case kStageParticleCompute: return "particle_compute";
            case kStageEntityUpdate: return "entity_update";
            case kStageEntityCull: return "entity_cull";
            case kStageWriteTlas: return "write_tlas_instances";
            case kStageTlasBuild: return "tlas_build";
            case kStageFragment: return "fragment_rt";
            case kStageMesh: return "mesh_rt";
            default: return "?";
        }
    }

    static const char* cpuPhaseName(uint32_t phase) {
        switch (phase) {
            case kCpuPhaseSetup: return "setup";
            case kCpuPhaseFenceWait: return "fence_wait";
            case kCpuPhaseAcquire: return "acquire";
            case kCpuPhaseRecord: return "record";
            case kCpuPhaseSubmit: return "submit";
            case kCpuPhasePresent: return "present";
            case kCpuPhaseFrame: return "frame";
            default: return "?";
        }
    }

    // Step 9/11: reads all 7 start/end timestamp pairs + the visibleCount readback of
    // the frame that previously used `slot` (its fence has just been waited on),
    // updates per-stage statistics and logs every stage every kStageLogInterval frames.
    void collectStageTimings(uint32_t slot) {
        if (slotFrameNumber_[slot] == 0) {
            return;
        }
        const uint64_t frameNumber = slotFrameNumber_[slot];
        uint32_t visibleCount = 0;
        if (entityArgsStagingMapped_[slot] != nullptr) {
            visibleCount = static_cast<const EntityDrawArgs*>(
                               entityArgsStagingMapped_[slot])
                               ->visibleCount;
        }
        if (timestampQueryPool_ == VK_NULL_HANDLE) {
            slotFrameNumber_[slot] = 0;
            return;
        }

        uint64_t timestamps[kStageQueriesPerSlot] = {};
        const uint32_t firstQuery = slot * kStageQueriesPerSlot;
        const VkResult result = vkGetQueryPoolResults(
            device_, timestampQueryPool_, firstQuery, kStageQueriesPerSlot,
            sizeof(timestamps), timestamps, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
        if (result == VK_SUCCESS) {
            double ms[kStageCount] = {};
            for (uint32_t stage = 0; stage < kStageCount; ++stage) {
                ms[stage] = static_cast<double>(timestamps[stage * 2 + 1] -
                                                timestamps[stage * 2]) *
                            timestampPeriodNs_ / 1'000'000.0;
                StageTimingStats& stats = stageStats_[stage];
                if (stats.samples == 0) {
                    stats.min = ms[stage];
                    stats.max = ms[stage];
                } else {
                    stats.min = std::min(stats.min, ms[stage]);
                    stats.max = std::max(stats.max, ms[stage]);
                }
                stats.sum += ms[stage];
                ++stats.samples;
            }
            // Particle compute keeps its own accumulators for the particle summary line.
            {
                const double msParticle = ms[kStageParticleCompute];
                if (dispatchSamples_ == 0) {
                    dispatchMsMin_ = msParticle;
                    dispatchMsMax_ = msParticle;
                } else {
                    dispatchMsMin_ = std::min(dispatchMsMin_, msParticle);
                    dispatchMsMax_ = std::max(dispatchMsMax_, msParticle);
                }
                dispatchMsSum_ += msParticle;
                ++dispatchSamples_;
            }

            if (frameNumber >= nextStageLogFrame_) {
                nextStageLogFrame_ = frameNumber + kStageLogInterval;
                const double elapsedWall = glfwGetTime() - loopStartTime_;
                const double fps = elapsedWall > 1e-6
                                       ? static_cast<double>(framesSubmitted_) / elapsedWall
                                       : 0.0;
                // fragment_rt and mesh_rt both measure the render pass span (two stages
                // executing in parallel), so the GPU total counts that pass once.
                double gpuTotalMs = 0.0;
                for (uint32_t stage = 0; stage < kStageFragment; ++stage) {
                    gpuTotalMs += ms[stage];
                }
                gpuTotalMs += std::max(ms[kStageFragment], ms[kStageMesh]);
                std::cout << "[Step 9] frame " << frameNumber << ": "
                          << stageName(kStageParticleCompute) << "=" << std::fixed
                          << std::setprecision(3) << ms[kStageParticleCompute] << " ms, "
                          << stageName(kStageEntityUpdate) << "=" << ms[kStageEntityUpdate]
                          << " ms, " << stageName(kStageEntityCull) << "="
                          << ms[kStageEntityCull] << " ms, " << stageName(kStageWriteTlas)
                          << "=" << ms[kStageWriteTlas] << " ms, "
                          << stageName(kStageTlasBuild) << "=" << ms[kStageTlasBuild]
                          << " ms, " << stageName(kStageFragment) << "=" << ms[kStageFragment]
                          << " ms, " << stageName(kStageMesh) << "=" << ms[kStageMesh]
                          << " ms | GPU total=" << gpuTotalMs << " ms (GPU) | visible="
                          << visibleCount << "/" << entityCount_
                          << ", TLAS=" << totalTlasInstanceCount_ << " instances ("
                          << kRtEntityInstanceCount << " gameplay + " << entityCount_
                          << " decorative), rt=" << rtSamples_ << " shadow ray(s)/pixel"
                          << (reflections_ ? " + floor reflections" : "")
                          << ", FPS=" << std::setprecision(1) << fps
                          << std::defaultfloat << std::setprecision(6) << "\n";
            }
        }
        slotFrameNumber_[slot] = 0;
    }

    // Step 7 (enemy MLP): the GPU job finished (fence signaled). Read the MLP
    // inference timestamps, copy the 4 probability rows from staging, validate
    // them and stash them in mlpReady_ for applyMlpDecisions().
    void collectMlpResult() {
        mlpJobPending_ = false;

        if (timestampQueryPool_ != VK_NULL_HANDLE) {
            uint64_t timestamps[2] = {0, 0};
            const VkResult result = vkGetQueryPoolResults(
                device_, timestampQueryPool_, kMlpTimestampBase, 2, sizeof(timestamps),
                timestamps, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
            if (result == VK_SUCCESS) {
                const double ms = static_cast<double>(timestamps[1] - timestamps[0]) *
                                  timestampPeriodNs_ / 1'000'000.0;
                if (mlpGpuSamples_ == 0) {
                    mlpGpuMsMin_ = ms;
                    mlpGpuMsMax_ = ms;
                } else {
                    mlpGpuMsMin_ = std::min(mlpGpuMsMin_, ms);
                    mlpGpuMsMax_ = std::max(mlpGpuMsMax_, ms);
                }
                mlpGpuMsSum_ += ms;
                ++mlpGpuSamples_;
            }
        }

        const auto* rows = static_cast<const MlpEnemyIo*>(mlpStagingMapped_);
        for (uint32_t e = 0; e < kMlpEnemyCount; ++e) {
            MlpDecision decision = mlpInFlight_[e];
            const MlpEnemyIo& row = rows[e];

            float probs[kMlpOutputCount] = {row.prob.r, row.prob.g, row.prob.b, row.prob.a};
            bool valid = true;
            float sum = 0.0f;
            float best = -1.0f;
            uint32_t argmax = 0;
            for (uint32_t o = 0; o < kMlpOutputCount; ++o) {
                if (!std::isfinite(probs[o]) || probs[o] < -0.001f || probs[o] > 1.001f) {
                    valid = false;
                }
                sum += probs[o];
                if (probs[o] > best) {
                    best = probs[o];
                    argmax = o;
                }
            }
            if (!std::isfinite(sum) || std::fabs(sum - 1.0f) > 0.01f) {
                valid = false;
            }
            const int32_t action = row.action;
            if (action < 0 || action >= static_cast<int32_t>(kMlpOutputCount) ||
                static_cast<uint32_t>(action) != argmax) {
                valid = false;
            }

            decision.prob = {probs[0], probs[1], probs[2], probs[3]};
            decision.mlpAction = valid ? static_cast<EnemyState>(action)
                                       : decision.fsmSuggestion;
            decision.confidence = valid ? probs[argmax] : 0.0f;
            if (valid && decision.confidence < kMlpFallbackConfidence) {
                valid = false;  // too uncertain: let the FSM fallback decide this tick
            }
            decision.valid = valid;
            mlpReady_[e] = decision;

            ++mlpDecisionsEvaluated_;
            if (decision.valid && decision.mlpAction == decision.fsmSuggestion) {
                ++mlpAgreements_;
            }
        }
        mlpResultReady_ = true;
    }

    // Non-blocking poll, called once per frame before updateGame(). If the MLP
    // fence signaled, the 256-byte staging readback is copied into mlpReady_;
    // updateGame() then applies it. Never stalls the frame.
    void pollMlpResult() {
        if (!mlpJobPending_) {
            return;
        }
        const VkResult status = vkGetFenceStatus(device_, mlpFence_);
        if (status == VK_SUCCESS) {
            collectMlpResult();
        } else if (status != VK_NOT_READY) {
            check(status, "vkGetFenceStatus(mlp)");
        }
    }

    // Accumulates frame dt and launches one MLP decision batch every ~0.1 s
    // (~10 Hz, independent of the frame rate). Called after updateGame().
    void submitMlpDecisionIfDue(float dt) {
        if (!mlpEnabled_) {
            return;
        }
        mlpDecisionAccumulator_ += dt;
        if (mlpDecisionAccumulator_ < kMlpDecisionPeriod) {
            return;
        }
        mlpDecisionAccumulator_ -= kMlpDecisionPeriod;
        if (mlpDecisionAccumulator_ > kMlpDecisionPeriod) {
            mlpDecisionAccumulator_ = kMlpDecisionPeriod;  // clamp after a long stall
        }
        submitMlpDecision();
    }

    // Build the 4 feature vectors from the current game state, record the
    // one-workgroup MLP dispatch + GPU->staging copy into a dedicated command
    // buffer and submit it asynchronously against mlpFence_ (no wait here).
    void submitMlpDecision() {
        // At most one MLP job is in flight. If the previous one was not collected
        // yet (GPU slower than the 0.1 s period), finish and keep its result now
        // instead of overwriting the IO buffer it is still reading.
        if (mlpJobPending_) {
            check(vkWaitForFences(device_, 1, &mlpFence_, VK_TRUE, UINT64_MAX),
                  "vkWaitForFences(mlp)");
            collectMlpResult();
        }

        const Entity& player = entities_[0];
        auto* io = static_cast<MlpEnemyIo*>(mlpIoMapped_);
        for (uint32_t e = 0; e < kMlpEnemyCount; ++e) {
            const Entity& enemy = entities_[1 + e];
            const float dx = player.pos.x - enemy.pos.x;
            const float dy = player.pos.y - enemy.pos.y;
            const float dist = std::sqrt(dx * dx + dy * dy);
            const float distNorm =
                std::clamp(dist / std::max(enemy.detectRadius, 0.001f), 0.0f, 3.0f);
            const float angleNorm = std::clamp(std::atan2(dy, dx) / kPi, -1.0f, 1.0f);
            const float stateTimeNorm =
                std::clamp(enemy.stateTime / std::max(enemy.idleDuration, 0.001f), 0.0f, 2.0f);
            const float moving = playerMoving_ ? 1.0f : 0.0f;

            MlpDecision decision;
            decision.stateBefore = enemy.state;
            decision.fsmSuggestion = fsmNextState(enemy, player.pos);
            decision.dist = dist;
            decision.stateTimeNorm = stateTimeNorm;
            decision.simTime = simulationTime_;
            mlpInFlight_[e] = decision;

            // Input features (must match the layout documented in mlp.comp):
            //   A = (dist / detectRadius, atan2 / pi, stateTime / idleDuration, player moving)
            //   B = one-hot current state (Idle, Patrol, Chase, Attack)
            io[e].inputA = {distNorm, angleNorm, stateTimeNorm, moving};
            io[e].inputB = {
                enemy.state == EnemyState::Idle ? 1.0f : 0.0f,
                enemy.state == EnemyState::Patrol ? 1.0f : 0.0f,
                enemy.state == EnemyState::Chase ? 1.0f : 0.0f,
                enemy.state == EnemyState::Attack ? 1.0f : 0.0f,
            };
            io[e].prob = {0.0f, 0.0f, 0.0f, 0.0f};
            io[e].action = -1;
        }

        check(vkResetCommandBuffer(mlpCommandBuffer_, 0), "vkResetCommandBuffer(mlp)");
        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(mlpCommandBuffer_, &beginInfo),
              "vkBeginCommandBuffer(mlp)");

        if (timestampQueryPool_ != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(mlpCommandBuffer_, timestampQueryPool_, kMlpTimestampBase, 2);
            vkCmdWriteTimestamp(mlpCommandBuffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                timestampQueryPool_, kMlpTimestampBase);
        }

        // Host writes -> compute shader reads of the fresh feature vectors.
        // Step 14: synchronization2
        VkMemoryBarrier2 hostBarrier2{};
        hostBarrier2.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        hostBarrier2.srcStageMask = VK_PIPELINE_STAGE_2_HOST_BIT;
        hostBarrier2.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        hostBarrier2.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        hostBarrier2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        cmdPipelineBarrier2(mlpCommandBuffer_, hostBarrier2);

        vkCmdBindPipeline(mlpCommandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE, mlpPipeline_);
        vkCmdBindDescriptorSets(mlpCommandBuffer_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                mlpPipelineLayout_, 0, 1, &mlpDescriptorSet_, 0, nullptr);
        vkCmdDispatch(mlpCommandBuffer_, 1, 1, 1);  // 1 workgroup x 4 invocations = 4 enemies

        if (timestampQueryPool_ != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(mlpCommandBuffer_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                timestampQueryPool_, kMlpTimestampBase + 1);
        }

        // Compute shader SSBO writes -> transfer copy into the staging buffer.
        // Step 14: synchronization2
        VkMemoryBarrier2 resultBarrier2{};
        resultBarrier2.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        resultBarrier2.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        resultBarrier2.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        resultBarrier2.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        resultBarrier2.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        cmdPipelineBarrier2(mlpCommandBuffer_, resultBarrier2);

        VkBufferCopy copy{};
        copy.size = sizeof(MlpEnemyIo) * kMlpEnemyCount;
        vkCmdCopyBuffer(mlpCommandBuffer_, mlpIoBuffer_, mlpStagingBuffer_, 1, &copy);

        check(vkEndCommandBuffer(mlpCommandBuffer_), "vkEndCommandBuffer(mlp)");
        check(vkResetFences(device_, 1, &mlpFence_), "vkResetFences(mlp)");

        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &mlpCommandBuffer_;
        check(vkQueueSubmit(graphicsQueue_, 1, &submitInfo, mlpFence_),
              "vkQueueSubmit(mlp)");

        mlpJobPending_ = true;
        ++mlpBatchesSubmitted_;
    }

    // Called from updateGame() before enemy behaviours run. Applies the latest
    // GPU batch: valid + fresh rows use the MLP argmax state, everything else
    // falls back to the C++ FSM transition table. Every decision is logged with
    // its probability vector and the FSM reference for comparison.
    void applyMlpDecisions(Vec2 playerPos) {
        if (!mlpEnabled_ || !mlpResultReady_) {
            return;
        }
        mlpResultReady_ = false;

        for (uint32_t e = 0; e < kMlpEnemyCount; ++e) {
            Entity& enemy = entities_[1 + e];
            if (enemy.kind != EntityKind::Enemy) {
                continue;
            }
            // Dead is not an MLP action (the 4 outputs are Idle/Patrol/Chase/
            // Attack) and only updateEnemyRespawn() may revive an enemy, so a
            // dead enemy ignores in-flight / future MLP rows until it respawns.
            if (enemy.state == EnemyState::Dead) {
                continue;
            }
            const MlpDecision& decision = mlpReady_[e];
            const EnemyState previous = enemy.state;
            // Stale = the state changed while the job was in flight (e.g. a fallback).
            const bool stale = previous != decision.stateBefore;
            const bool fallback = !decision.valid || stale;
            const EnemyState next =
                fallback ? fsmNextState(enemy, playerPos) : decision.mlpAction;
            setEnemyState(enemy, next);

            if (fallback) {
                ++mlpFallbacksApplied_;
            }
            if (enemy.state != previous) {
                ++mlpStateChanges_;
            }

            std::ostringstream line;
            line << std::fixed << std::setprecision(2) << "[MLP] t=" << decision.simTime
                 << "s enemy[" << (1 + e) << "]: ";
            if (fallback) {
                line << "FSM-fallback action=" << enemyStateName(next) << " (mlp argmax="
                     << enemyStateName(decision.mlpAction) << ")";
            } else {
                line << "MLP action=" << enemyStateName(next);
            }
            line << " p=[Idle=" << std::setprecision(3) << decision.prob.r
                 << " Patrol=" << decision.prob.g << " Chase=" << decision.prob.b
                 << " Attack=" << decision.prob.a << "] conf=" << decision.confidence
                 << " | FSM ref=" << enemyStateName(decision.fsmSuggestion)
                 << (decision.mlpAction == decision.fsmSuggestion ? " (agree)" : " (differ)")
                 << std::setprecision(2) << " dist=" << decision.dist
                 << " stateTimeNorm=" << decision.stateTimeNorm << " | state "
                 << enemyStateName(previous) << " -> " << enemyStateName(enemy.state);
            if (stale) {
                line << " (stale snapshot)";
            }
            std::cout << line.str() << "\n";
        }
    }

    // ---------------------------------------------------------------- ray tracing (BLAS + TLAS)

    // Buffer that can be referenced by a VkDeviceAddress (acceleration structure
    // storage, scratch, build input geometry, instance buffer).
    void createAddressableBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                                 VkMemoryPropertyFlags properties, VkBuffer& buffer,
                                 VkDeviceMemory& memory) {
        VkBufferCreateInfo bufferInfo{};
        bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bufferInfo.size = size;
        bufferInfo.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(device_, &bufferInfo, nullptr, &buffer), "vkCreateBuffer");

        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(device_, buffer, &requirements);

        VkMemoryAllocateFlagsInfo flagsInfo{};
        flagsInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
        flagsInfo.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;

        VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.pNext = &flagsInfo;
        allocInfo.allocationSize = requirements.size;
        allocInfo.memoryTypeIndex =
            findMemoryType(requirements.memoryTypeBits, properties);
        check(vkAllocateMemory(device_, &allocInfo, nullptr, &memory), "vkAllocateMemory");
        check(vkBindBufferMemory(device_, buffer, memory, 0), "vkBindBufferMemory");

        // Step 10: track memory allocations
        if ((properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0) {
            totalDeviceAllocated_ += requirements.size;
        } else {
            totalHostAllocated_ += requirements.size;
        }
    }

    VkDeviceAddress bufferAddress(VkBuffer buffer) const {
        VkBufferDeviceAddressInfo info{};
        info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        info.buffer = buffer;
        return rt_.getBufferDeviceAddress(device_, &info);
    }

    VkDeviceAddress accelerationStructureAddress(VkAccelerationStructureKHR as) const {
        VkAccelerationStructureDeviceAddressInfoKHR info{};
        info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
        info.accelerationStructure = as;
        return rt_.getAccelerationStructureDeviceAddress(device_, &info);
    }

    static VkDeviceAddress alignUp(VkDeviceAddress value, VkDeviceAddress alignment) {
        return (value + alignment - 1) & ~(alignment - 1);
    }

    // Step 6: build the BLAS (tiny unit box = sprite quad extruded to thickness
    // kRtBoxThickness) once, then create one TLAS slot per frame in flight. Each
    // slot owns its mapped instance buffer (6 instances, written by the CPU each
    // frame), its TLAS storage and its scratch buffer, so the two frames in flight
    // never touch each other's acceleration structure memory. Total VRAM: a few KB.
    void createRayTracingAccelerationStructures() {
        VkPhysicalDeviceAccelerationStructurePropertiesKHR asProperties{};
        asProperties.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 properties2{};
        properties2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        properties2.pNext = &asProperties;
        vkGetPhysicalDeviceProperties2(physicalDevice_, &properties2);
        rtScratchAlignment_ =
            std::max(1u, asProperties.minAccelerationStructureScratchOffsetAlignment);
        if (asProperties.maxInstanceCount < totalTlasInstanceCount_) {
            throw std::runtime_error(
                "TLAS instance count exceeds VkPhysicalDeviceAccelerationStructurePropertiesKHR::maxInstanceCount");
        }
        std::cout << "Acceleration structure properties (probe): maxInstanceCount = "
                  << asProperties.maxInstanceCount
                  << ", minAccelerationStructureScratchOffsetAlignment = "
                  << asProperties.minAccelerationStructureScratchOffsetAlignment
                  << " (aligned scratch = " << rtScratchAlignment_
                  << "), requested TLAS instances = " << totalTlasInstanceCount_ << ".\n";

        // ---- BLAS -------------------------------------------------------------
        const VkDeviceSize vertexBytes = sizeof(RtVertex) * kRtBoxVertices.size();
        const VkDeviceSize indexBytes = sizeof(uint32_t) * kRtBoxIndices.size();
        const VkMemoryPropertyFlags hostFlags =
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        createAddressableBuffer(
            vertexBytes,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
            hostFlags, rtBoxVertexBuffer_, rtBoxVertexMemory_);
        createAddressableBuffer(
            indexBytes,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
            hostFlags, rtBoxIndexBuffer_, rtBoxIndexMemory_);

        void* mapped = nullptr;
        check(vkMapMemory(device_, rtBoxVertexMemory_, 0, vertexBytes, 0, &mapped),
              "vkMapMemory");
        std::memcpy(mapped, kRtBoxVertices.data(), static_cast<size_t>(vertexBytes));
        vkUnmapMemory(device_, rtBoxVertexMemory_);
        check(vkMapMemory(device_, rtBoxIndexMemory_, 0, indexBytes, 0, &mapped),
              "vkMapMemory");
        std::memcpy(mapped, kRtBoxIndices.data(), static_cast<size_t>(indexBytes));
        vkUnmapMemory(device_, rtBoxIndexMemory_);

        VkAccelerationStructureGeometryTrianglesDataKHR triangles{};
        triangles.sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
        triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        triangles.vertexData.deviceAddress = bufferAddress(rtBoxVertexBuffer_);
        triangles.vertexStride = sizeof(RtVertex);
        triangles.maxVertex = static_cast<uint32_t>(kRtBoxVertices.size()) - 1;
        triangles.indexType = VK_INDEX_TYPE_UINT32;
        triangles.indexData.deviceAddress = bufferAddress(rtBoxIndexBuffer_);

        VkAccelerationStructureGeometryKHR blasGeometry{};
        blasGeometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        blasGeometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        blasGeometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
        blasGeometry.geometry.triangles = triangles;

        VkAccelerationStructureBuildGeometryInfoKHR blasBuild{};
        blasBuild.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
        blasBuild.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        blasBuild.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        blasBuild.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        blasBuild.geometryCount = 1;
        blasBuild.pGeometries = &blasGeometry;

        VkAccelerationStructureBuildSizesInfoKHR blasSizes{};
        blasSizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
        rt_.getBuildSizes(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                          &blasBuild, &kRtBoxPrimitiveCount, &blasSizes);
        blasSize_ = blasSizes.accelerationStructureSize;

        createAddressableBuffer(blasSizes.accelerationStructureSize,
                                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, blasBuffer_,
                                blasMemory_);

        VkAccelerationStructureCreateInfoKHR blasCreate{};
        blasCreate.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
        blasCreate.buffer = blasBuffer_;
        blasCreate.size = blasSizes.accelerationStructureSize;
        blasCreate.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        check(rt_.createAccelerationStructure(device_, &blasCreate, nullptr, &blas_),
              "vkCreateAccelerationStructureKHR");

        createAddressableBuffer(blasSizes.buildScratchSize + rtScratchAlignment_,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, blasScratchBuffer_,
                                blasScratchMemory_);
        blasBuild.dstAccelerationStructure = blas_;
        blasBuild.scratchData.deviceAddress =
            alignUp(bufferAddress(blasScratchBuffer_), rtScratchAlignment_);
        VkAccelerationStructureBuildRangeInfoKHR blasRange{};
        blasRange.primitiveCount = kRtBoxPrimitiveCount;
        const VkAccelerationStructureBuildRangeInfoKHR* blasRanges[] = {&blasRange};

        VkCommandBuffer cmd = beginSingleTimeCommands();
        rt_.cmdBuildAccelerationStructures(cmd, 1, &blasBuild, blasRanges);
        endSingleTimeCommands(cmd);
        blasAddress_ = accelerationStructureAddress(blas_);

        // ---- TLAS slots ---------------------------------------------------------
        // Step 9/11: the TLAS holds 6 gameplay + entityCount_ decorative
        // instances (default 4096 -> 4102). Its instance buffer is device-local and
        // written every frame by write_tlas_instances.comp, so it needs
        // STORAGE_BUFFER usage on top of ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY
        // (the helper adds SHADER_DEVICE_ADDRESS); the TLAS build consumes it by
        // device address.
        const VkDeviceSize instanceBytes =
            sizeof(VkAccelerationStructureInstanceKHR) * totalTlasInstanceCount_;

        VkAccelerationStructureGeometryInstancesDataKHR instancesData{};
        instancesData.sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
        instancesData.arrayOfPointers = VK_FALSE;

        VkAccelerationStructureGeometryKHR tlasGeometry{};
        tlasGeometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        tlasGeometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        tlasGeometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
        tlasGeometry.geometry.instances = instancesData;

        VkAccelerationStructureBuildGeometryInfoKHR tlasBuild{};
        tlasBuild.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
        tlasBuild.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        tlasBuild.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        tlasBuild.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        tlasBuild.geometryCount = 1;
        tlasBuild.pGeometries = &tlasGeometry;

        VkAccelerationStructureBuildSizesInfoKHR tlasSizes{};
        tlasSizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
        rt_.getBuildSizes(device_, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                          &tlasBuild, &totalTlasInstanceCount_, &tlasSizes);
        tlasSize_ = tlasSizes.accelerationStructureSize;
        tlasScratchSize_ = tlasSizes.buildScratchSize;
        tlasScratchAllocationSize_ = tlasScratchSize_ + rtScratchAlignment_;

        for (TlasSlot& slot : tlasSlots_) {
            createAddressableBuffer(
                instanceBytes,
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, slot.instancesBuffer,
                slot.instancesMemory);
            slot.instancesAddress = bufferAddress(slot.instancesBuffer);

            createAddressableBuffer(tlasSize_,
                                    VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, slot.tlasBuffer,
                                    slot.tlasMemory);
            VkAccelerationStructureCreateInfoKHR tlasCreate{};
            tlasCreate.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
            tlasCreate.buffer = slot.tlasBuffer;
            tlasCreate.size = tlasSize_;
            tlasCreate.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
            check(rt_.createAccelerationStructure(device_, &tlasCreate, nullptr, &slot.tlas),
                  "vkCreateAccelerationStructureKHR");

            createAddressableBuffer(tlasScratchAllocationSize_,
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                    slot.scratchBuffer, slot.scratchMemory);
            slot.scratchAddress =
                alignUp(bufferAddress(slot.scratchBuffer), rtScratchAlignment_);
        }

        std::cout << "Ray tracing acceleration structures created:\n"
                  << "  BLAS: unit box (sprite footprint extruded from z = "
                  << (-0.5f * kRtBoxThickness) << " below the floor to z = +scale * "
                  << kRtBoxReflectionScale << " above it, " << kRtBoxPrimitiveCount
                  << " triangles, " << kRtBoxVertices.size() << " vertices), " << blasSize_
                  << " bytes, scratch " << blasSizes.buildScratchSize
                  << " bytes, deviceAddress = 0x" << std::hex << blasAddress_ << std::dec
                  << "\n"
                  << "  TLAS: " << kMaxFramesInFlight
                  << " slots (1 per frame in flight), " << totalTlasInstanceCount_
                  << " instances each (" << kRtEntityInstanceCount << " gameplay + "
                  << entityCount_ << " GPU-driven decorative), instance buffer "
                  << instanceBytes
                  << " bytes (DEVICE_LOCAL, AS_BUILD_INPUT | STORAGE | DEVICE_ADDRESS, written "
                     "by write_tlas_instances.comp), "
                  << tlasSize_ << " bytes each, scratch " << tlasScratchSize_
                  << " bytes each, first frame/slot BUILD then UPDATE every frame\n"
                  << "  scratch offset alignment = " << rtScratchAlignment_ << " bytes\n";
        // Step 11: reflection ray budget on the floor (background.frag). The main
        // planar reflection ray is always present with --reflections; small shadow
        // sample counts (1 or 2) add 2 or 1 fixed-roughness blur rays respectively.
        const uint32_t reflectionExtraRays =
            reflections_ ? std::min(kMaxReflectionBlurRays,
                                    rtSamples_ == 1 ? 2u : (rtSamples_ == 2 ? 1u : 0u))
                         : 0u;
        const uint32_t reflectionTotalRays = 1u + reflectionExtraRays;
        std::cout << "[RT] active mode: VK_KHR_ray_query (inline ray query in fragment "
                     "shaders):\n"
                     "     shadows    : " << rtSamples_ << " shadow ray(s)/pixel"
                  << (rtSamples_ > 1
                          ? " jittered over the light disk (fixed per-pixel hash)"
                          : " (center sample, 1-ray/pixel A/B baseline)")
                  << "\n"
                     "     reflections: "
                  << (reflections_
                          ? (std::to_string(reflectionTotalRays) +
                             " ray(s)/floor pixel (1 planar reflection off z = 0 into the "
                             "extruded box walls" +
                             (reflectionExtraRays > 0
                                  ? " + " + std::to_string(reflectionExtraRays) +
                                        " fixed-roughness blur ray(s) for --rt-samples " +
                                        std::to_string(rtSamples_)
                                  : "") +
                             ")")
                          : std::string("off (--reflections to enable floor reflections)"))
                  << "\n"
                     "     geometry   : sprite.frag (gameplay sprites), entity.frag (" << entityCount_
                  << " decorative entities), background.frag (floor, TLAS "
                  << totalTlasInstanceCount_ << " instances: " << kRtEntityInstanceCount
                  << " gameplay + " << entityCount_ << " decorative)\n"
                     "     LOD        : max full-RT decorative = " << rtEntityLod_
                  << (rtEntityLod_ == 0 ? " (all)" : "")
                  << ", screen-area threshold = " << rtLodThreshold_
                  << (rtLodThreshold_ > 0.0f ? " px^2" : " (count-based)")
                  << ", decimation = " << rtDecimation_ << "x" << rtDecimation_ << "\n";
    }

    // Step 9: upload the 6 gameplay entities (player + 4 FSM/MLP enemies + object,
    // still simulated on the CPU) into this frame slot's small gameplay SSBO. The
    // CPU no longer writes any TLAS instance: write_tlas_instances.comp merges
    // these 6 entries with the entityCount_ GPU-driven entities and writes all
    // 6 + entityCount_ VkAccelerationStructureInstanceKHR into the TLAS instance buffer. Called
    // after the slot's fence was waited on, so overwriting the slot is safe.
    void uploadGameplayEntities(uint32_t frameIndex) {
        auto* gameplay = static_cast<EntityGPU*>(gameplayEntityMapped_[frameIndex]);
        for (uint32_t i = 0; i < kRtEntityInstanceCount; ++i) {
            const Entity& entity = entities_[i];
            EntityGPU g{};
            g.pos = entity.pos;
            g.vel = entity.vel;
            g.rot = entity.rot;
            g.rotSpeed = entity.rotSpeed;
            g.scale = entity.scale;  // includes the FSM attack scale pulse
            g.textureIndex = entityTextureIndex(entity);
            g.flags = 0;  // gameplay entities use their CPU push-constant tint (not used here)
            gameplay[i] = g;
        }
    }

    // ---------------------------------------------------------------- uniform buffers + descriptor sets

    void createUniformBuffers() {
        const VkDeviceSize bufferSize = sizeof(CameraUBO);

        uniformBuffers_.resize(kMaxFramesInFlight);
        uniformBufferMemories_.resize(kMaxFramesInFlight);
        uniformBuffersMapped_.resize(kMaxFramesInFlight);

        for (int i = 0; i < kMaxFramesInFlight; ++i) {
            createBuffer(bufferSize, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         uniformBuffers_[i], uniformBufferMemories_[i]);
            check(vkMapMemory(device_, uniformBufferMemories_[i], 0, bufferSize, 0,
                              &uniformBuffersMapped_[i]),
                  "vkMapMemory");
        }
        std::cout << "Uniform buffers created: " << kMaxFramesInFlight << " x "
                  << bufferSize
                  << " bytes (camera viewProj + orbiting light + RT params [rtSamples, "
                     "reflections, lightDiskRadius, time], 1 update/frame).\n";
    }

    void createDescriptorPool() {
        // Every frame-in-flight set owns all kMaxTextures sampled-image slots.
        const uint32_t sampledSlots =
            static_cast<uint32_t>(kMaxFramesInFlight) * kMaxTextures;
        // Per frame-in-flight set: 6 storage buffers (particle SSBO, entity SSBO,
        // visible list, entity args, gameplay SSBO, TLAS instance buffer) + 2 for the
        // MLP set (weights + IO).
        const uint32_t storageBufferSlots =
            static_cast<uint32_t>(kMaxFramesInFlight) * 6 + 2;
        const VkDescriptorPoolSize poolSizes[] = {
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, static_cast<uint32_t>(kMaxFramesInFlight)},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, sampledSlots},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, storageBufferSlots},
            {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
             static_cast<uint32_t>(kMaxFramesInFlight)},
        };

        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.poolSizeCount = static_cast<uint32_t>(std::size(poolSizes));
        poolInfo.pPoolSizes = poolSizes;
        // kMaxFramesInFlight graphics/compute sets + 1 dedicated MLP compute set.
        poolInfo.maxSets = kMaxFramesInFlight + 1;

        check(vkCreateDescriptorPool(device_, &poolInfo, nullptr, &descriptorPool_),
              "vkCreateDescriptorPool");
        std::cout << "Descriptor pool created (" << (kMaxFramesInFlight + 1) << " sets, "
                  << sampledSlots << " sampled-image slots, " << storageBufferSlots
                  << " storage-buffer slots (" << kMaxFramesInFlight
                  << " x 6 [particle + entity + visible + args + gameplay + TLAS instances] + 2 "
                     "MLP), "
                  << kMaxFramesInFlight << " acceleration-structure slots).\n";
    }

    void createDescriptorSets() {
        const std::vector<VkDescriptorSetLayout> layouts(kMaxFramesInFlight,
                                                         descriptorSetLayout_);

        VkDescriptorSetAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool = descriptorPool_;
        allocInfo.descriptorSetCount = kMaxFramesInFlight;
        allocInfo.pSetLayouts = layouts.data();

        descriptorSets_.resize(kMaxFramesInFlight);
        check(vkAllocateDescriptorSets(device_, &allocInfo, descriptorSets_.data()),
              "vkAllocateDescriptorSets");

        // Bindless array elements: slot t = textures_[t] with the shared sampler.
        // Elements kTextureCount..kMaxTextures-1 are left unbound on purpose
        // (PARTIALLY_BOUND_BIT); no draw ever indexes them.
        std::vector<VkDescriptorImageInfo> imageInfos(textures_.size());
        for (size_t t = 0; t < textures_.size(); ++t) {
            imageInfos[t].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            imageInfos[t].imageView = textures_[t].view;
            imageInfos[t].sampler = textureSampler_;
        }

        // Binding 2: the single particle SSBO, shared by the compute shader (write)
        // and the particle vertex shader (read). Same buffer for every frame in
        // flight: access is ordered on the one graphics+compute queue by the
        // barriers recorded in each command buffer.
        VkDescriptorBufferInfo particleInfo{};
        particleInfo.buffer = particleBuffer_;
        particleInfo.offset = 0;
        particleInfo.range = sizeof(Particle) * particleCount_;

        // Step 9 shared entity buffers (bindings 4, 5, 6): same buffer for both frame
        // slots; access is ordered on the single queue by the barriers in the primary.
        VkDescriptorBufferInfo entityInfo{};
        entityInfo.buffer = entityBuffer_;
        entityInfo.offset = 0;
        entityInfo.range = sizeof(EntityGPU) * entityCount_;

        VkDescriptorBufferInfo visibleInfo{};
        visibleInfo.buffer = visibleEntityBuffer_;
        visibleInfo.offset = 0;
        visibleInfo.range = sizeof(uint32_t) * entityCount_;

        VkDescriptorBufferInfo argsInfo{};
        argsInfo.buffer = entityArgsBuffer_;
        argsInfo.offset = 0;
        argsInfo.range = sizeof(EntityDrawArgs);

        for (int i = 0; i < kMaxFramesInFlight; ++i) {
            VkDescriptorBufferInfo bufferInfo{};
            bufferInfo.buffer = uniformBuffers_[i];
            bufferInfo.offset = 0;
            bufferInfo.range = sizeof(CameraUBO);

            // Bindings 7, 8: per-frame-slot gameplay SSBO + GPU-written TLAS instances.
            VkDescriptorBufferInfo gameplayInfo{};
            gameplayInfo.buffer = gameplayEntityBuffers_[i];
            gameplayInfo.offset = 0;
            gameplayInfo.range = sizeof(EntityGPU) * kRtEntityInstanceCount;
            static_assert(kRtEntityInstanceCount == 6, "gameplay SSBO holds 6 entities");

            VkDescriptorBufferInfo tlasInstancesInfo{};
            tlasInstancesInfo.buffer = tlasSlots_[i].instancesBuffer;
            tlasInstancesInfo.offset = 0;
            tlasInstancesInfo.range =
                sizeof(VkAccelerationStructureInstanceKHR) * totalTlasInstanceCount_;

            // Binding 3: this frame slot's TLAS (written by vkCmdBuildAccelerationStructuresKHR
            // in the same command buffer, read by the fragment shaders' ray queries).
            VkWriteDescriptorSetAccelerationStructureKHR tlasInfo{};
            tlasInfo.sType =
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
            tlasInfo.accelerationStructureCount = 1;
            tlasInfo.pAccelerationStructures = &tlasSlots_[i].tlas;

            VkWriteDescriptorSet writes[9]{};
            const VkDescriptorBufferInfo* bufferInfos[9] = {
                &bufferInfo,   // 0 camera UBO
                nullptr,       // 1 bindless textures (imageInfos)
                &particleInfo, // 2 particle SSBO
                nullptr,       // 3 TLAS (tlasInfo)
                &entityInfo,   // 4 entity SSBO
                &visibleInfo,  // 5 visible list
                &argsInfo,     // 6 entity args
                &gameplayInfo, // 7 gameplay SSBO (slot i)
                &tlasInstancesInfo,  // 8 TLAS instances (slot i)
            };
            const VkDescriptorType descriptorTypes[9] = {
                VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            };
            for (uint32_t b = 0; b < 9; ++b) {
                writes[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[b].dstSet = descriptorSets_[i];
                writes[b].dstBinding = b;
                writes[b].dstArrayElement = 0;
                writes[b].descriptorType = descriptorTypes[b];
                writes[b].descriptorCount =
                    (b == 1) ? static_cast<uint32_t>(imageInfos.size()) : 1;
                if (b == 1) {
                    writes[b].pImageInfo = imageInfos.data();
                } else if (b == 3) {
                    writes[b].pNext = &tlasInfo;
                } else {
                    writes[b].pBufferInfo = bufferInfos[b];
                }
            }

            vkUpdateDescriptorSets(device_, 9, writes, 0, nullptr);
        }
        std::cout << "Descriptor sets written (9 bindings: UBO + " << textures_.size() << "/"
                  << kMaxTextures << " bindless texture slots + particle SSBO ("
                  << particleInfo.range << " bytes) + TLAS + entity SSBO ("
                  << entityInfo.range << " bytes) + visible list (" << visibleInfo.range
                  << " bytes) + entity args (" << argsInfo.range << " bytes) + gameplay SSBO ("
                  << (sizeof(EntityGPU) * kRtEntityInstanceCount)
                  << " bytes/slot) + TLAS instance buffer ("
                  << (sizeof(VkAccelerationStructureInstanceKHR) * totalTlasInstanceCount_)
                  << " bytes/slot), "
                  << (kMaxTextures - textures_.size()) << " texture slots left unbound).\n";
    }

    // Step 7: dedicated compute descriptor set for the MLP (binding 0 = weights
    // SSBO, binding 1 = 4 x MlpEnemyIo SSBO). Allocated from the shared pool.
    void createMlpDescriptorSet() {
        VkDescriptorSetAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool = descriptorPool_;
        allocInfo.descriptorSetCount = 1;
        allocInfo.pSetLayouts = &mlpDescriptorSetLayout_;
        check(vkAllocateDescriptorSets(device_, &allocInfo, &mlpDescriptorSet_),
              "vkAllocateDescriptorSets(mlp)");

        VkDescriptorBufferInfo weightInfo{};
        weightInfo.buffer = mlpWeightsBuffer_;
        weightInfo.offset = 0;
        weightInfo.range = sizeof(float) * kMlpWeightCount;

        VkDescriptorBufferInfo ioInfo{};
        ioInfo.buffer = mlpIoBuffer_;
        ioInfo.offset = 0;
        ioInfo.range = sizeof(MlpEnemyIo) * kMlpEnemyCount;

        VkWriteDescriptorSet writes[2]{};
        writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[0].dstSet = mlpDescriptorSet_;
        writes[0].dstBinding = 0;
        writes[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[0].descriptorCount = 1;
        writes[0].pBufferInfo = &weightInfo;

        writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1].dstSet = mlpDescriptorSet_;
        writes[1].dstBinding = 1;
        writes[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1].descriptorCount = 1;
        writes[1].pBufferInfo = &ioInfo;

        vkUpdateDescriptorSets(device_, 2, writes, 0, nullptr);
        std::cout << "MLP descriptor set written (binding 0: weights SSBO " << weightInfo.range
                  << " bytes, binding 1: enemy IO SSBO " << ioInfo.range << " bytes).\n";
    }

    // Step 9: one command buffer per frame in flight.
    void createCommandBuffers() {
        commandBuffers_.resize(kMaxFramesInFlight);

        VkCommandBufferAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocInfo.commandPool = commandPool_;
        allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocInfo.commandBufferCount = static_cast<uint32_t>(commandBuffers_.size());

        check(vkAllocateCommandBuffers(device_, &allocInfo, commandBuffers_.data()),
              "vkAllocateCommandBuffers");
        std::cout << "Allocated " << commandBuffers_.size()
                  << " primary command buffer(s) from the main command pool.\n";

        // Step 17: one secondary command buffer per frame in flight for the UI
        // text pass. It is reset + recorded on the main thread every frame and
        // executed right after the two worker secondaries.
        VkCommandBufferAllocateInfo uiAllocInfo{};
        uiAllocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        uiAllocInfo.commandPool = commandPool_;
        uiAllocInfo.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        uiAllocInfo.commandBufferCount = static_cast<uint32_t>(uiCommandBuffers_.size());
        check(vkAllocateCommandBuffers(device_, &uiAllocInfo, uiCommandBuffers_.data()),
              "vkAllocateCommandBuffers(ui)");
        std::cout << "Allocated " << uiCommandBuffers_.size()
                  << " UI text secondary command buffer(s) (recorded on the main thread).\n";
    }

    // Step 10: create pipeline cache for faster pipeline creation on subsequent runs
    void createPipelineCache() {
        pipelineCachePath_ = executableDir() / "pipeline.cache";

        VkPipelineCacheCreateInfo cacheInfo{};
        cacheInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;

        // Try to load existing cache
        std::vector<char> cacheData;
        if (std::filesystem::exists(pipelineCachePath_)) {
            std::ifstream file(pipelineCachePath_, std::ios::ate | std::ios::binary);
            if (file.is_open()) {
                const std::streamsize size = file.tellg();
                if (size > 0) {
                    cacheData.resize(static_cast<size_t>(size));
                    file.seekg(0);
                    file.read(cacheData.data(), size);
                    cacheInfo.initialDataSize = cacheData.size();
                    cacheInfo.pInitialData = cacheData.data();
                    pipelineCacheLoaded_ = true;
                    std::cout << "Pipeline cache loaded from " << pipelineCachePath_.string()
                              << " (" << cacheData.size() << " bytes)\n";
                }
            }
        }

        check(vkCreatePipelineCache(device_, &cacheInfo, nullptr, &pipelineCache_),
              "vkCreatePipelineCache");

        if (!pipelineCacheLoaded_) {
            std::cout << "Pipeline cache created (first run, no cache file found)\n";
        }
    }

    // Step 8 (multi-thread recording): each worker gets its own command pool on
    // the graphics queue family and one secondary command buffer per frame in
    // flight, then a persistent std::thread is started. Pools/buffers are created
    // on the main thread before the worker thread touches them; after that the
    // main thread only resets/executes the secondary through the submitted primary
    // after the worker has finished recording it.
    void createRecordingWorkers() {
        std::cout << "\nMulti-thread command buffer recording (secondary command buffers):\n";
        for (uint32_t w = 0; w < kRecordingWorkerCount; ++w) {
            RecordingWorker& worker = recordingWorkers_[w];
            VkCommandPoolCreateInfo poolInfo{};
            poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            poolInfo.queueFamilyIndex = *queueFamilies_.graphics;
            check(vkCreateCommandPool(device_, &poolInfo, nullptr, &worker.pool),
                  "vkCreateCommandPool(worker)");

            VkCommandBufferAllocateInfo allocInfo{};
            allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            allocInfo.commandPool = worker.pool;
            allocInfo.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
            allocInfo.commandBufferCount =
                static_cast<uint32_t>(worker.secondary.size());
            check(vkAllocateCommandBuffers(device_, &allocInfo, worker.secondary.data()),
                  "vkAllocateCommandBuffers(worker)");

            std::cout << "  worker " << w << ": own command pool (graphics family "
                      << *queueFamilies_.graphics << ") + " << worker.secondary.size()
                      << " secondary command buffer(s) (one per frame in flight)\n";
        }
        for (uint32_t w = 0; w < kRecordingWorkerCount; ++w) {
            recordingWorkers_[w].thread =
                std::thread([this, w]() { recordingWorkerLoop(w); });
        }
        std::cout << "  " << kRecordingWorkerCount
                  << " worker threads started: worker 0 records the ray-traced background + "
                     "entities[0..2], worker 1 records entities[3..5] + the particle "
                     "task/mesh draw + bullets; the main thread records compute + TLAS in the "
                     "primary buffer and the UI text secondary concurrently, then the primary "
                     "executes all secondaries (UI text last) in the render pass and submits "
                     "once on graphics queue family "
                  << *queueFamilies_.graphics << ".\n";
    }

    // Step 8: persistent worker loop. It waits for a job generation bump, records
    // its own secondary command buffer for the requested frame slot/image, stores
    // any exception for the main thread and marks the job done.
    void recordingWorkerLoop(uint32_t workerIndex) {
        RecordingWorker& worker = recordingWorkers_[workerIndex];
        uint32_t seenGeneration = 0;
        for (;;) {
            VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
            uint32_t imageIndex = 0;
            uint32_t frameIndex = 0;
            {
                std::unique_lock<std::mutex> lock(worker.mutex);
                worker.cv.wait(lock, [&] {
                    return worker.stop || worker.generation != seenGeneration;
                });
                if (worker.stop) {
                    break;
                }
                seenGeneration = worker.generation;
                commandBuffer = worker.jobCommandBuffer;
                imageIndex = worker.jobImageIndex;
                frameIndex = worker.jobFrameIndex;
            }

            std::exception_ptr error;
            double recordMs = 0.0;
            try {
                const auto recordStart = std::chrono::steady_clock::now();
                recordSecondaryCommandBuffer(commandBuffer, imageIndex, frameIndex,
                                             workerIndex);
                recordMs = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - recordStart)
                               .count();
            } catch (...) {
                error = std::current_exception();
            }

            {
                std::lock_guard<std::mutex> lock(worker.mutex);
                worker.error = error;
                worker.lastRecordMs = recordMs;
                worker.done = true;
            }
            worker.cv.notify_all();
        }
    }

    // Step 8: wake both worker threads for this frame slot. Called before the main
    // thread starts recording the primary buffer so secondary recording overlaps
    // compute + TLAS recording on the main thread.
    void dispatchRecordingWorkers(uint32_t imageIndex, uint32_t frameIndex) {
        recordingWindowStart_ = std::chrono::steady_clock::now();
        for (uint32_t w = 0; w < kRecordingWorkerCount; ++w) {
            RecordingWorker& worker = recordingWorkers_[w];
            {
                std::lock_guard<std::mutex> lock(worker.mutex);
                worker.jobCommandBuffer = worker.secondary[frameIndex];
                worker.jobImageIndex = imageIndex;
                worker.jobFrameIndex = frameIndex;
                worker.error = nullptr;
                worker.done = false;
                ++worker.generation;
            }
            worker.cv.notify_all();
        }
        recordingJobs_ += kRecordingWorkerCount;
    }

    // Step 8: wait until both secondaries for this frame are recorded, rethrow a
    // worker-side recording error on the main thread, and collect timing stats.
    void waitForRecordingWorkers() {
        double workerRecordSumMs = 0.0;
        double workerTimes[kRecordingWorkerCount] = {0.0, 0.0};
        for (uint32_t w = 0; w < kRecordingWorkerCount; ++w) {
            RecordingWorker& worker = recordingWorkers_[w];
            std::exception_ptr error;
            double recordMs = 0.0;
            {
                std::unique_lock<std::mutex> lock(worker.mutex);
                worker.cv.wait(lock, [&] { return worker.done; });
                error = worker.error;
                recordMs = worker.lastRecordMs;
            }
            workerRecordSumMs += recordMs;
            workerTimes[w] = recordMs;
            if (error) {
                std::rethrow_exception(error);
            }
        }
        cpuLastWorkerAvgMs_ = workerRecordSumMs / static_cast<double>(kRecordingWorkerCount);
        
        // Step 13b: worker balance detection (>30% imbalance)
        // Log imbalance if worker time differs from average by >30% (max 5 logs)
        static uint32_t imbalanceLogCount = 0;
        const double imbalanceThreshold = 0.30;  // 30%
        for (uint32_t w = 0; w < kRecordingWorkerCount; ++w) {
            if (cpuLastWorkerAvgMs_ > 0.0) {
                double deviation = std::abs(workerTimes[w] - cpuLastWorkerAvgMs_) / cpuLastWorkerAvgMs_;
                if (deviation > imbalanceThreshold && imbalanceLogCount < 5) {
                    std::cout << "[WorkerBalance] Worker " << w << " imbalance: "
                              << std::fixed << std::setprecision(2) << (deviation * 100.0) << "% "
                              << "(avg=" << cpuLastWorkerAvgMs_ << " ms, worker=" << workerTimes[w] << " ms)\n"
                              << std::defaultfloat << std::setprecision(6);
                    ++imbalanceLogCount;
                }
            }
        }
        
        const double elapsedMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - recordingWindowStart_).count();
        recordingWindowMsSum_ += elapsedMs;
        recordingWindowSamples_ += 1;
    }

    static double elapsedMs(std::chrono::steady_clock::time_point start) {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - start)
            .count();
    }

    // Step 11 CPU frame profiling: called once per main-loop iteration after render().
    // Accumulates every phase into the current 60-frame window and the overall run,
    // logs a window line every kStageLogInterval frames (--no-vsync included).
    void recordCpuProfileFrame(double frameMs) {
        cpuLastMs_[kCpuPhaseFrame] = frameMs;
        for (uint32_t phase = 0; phase < kCpuPhaseCount; ++phase) {
            cpuWindowSumMs_[phase] += cpuLastMs_[phase];
            cpuOverallSumMs_[phase] += cpuLastMs_[phase];
        }
        cpuWorkerWindowSumMs_ += cpuLastWorkerAvgMs_;
        cpuWorkerOverallSumMs_ += cpuLastWorkerAvgMs_;
        ++cpuWindowFrames_;
        ++cpuOverallFrames_;

        if (cpuWindowFrames_ >= kStageLogInterval) {
            const double now = glfwGetTime();
            const double windowSeconds = std::max(cpuWindowStartTime_ > 0.0
                                                      ? now - cpuWindowStartTime_
                                                      : 0.0,
                                                  1e-6);
            const double frames = static_cast<double>(cpuWindowFrames_);
            auto avg = [&](uint32_t phase) {
                return cpuWindowSumMs_[phase] / frames;
            };
            std::cout << "[Step 11 CPU] frame " << framesSubmitted_
                      << ": CPU frame=" << std::fixed << std::setprecision(3)
                      << avg(kCpuPhaseFrame) << " ms (setup=" << avg(kCpuPhaseSetup)
                      << ", fence_wait=" << avg(kCpuPhaseFenceWait)
                      << ", acquire=" << avg(kCpuPhaseAcquire)
                      << ", record=" << avg(kCpuPhaseRecord)
                      << " [workers avg=" << (cpuWorkerWindowSumMs_ / frames)
                      << "], submit=" << avg(kCpuPhaseSubmit)
                      << ", present=" << avg(kCpuPhasePresent) << "), window "
                      << std::setprecision(1) << (frames / windowSeconds)
                      << " FPS (wall)\n"
                      << std::defaultfloat << std::setprecision(6);
            cpuWindowSumMs_.fill(0.0);
            cpuWorkerWindowSumMs_ = 0.0;
            cpuWindowFrames_ = 0;
            cpuWindowStartTime_ = now;
        }
    }

    // Step 11 summary: average CPU phases + GPU stage total + computed bottleneck.
    void logCpuProfileSummary(double elapsedSeconds) {
        if (cpuOverallFrames_ == 0) {
            return;
        }
        const double frames = static_cast<double>(cpuOverallFrames_);
        auto avgCpu = [&](uint32_t phase) {
            return cpuOverallSumMs_[phase] / frames;
        };
        const double cpuFrameAvg = avgCpu(kCpuPhaseFrame);
        const double workerAvg = cpuWorkerOverallSumMs_ / frames;

        double gpuComputeAvg = 0.0;
        double gpuPassAvg = 0.0;
        uint64_t gpuSamples = 0;
        if (stageStats_[kStageFragment].samples > 0) {
            gpuSamples = stageStats_[kStageFragment].samples;
            for (uint32_t stage = 0; stage < kStageFragment; ++stage) {
                const StageTimingStats& stats = stageStats_[stage];
                if (stats.samples > 0) {
                    gpuComputeAvg += stats.sum / static_cast<double>(stats.samples);
                }
            }
            const StageTimingStats& fragStats = stageStats_[kStageFragment];
            const StageTimingStats& meshStats = stageStats_[kStageMesh];
            const double fragAvg = fragStats.samples > 0
                                       ? fragStats.sum / static_cast<double>(fragStats.samples)
                                       : 0.0;
            const double meshAvg = meshStats.samples > 0
                                       ? meshStats.sum / static_cast<double>(meshStats.samples)
                                       : 0.0;
            gpuPassAvg = std::max(fragAvg, meshAvg);
        }
        const double gpuTotalAvg = gpuComputeAvg + gpuPassAvg;

        const double presentAvg = avgCpu(kCpuPhasePresent);
        // CPU work outside vkQueuePresentKHR: with --no-vsync, present time is
        // inflated whenever the swapchain queue backs up on unfinished GPU work,
        // so the honest CPU-vs-GPU comparison uses the non-present CPU work.
        const double cpuNonPresentAvg = std::max(cpuFrameAvg - presentAvg, 0.0);
        uint32_t topCpuPhase = kCpuPhaseSetup;
        uint32_t topNonPresentPhase = kCpuPhaseSetup;
        for (uint32_t phase = kCpuPhaseSetup; phase <= kCpuPhasePresent; ++phase) {
            if (avgCpu(phase) > avgCpu(topCpuPhase)) {
                topCpuPhase = phase;
            }
        }
        for (uint32_t phase = kCpuPhaseSetup; phase <= kCpuPhaseSubmit; ++phase) {
            if (avgCpu(phase) > avgCpu(topNonPresentPhase)) {
                topNonPresentPhase = phase;
            }
        }
        const double wallSeconds = std::max(elapsedSeconds, 1e-9);
        const double wallFps = static_cast<double>(cpuOverallFrames_) / wallSeconds;
        std::cout << "Step 11 CPU profile summary (" << cpuOverallFrames_ << " frames):\n"
                  << "  CPU frame avg " << std::fixed << std::setprecision(3) << cpuFrameAvg
                  << " ms = setup " << avgCpu(kCpuPhaseSetup) << " + fence_wait "
                  << avgCpu(kCpuPhaseFenceWait) << " + acquire " << avgCpu(kCpuPhaseAcquire)
                  << " + record " << avgCpu(kCpuPhaseRecord) << " (workers " << workerAvg
                  << ") + submit " << avgCpu(kCpuPhaseSubmit) << " + present " << presentAvg
                  << " ms; CPU non-present " << cpuNonPresentAvg << " ms; wall " << wallFps
                  << " FPS.\n";
        if (gpuSamples > 0) {
            std::cout << "  GPU total avg " << gpuTotalAvg << " ms = compute stages "
                      << gpuComputeAvg << " + render pass (max(fragment_rt, mesh_rt)) "
                      << gpuPassAvg << " ms (" << gpuSamples
                      << " timestamp samples; fragment_rt and mesh_rt both bracket the render pass "
                         "and are counted once).\n";
        } else {
            std::cout << "  GPU total avg: unavailable (timestamp queries unsupported).\n";
        }
        const double topMs = avgCpu(topCpuPhase);
        const double topShare = cpuFrameAvg > 1e-9 ? 100.0 * topMs / cpuFrameAvg : 0.0;
        const double topNonPresentMs = avgCpu(topNonPresentPhase);
        const char* topNonPresentName = cpuPhaseName(topNonPresentPhase);
        if (!noVsync_) {
            std::cout << "  Bottleneck: vsync-paced (present-pacing " << presentAvg
                      << " ms of the " << cpuFrameAvg << " ms frame; wall " << wallFps
                      << " FPS); GPU total " << gpuTotalAvg << " ms vs CPU non-present "
                      << cpuNonPresentAvg << " ms (largest non-present phase " << topNonPresentName
                      << "=" << topNonPresentMs
                      << " ms). Use --no-vsync to expose real CPU/GPU headroom.\n";
        } else if (gpuSamples > 0 && gpuTotalAvg > 0.0 &&
                   cpuNonPresentAvg > gpuTotalAvg * 1.15 && cpuNonPresentAvg > 0.0) {
            std::cout << "  Bottleneck: CPU-bound (CPU non-present " << cpuNonPresentAvg
                      << " ms > GPU total " << gpuTotalAvg
                      << " ms); largest non-present CPU phase " << topNonPresentName << "="
                      << topNonPresentMs << " ms (record includes waiting for worker secondaries: "
                      << workerAvg << " ms worker avg) + present " << presentAvg
                      << " ms. --no-vsync headroom is limited by the CPU submission/recording path "
                         "(record+workers, submit, acquire) and present overhead, not GPU stage time.\n";
        } else if (gpuSamples > 0 && gpuTotalAvg > 0.0 &&
                   gpuTotalAvg > cpuNonPresentAvg * 1.15) {
            std::cout << "  Bottleneck: GPU-bound (GPU total " << gpuTotalAvg
                      << " ms > CPU non-present " << cpuNonPresentAvg
                      << " ms); vkQueuePresentKHR " << presentAvg
                      << " ms is mostly swapchain back-pressure waiting for the GPU; largest "
                         "non-present CPU phase "
                      << topNonPresentName << "=" << topNonPresentMs
                      << " ms. --no-vsync headroom is limited by the GPU render pass (fragment "
                         "RT shadow/reflection rays + mesh), not CPU submission.\n";
        } else {
            std::cout << "  Bottleneck: balanced (GPU total " << gpuTotalAvg
                      << " ms vs CPU non-present " << cpuNonPresentAvg
                      << " ms within 15%); CPU frame " << cpuFrameAvg << " ms = non-present work + "
                      << presentAvg << " ms present; largest CPU phase " << cpuPhaseName(topCpuPhase)
                      << "=" << topMs << " ms (" << std::setprecision(1) << topShare
                      << "% of CPU frame), largest non-present phase " << topNonPresentName << "="
                      << topNonPresentMs
                      << " ms. --no-vsync headroom is shared by the GPU render pass and the CPU "
                         "record/present path.\n";
        }
        std::cout << std::defaultfloat << std::setprecision(6);
    }

    // Step 8: stop and join the worker threads (called from cleanup before the
    // worker command pools are destroyed).
    void shutdownRecordingWorkers() {
        for (RecordingWorker& worker : recordingWorkers_) {
            {
                std::lock_guard<std::mutex> lock(worker.mutex);
                worker.stop = true;
            }
            worker.cv.notify_all();
        }
        for (RecordingWorker& worker : recordingWorkers_) {
            if (worker.thread.joinable()) {
                worker.thread.join();
            }
        }
    }

    // Step 10: per-frame semaphores/fences + per-swapchain-image render-finished semaphores.
    void createSyncObjects() {
        imageAvailableSemaphores_.resize(kMaxFramesInFlight);
        inFlightFences_.resize(kMaxFramesInFlight);

        VkSemaphoreCreateInfo semaphoreInfo{};
        semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

        VkFenceCreateInfo fenceInfo{};
        fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;

        for (int i = 0; i < kMaxFramesInFlight; ++i) {
            check(vkCreateSemaphore(device_, &semaphoreInfo, nullptr,
                                    &imageAvailableSemaphores_[i]),
                  "vkCreateSemaphore");
            check(vkCreateFence(device_, &fenceInfo, nullptr, &inFlightFences_[i]),
                  "vkCreateFence");
        }

        // Step 10: create timeline semaphore for frame synchronization
        VkSemaphoreTypeCreateInfo timelineCreateInfo{};
        timelineCreateInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
        timelineCreateInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        timelineCreateInfo.initialValue = 0;

        semaphoreInfo.pNext = &timelineCreateInfo;
        check(vkCreateSemaphore(device_, &semaphoreInfo, nullptr, &timelineSemaphore_),
              "vkCreateSemaphore(timeline)");
        semaphoreInfo.pNext = nullptr;

        createRenderFinishedSemaphores();
        std::cout << "Synchronization objects created (" << kMaxFramesInFlight
                  << " frames in flight, " << renderFinishedSemaphores_.size()
                  << " swapchain images, timeline semaphore).\n";
    }

    void createRenderFinishedSemaphores() {
        renderFinishedSemaphores_.resize(swapchainImages_.size());

        VkSemaphoreCreateInfo semaphoreInfo{};
        semaphoreInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;

        for (auto& semaphore : renderFinishedSemaphores_) {
            check(vkCreateSemaphore(device_, &semaphoreInfo, nullptr, &semaphore),
                  "vkCreateSemaphore");
        }
    }

    // ---------------------------------------------------------------- view / camera helpers

    float viewAspect() const {
        return swapchainExtent_.height > 0
            ? static_cast<float>(swapchainExtent_.width) /
                  static_cast<float>(swapchainExtent_.height)
            : 1.0f;
    }

    // Visible half-size of the z = 0 plane in world units.
    float viewHalfHeight() const {
        return kCameraDistance * std::tan(kFovYDegrees * kPi / 360.0f);
    }

    float viewHalfWidth() const {
        return viewHalfHeight() * viewAspect();
    }

    ViewBounds viewBounds() const {
        return {viewHalfWidth(), viewHalfHeight()};
    }

    // ---------------------------------------------------------------- game logic

    // Called once per frame with the elapsed time in seconds.
    // Movement is speed * dt, so it is independent of the frame rate.
    // Vulkan is not touched here: input + pure game logic (AABB, FSM) only.
    void updateGame(float dt) {
        if (glfwGetKey(window_, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
            glfwSetWindowShouldClose(window_, GLFW_TRUE);
        }

        // Step 16: Game state handling - if Won/Lost, freeze gameplay but allow ESC to quit
        if (gameState_ != game::GameState::Playing) {
            return;
        }

        // Track game time for win condition
        gameTime_ += dt;

        // Update player invulnerability
        game::updatePlayerInvuln(entities_[0], dt);

        float dirX = 0.0f;
        float dirY = 0.0f;

        if (glfwGetKey(window_, GLFW_KEY_A) == GLFW_PRESS ||
            glfwGetKey(window_, GLFW_KEY_LEFT) == GLFW_PRESS) {
            dirX -= 1.0f;
        }
        if (glfwGetKey(window_, GLFW_KEY_D) == GLFW_PRESS ||
            glfwGetKey(window_, GLFW_KEY_RIGHT) == GLFW_PRESS) {
            dirX += 1.0f;
        }
        if (glfwGetKey(window_, GLFW_KEY_W) == GLFW_PRESS ||
            glfwGetKey(window_, GLFW_KEY_UP) == GLFW_PRESS) {
            dirY += 1.0f;
        }
        if (glfwGetKey(window_, GLFW_KEY_S) == GLFW_PRESS ||
            glfwGetKey(window_, GLFW_KEY_DOWN) == GLFW_PRESS) {
            dirY -= 1.0f;
        }

        // entities_[0] is the player. Normalize so diagonal movement is not faster.
        Entity& player = entities_[0];
        const float length = std::sqrt(dirX * dirX + dirY * dirY);
        if (length > 0.0f) {
            dirX /= length;
            dirY /= length;
            // Store last input direction for bullet firing
            player.lastInputDir = {dirX, dirY};
            player.pos.x += dirX * kPlayerSpeed * dt;
            player.pos.y += dirY * kPlayerSpeed * dt;
        }

        const ViewBounds bounds = viewBounds();
        keepInsideView(player, bounds, false, false);
        playerMoving_ = length > 0.0f;

        // Step 16: Fire bullet on Space key
        if (glfwGetKey(window_, GLFW_KEY_SPACE) == GLFW_PRESS) {
            fireCooldownTimer_ -= dt;
            if (fireCooldownTimer_ <= 0.0f) {
                if (game::tryFireBullet(bullets_.data(), kMaxBullets, player, fireCooldown_, bulletSpeed_, bulletLife_)) {
                    fireCooldownTimer_ = fireCooldown_;
                    audio_play(&audioEngineMember_, 0 /* fire */);
                }
            }
        } else {
            fireCooldownTimer_ = std::max(0.0f, fireCooldownTimer_ - dt);
        }

        // Enemy MLP (step 7): if a GPU batch arrived since the last frame, apply
        // its argmax states now (with FSM fallback for invalid/uncertain rows).
        // Between ~10 Hz decisions enemies keep executing the behaviour of
        // their current state via updateEnemyBehavior().
        applyMlpDecisions(player.pos);

        for (size_t i = 1; i < entities_.size(); ++i) {
            Entity& entity = entities_[i];

            if (entity.kind == EntityKind::Enemy) {
                // Dead enemies are owned by updateEnemyRespawn(): no behaviour,
                // rotation, MLP/FSM transitions or stateTime updates here.
                if (entity.state == EnemyState::Dead) {
                    continue;
                }
                if (mlpEnabled_) {
                    updateEnemyBehavior(entity, player.pos, bounds, dt);
                } else {
                    // --fsm: pure C++ FSM path, identical to steps 4-6.
                    const EnemyState previous = entity.state;
                    updateEnemy(entity, player.pos, bounds, dt);

                    if (entity.state != previous) {
                        std::cout << "[FSM] enemy[" << i << "]: "
                                  << enemyStateName(previous) << " -> "
                                  << enemyStateName(entity.state)
                                  << " (dist=" << distance(entity.pos, player.pos) << ")\n";
                    }
                }
            } else {
                // Static object: only spins in place.
                entity.rot += entity.rotSpeed * dt;
                keepInsideView(entity, bounds, true, false);
            }
        }

        // Step 16: Update bullets ONCE per frame (the duplicate call at the top of
        // updateGame was removed: it doubled speed/halved lifetime), then resolve
        // bullet -> enemy collisions.
        game::updateBullets(bullets_.data(), kMaxBullets, bounds, dt);
        const uint32_t bulletHits =
            game::processBulletCollisions(bullets_.data(), kMaxBullets, entities_.data(), entities_.size());
        // Step 18: only play when a bullet actually connected.
        if (bulletHits > 0) {
            audio_play(&audioEngineMember_, 1 /* hit_enemy */);
        }

        // Step 16: Process enemy respawn. Step 18: snapshot enemy HP/state first so
        // the death and respawn sounds fire on the real transition instead of every
        // frame.
        int hpBefore[16];
        bool deadBefore[16];
        int snapshotCount = 0;
        for (const Entity& entity : entities_) {
            if (entity.kind == EntityKind::Enemy && snapshotCount < 16) {
                hpBefore[snapshotCount] = entity.hp;
                deadBefore[snapshotCount] = entity.state == EnemyState::Dead;
                ++snapshotCount;
            }
        }

        game::updateEnemyRespawn(entities_.data(), entities_.size(), dt, respawnTime_);

        {
            int index = 0;
            bool enemyDied = false;
            bool enemyRespawned = false;
            for (const Entity& entity : entities_) {
                if (entity.kind != EntityKind::Enemy || index >= snapshotCount) {
                    break;
                }
                if (hpBefore[index] > 0 && entity.hp <= 0) {
                    enemyDied = true;
                }
                if (deadBefore[index] && entity.state != EnemyState::Dead) {
                    enemyRespawned = true;
                }
                ++index;
            }
            if (enemyDied) {
                audio_play(&audioEngineMember_, 2 /* enemy_death */);
            }
            if (enemyRespawned) {
                audio_play(&audioEngineMember_, 3 /* enemy_respawn */);
            }
        }

        // Step 16: Process enemy-player damage (only Attack state enemies)
        const int playerHpBefore = entities_[0].hp;
        game::processEnemyPlayerDamage(entities_[0], entities_.data(), entities_.size(), dt, invulnTime_);
        // Step 18: only play when the player actually lost HP.
        if (entities_[0].hp != playerHpBefore) {
            audio_play(&audioEngineMember_, 4 /* player_hit */);
        }

        // Step 16: Check win/lose conditions
        gameState_ = game::checkWinLose(entities_[0], surviveTime_, gameTime_);
        if (gameState_ == game::GameState::Won) {
            audio_play(&audioEngineMember_, 5 /* win */);
            std::cout << "[Game] WON - Survived " << surviveTime_ << " seconds!\n";
        } else if (gameState_ == game::GameState::Lost) {
            audio_play(&audioEngineMember_, 6 /* lose */);
            std::cout << "[Game] LOST - Player HP reached 0\n";
        }

        // Log survive progress every 10 seconds
        if (gameState_ == game::GameState::Playing && static_cast<int>(gameTime_) % 10 == 0 && 
            static_cast<int>(gameTime_ - dt) % 10 != 0) {
            std::cout << "[Game] Survived " << static_cast<int>(gameTime_) << " / " << surviveTime_ << " seconds\n";
        }
    }

    // ---------------------------------------------------------------- per-frame camera UBO update

    // One camera UBO per frame in flight, written once per frame before recording.
    void updateCameraUBO(uint32_t frameIndex) {
        const Mat4 view = lookAtMatrix(camera_.eye, camera_.target, camera_.up);
        const Mat4 projection = perspectiveMatrix(
            camera_.fovYDegrees * kPi / 180.0f, viewAspect(),
            camera_.nearPlane, camera_.farPlane);

        // Orbiting point light for the ray-traced 2D shadows / lighting (the
        // light travels on an ellipse inside the visible gameplay plane).
        const float lightAngle = simulationTime_ * kLightOrbitSpeed;
        uboLight_.r = std::cos(lightAngle) * kLightOrbitRadiusX;
        uboLight_.g = std::sin(lightAngle) * kLightOrbitRadiusY;
        uboLight_.b = kLightIntensity;
        uboLight_.a = simulationTime_;

        CameraUBO ubo{};
        ubo.viewProj = multiply(projection, view);
        ubo.light = uboLight_;
        // Step 11: RT parameters (x = shadow ray count, y = reflections enabled,
        // z = light disk radius for soft shadows, w = simulation time).
        ubo.rtParams = {static_cast<float>(rtSamples_), reflections_ ? 1.0f : 0.0f,
                        kLightDiskRadius, simulationTime_};
        // Step 15: Reflection parameters (x = decimation factor, y/z/w = reserved).
        ubo.reflParams = {static_cast<float>(reflectionDecimation_), 0.0f, 0.0f, 0.0f};
        std::memcpy(uniformBuffersMapped_[frameIndex], &ubo, sizeof(ubo));
    }

    // Step 16: per-sprite tint (multiplied with the texture in the fragment
    // shader). Enemies use their FSM colour; the player blinks at 8 Hz while
    // invulnerable: light red on the positive half of sin(2*pi*8*t), normal
    // (white) otherwise. Blinking stops once the game is Won/Lost (frozen).
    Vec4 entityTint(const Entity& entity) const {
        if (entity.kind == EntityKind::Player && entity.invulnTimer > 0.0f &&
            gameState_ == game::GameState::Playing) {
            if (std::sin(2.0f * kPi * 8.0f * simulationTime_) > 0.0f) {
                return {1.0f, 0.40f, 0.40f, 1.0f};
            }
            return {1.0f, 1.0f, 1.0f, 1.0f};
        }
        return entity.kind == EntityKind::Enemy
            ? enemyStateTint(entity.state)
            : Vec4{1.0f, 1.0f, 1.0f, 1.0f};
    }

    // Per-sprite model matrix: translate * rotate around Z * scale.
    static Mat4 entityModelMatrix(const Entity& entity) {
        return multiply(
            multiply(translationMatrix(entity.pos.x, entity.pos.y, 0.0f),
                     rotationZMatrix(entity.rot)),
            scaleMatrix(entity.scale));
    }

    // Step 16: bullet model matrix (no rotation, small scale)
    static Mat4 bulletModelMatrix(const game::Bullet& bullet) {
        return multiply(
            translationMatrix(bullet.pos.x, bullet.pos.y, 0.0f),
            scaleMatrix(0.12f));  // bullet scale
    }

    // ---------------------------------------------------------------- Step 17: bitmap-font UI text
    // The HUD is rebuilt from the live game state every frame (no caching):
    //   top-left  "HP: h/m"     red <= 1, yellow == 2, white >= 3
    //   top-right "TIME: s"     ceil(surviveTime - elapsed), 0 once Won; light red <= 10
    //   centre    "YOU WIN" / "YOU LOSE"  large, yellow / red, only when Won/Lost
    //   bottom    "ESC: QUIT | WASD: MOVE | SPACE: FIRE"  small, grey
    // Each non-space glyph is one push constant (112 B, uiFlags = 1, uvRect =
    // its atlas cell) + vkCmdDrawIndexed(6) on the existing sprite pipeline.
    // Layout is computed in NDC from a 1280x720 design space scaled by the
    // current swapchain height, with the horizontal unit multiplied by H/W so
    // glyph cells stay square at any window size / aspect ratio, and anchored
    // to the left/right edges, horizontal centre and vertical centre.
    struct UiTextRun {
        std::string text;
        float xNdc = 0.0f;     // anchor: left edge (0), horizontal centre (1) or right edge (2)
        float yTopNdc = 0.0f;  // top of the glyph cell row in NDC
        float cellPx = 32.0f;  // on-screen glyph cell height in design pixels (720 reference height)
        Vec4 tint{1.0f, 1.0f, 1.0f, 1.0f};
        uint32_t align = 0;    // 0 = left, 1 = centre, 2 = right
    };
    static constexpr uint32_t kMaxUiRuns = 4;

    enum UiAlign : uint32_t { kUiAlignLeft = 0, kUiAlignCenter = 1, kUiAlignRight = 2 };

    // Step 17: draw one text run. Each non-space glyph emits exactly one
    // 112-byte push constant (uiFlags = 1, uvRect = its atlas cell) followed by
    // vkCmdDrawIndexed(6, 1, 0, 0, 0) on the sprite pipeline. (xNdc, yTopNdc)
    // is the row anchor: the left edge, the horizontal centre or the right edge
    // of the text, plus the top of the glyph cells. ux / uy convert design
    // pixels (1280x720 reference, see recordUiCommandBuffer) to NDC.
    void drawText(VkCommandBuffer commandBuffer, const std::string& text, float xNdc,
                  float yTopNdc, float cellPx, const Vec4& tint, UiAlign align, float ux,
                  float uy, uint64_t& glyphCount) const {
        const float advanceNdc = cellPx * kFontAdvanceRatio * ux;
        const float textNdc = advanceNdc * static_cast<float>(text.size());
        float xStartNdc = xNdc;
        if (align == kUiAlignCenter) {
            xStartNdc -= textNdc * 0.5f;
        } else if (align == kUiAlignRight) {
            xStartNdc -= textNdc;
        }
        const float cyNdc = yTopNdc + cellPx * 0.5f * uy;
        const float wNdc = cellPx * ux;
        const float hNdc = -cellPx * uy;  // negative: flips the quad upright in Vulkan NDC
        const float uStep = 1.0f / static_cast<float>(kFontColumns);
        const float vStep = 1.0f / static_cast<float>(kFontRows);

        for (size_t i = 0; i < text.size(); ++i) {
            const char c = text[i];
            if (c == ' ') {
                continue;  // space only advances the pen, nothing to draw
            }
            const uint32_t glyph = uiGlyphIndex(c);
            const uint32_t col = glyph % kFontColumns;
            const uint32_t row = glyph / kFontColumns;

            PushConstants push{};
            push.model = uiGlyphMatrix(xStartNdc + advanceNdc * (static_cast<float>(i) + 0.5f),
                                       cyNdc, wNdc, hNdc);
            push.tint = tint;
            push.textureIndex = static_cast<int32_t>(kTextureFont);
            push.uiFlags = 1;  // unlit UI glyph: NDC model + uvRect cell
            push.uvRect = {static_cast<float>(col) * uStep,
                           static_cast<float>(row) * vStep,
                           static_cast<float>(col + 1) * uStep,
                           static_cast<float>(row + 1) * vStep};
            vkCmdPushConstants(commandBuffer, pipelineLayout_,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(push), &push);
            vkCmdDrawIndexed(commandBuffer, static_cast<uint32_t>(indices_.size()), 1, 0, 0, 0);
            ++glyphCount;
        }
    }

    // Alignment helpers: the text starts at xNdc, is centred on xNdc, or ends at xNdc.
    void drawTextLeft(VkCommandBuffer commandBuffer, const std::string& text, float xNdc,
                      float yTopNdc, float cellPx, const Vec4& tint, float ux, float uy,
                      uint64_t& glyphCount) const {
        drawText(commandBuffer, text, xNdc, yTopNdc, cellPx, tint, kUiAlignLeft, ux, uy,
                 glyphCount);
    }
    void drawTextCenter(VkCommandBuffer commandBuffer, const std::string& text, float xNdc,
                        float yTopNdc, float cellPx, const Vec4& tint, float ux, float uy,
                        uint64_t& glyphCount) const {
        drawText(commandBuffer, text, xNdc, yTopNdc, cellPx, tint, kUiAlignCenter, ux, uy,
                 glyphCount);
    }
    void drawTextRight(VkCommandBuffer commandBuffer, const std::string& text, float xNdc,
                       float yTopNdc, float cellPx, const Vec4& tint, float ux, float uy,
                       uint64_t& glyphCount) const {
        drawText(commandBuffer, text, xNdc, yTopNdc, cellPx, tint, kUiAlignRight, ux, uy,
                 glyphCount);
    }

    // ASCII 0x20..0x7F -> atlas cell index (0..95); anything else draws '?'.
    static uint32_t uiGlyphIndex(char c) {
        const unsigned char u = static_cast<unsigned char>(c);
        const uint32_t cp =
            (u < kFontFirstChar || u > kFontLastChar) ? static_cast<uint32_t>('?') : u;
        return cp - kFontFirstChar;
    }

    // Model matrix mapping the unit quad (+-0.5) to an NDC rectangle centred at
    // (cx, cy) with size (width, height). Used only by UI glyphs, whose vertex
    // shader path writes pc.model straight to gl_Position (camera bypassed).
    // Vulkan NDC +y points down the screen while the quad's top vertices
    // (inPosition.y = +0.5, texCoord v = 0) must stay at the cell top, so UI
    // glyphs pass a negative height to flip the quad upright.
    static Mat4 uiGlyphMatrix(float cx, float cy, float width, float height) {
        Mat4 r{};
        r.m[0][0] = width;
        r.m[1][1] = height;
        r.m[2][2] = 1.0f;
        r.m[3][0] = cx;
        r.m[3][1] = cy;
        r.m[3][3] = 1.0f;
        return r;
    }

    // Step 17: HUD text runs for the current frame from the live game state.
    // ux = NDC per design pixel horizontally, uy = NDC per design pixel vertically.
    // Layout is specified top-down in design pixels from the top-left corner:
    //   xNdc = -1 + px*ux (left), 0 (centre anchor), 1 - px*ux (right);
    //   yTopNdc = -1 + py*uy = NDC y of the cell's top edge (Vulkan NDC +y is
    //   down, so the top of the screen is y = -1 and the bottom is y = +1).
    std::array<UiTextRun, kMaxUiRuns> buildUiTextRuns(float ux, float uy,
                                                     uint32_t& runCount) const {
        std::array<UiTextRun, kMaxUiRuns> runs{};
        runCount = 0;

        const Entity& player = entities_[0];
        const int hp = player.hp;
        const Vec4 hpTint = hp <= 1 ? Vec4{1.00f, 0.22f, 0.20f, 1.0f}
                          : (hp == 2 ? Vec4{1.00f, 0.85f, 0.20f, 1.0f}
                                     : Vec4{1.00f, 1.00f, 1.00f, 1.0f});
        runs[runCount++] = {std::string("HP: ") + std::to_string(hp) + "/" +
                                std::to_string(player.maxHp),
                            -1.0f + 22.0f * ux, -1.0f + 18.0f * uy, 34.0f, hpTint, 0};

        // Countdown = ceil(surviveTime - elapsed); elapsed is gameTime_, which
        // freezes on Won/Lost, so a win shows TIME: 0.
        const float remaining = std::max(0.0f, surviveTime_ - gameTime_);
        const int seconds = remaining <= 0.0f
                                ? 0
                                : static_cast<int>(std::ceil(remaining - 1.0e-4f));
        const Vec4 timeTint = seconds <= 10 ? Vec4{1.00f, 0.45f, 0.40f, 1.0f}
                                            : Vec4{1.00f, 1.00f, 1.00f, 1.0f};
        runs[runCount++] = {std::string("TIME: ") + std::to_string(seconds),
                            1.0f - 22.0f * ux, -1.0f + 18.0f * uy, 34.0f, timeTint, 2};

        if (gameState_ == game::GameState::Won) {
            runs[runCount++] = {"YOU WIN", 0.0f, -1.0f + 304.0f * uy, 96.0f,
                                {1.00f, 0.85f, 0.20f, 1.0f}, 1};
        } else if (gameState_ == game::GameState::Lost) {
            runs[runCount++] = {"YOU LOSE", 0.0f, -1.0f + 304.0f * uy, 96.0f,
                                {1.00f, 0.24f, 0.20f, 1.0f}, 1};
        }

        runs[runCount++] = {"ESC: QUIT | WASD: MOVE | SPACE: FIRE", 0.0f,
                            -1.0f + (720.0f - 18.0f - 28.0f) * uy, 28.0f,
                            {0.72f, 0.76f, 0.82f, 1.0f}, 1};
        return runs;
    }

    // Step 17: record the UI text secondary command buffer on the main thread.
    // It continues the primary's dynamic rendering pass (same colour format,
    // single sample) and is executed after both worker secondaries, so the HUD
    // is always on top (background -> entities -> particles -> bullets -> UI).
    // The workers keep their original ranges (worker 0: background +
    // entities[0..2]; worker 1: entities[3..5] + particles + bullets) and are
    // not charged with the ~40 glyph draws, so recording stays balanced.
    void recordUiCommandBuffer(VkCommandBuffer commandBuffer, uint32_t frameIndex) {
        check(vkResetCommandBuffer(commandBuffer, 0), "vkResetCommandBuffer(ui)");

        VkCommandBufferInheritanceRenderingInfo inheritanceRendering{};
        inheritanceRendering.sType =
            VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO;
        inheritanceRendering.colorAttachmentCount = 1;
        inheritanceRendering.pColorAttachmentFormats = &swapchainFormat_;
        inheritanceRendering.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkCommandBufferInheritanceInfo inheritance{};
        inheritance.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
        inheritance.pNext = &inheritanceRendering;
        inheritance.renderPass = VK_NULL_HANDLE;
        inheritance.subpass = 0;
        inheritance.framebuffer = VK_NULL_HANDLE;
        inheritance.occlusionQueryEnable = VK_FALSE;

        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT |
                          VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
        beginInfo.pInheritanceInfo = &inheritance;
        check(vkBeginCommandBuffer(commandBuffer, &beginInfo), "vkBeginCommandBuffer(ui)");

        VkViewport viewport{};
        viewport.x = 0.0f;
        viewport.y = 0.0f;
        viewport.width = static_cast<float>(swapchainExtent_.width);
        viewport.height = static_cast<float>(swapchainExtent_.height);
        viewport.minDepth = 0.0f;
        viewport.maxDepth = 1.0f;
        vkCmdSetViewport(commandBuffer, 0, 1, &viewport);

        VkRect2D scissor{};
        scissor.offset = {0, 0};
        scissor.extent = swapchainExtent_;
        vkCmdSetScissor(commandBuffer, 0, 1, &scissor);

        // Reuse the sprite pipeline (uiFlags = 1 glyphs): bind everything the
        // secondary needs - a secondary inherits no bound state.
        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicsPipeline_);
        const VkDeviceSize offsets[] = {0};
        vkCmdBindVertexBuffers(commandBuffer, 0, 1, &vertexBuffer_, offsets);
        vkCmdBindIndexBuffer(commandBuffer, indexBuffer_, 0, VK_INDEX_TYPE_UINT32);
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                pipelineLayout_, 0, 1, &descriptorSets_[frameIndex], 0, nullptr);

        // 1280x720 design space -> NDC. Height drives the scale; the horizontal
        // unit is multiplied by H/W so a glyph cell is square in pixels.
        const float width = std::max(1.0f, static_cast<float>(swapchainExtent_.width));
        const float height = std::max(1.0f, static_cast<float>(swapchainExtent_.height));
        const float uy = 2.0f / 720.0f;
        const float ux = uy * (height / width);
        // Fixed text pool: at most kMaxUiRuns runs (HP, TIME, optional title,
        // hint), rebuilt from the live game state every frame - no caching.
        uint32_t runCount = 0;
        const std::array<UiTextRun, kMaxUiRuns> runs = buildUiTextRuns(ux, uy, runCount);
        uint64_t glyphs = 0;
        for (uint32_t r = 0; r < runCount; ++r) {
            const UiTextRun& run = runs[r];
            switch (run.align) {
                case kUiAlignCenter:
                    drawTextCenter(commandBuffer, run.text, run.xNdc, run.yTopNdc, run.cellPx,
                                   run.tint, ux, uy, glyphs);
                    break;
                case kUiAlignRight:
                    drawTextRight(commandBuffer, run.text, run.xNdc, run.yTopNdc, run.cellPx,
                                  run.tint, ux, uy, glyphs);
                    break;
                default:
                    drawTextLeft(commandBuffer, run.text, run.xNdc, run.yTopNdc, run.cellPx,
                                 run.tint, ux, uy, glyphs);
                    break;
            }
        }

        check(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer(ui)");

        uiGlyphsRecorded_ += glyphs;
        ++uiFramesRecorded_;
    }

    // ---------------------------------------------------------------- recording + drawing

    // Step 5 + 8 + 9: record one worker's secondary command buffer. Both secondaries
    // continue our render pass; worker 0 draws the RT background + the decorative
    // GPU-driven entities (one vkCmdDrawMeshTasksIndirectEXT) + gameplay
    // entities[0..2], worker 1 draws gameplay entities[3..5] + the particle draw
    // (task/mesh or legacy instanced) + bullets. The Step 17 UI text lives in its
    // own main-thread secondary (recordUiCommandBuffer) executed after both.
    // Viewport/scissor are dynamic, so every secondary records its own values
    // (not inherited from the primary buffer).
    void recordSecondaryCommandBuffer(VkCommandBuffer commandBuffer, uint32_t /*imageIndex*/,
                                      uint32_t frameIndex, uint32_t workerIndex) {
        check(vkResetCommandBuffer(commandBuffer, 0),
              "vkResetCommandBuffer(secondary)");

        // Step 14: dynamic rendering - secondary command buffers need inheritance rendering info
        VkCommandBufferInheritanceRenderingInfo inheritanceRendering{};
        inheritanceRendering.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO;
        inheritanceRendering.colorAttachmentCount = 1;
        inheritanceRendering.pColorAttachmentFormats = &swapchainFormat_;
        inheritanceRendering.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        VkCommandBufferInheritanceInfo inheritance{};
        inheritance.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
        inheritance.pNext = &inheritanceRendering;
        inheritance.renderPass = VK_NULL_HANDLE;
        inheritance.subpass = 0;
        inheritance.framebuffer = VK_NULL_HANDLE;
        inheritance.occlusionQueryEnable = VK_FALSE;

        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT |
                          VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
        beginInfo.pInheritanceInfo = &inheritance;
        check(vkBeginCommandBuffer(commandBuffer, &beginInfo),
              "vkBeginCommandBuffer(secondary)");

        VkViewport viewport{};
        viewport.x = 0.0f;
        viewport.y = 0.0f;
        viewport.width = static_cast<float>(swapchainExtent_.width);
        viewport.height = static_cast<float>(swapchainExtent_.height);
        viewport.minDepth = 0.0f;
        viewport.maxDepth = 1.0f;
        vkCmdSetViewport(commandBuffer, 0, 1, &viewport);

        VkRect2D scissor{};
        scissor.offset = {0, 0};
        scissor.extent = swapchainExtent_;
        vkCmdSetScissor(commandBuffer, 0, 1, &scissor);

        auto drawEntities = [&](size_t beginIndex, size_t endIndex) {
            if (beginIndex >= endIndex) {
                return;
            }
            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              graphicsPipeline_);
            const VkDeviceSize offsets[] = {0};
            vkCmdBindVertexBuffers(commandBuffer, 0, 1, &vertexBuffer_, offsets);
            vkCmdBindIndexBuffer(commandBuffer, indexBuffer_, 0, VK_INDEX_TYPE_UINT32);
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    pipelineLayout_, 0, 1, &descriptorSets_[frameIndex],
                                    0, nullptr);
            // One draw per entity: push the 112-byte block (model + tint +
            // textureIndex + uiFlags + uvRect), then draw the shared quad. The
            // fragment shader samples textures[textureIndex] at uvRect (full
            // texture for sprites: 0,0,1,1; uiFlags = 0 = lit sprite path).
            const size_t last = std::min(endIndex, entities_.size());
            for (size_t i = beginIndex; i < last; ++i) {
                const Entity& entity = entities_[i];
                PushConstants push{};
                push.model = entityModelMatrix(entity);
                push.tint = entityTint(entity);
                push.textureIndex = static_cast<int32_t>(entityTextureIndex(entity));
                push.uiFlags = 0;
                push.uvRect = {0.0f, 0.0f, 1.0f, 1.0f};
                vkCmdPushConstants(commandBuffer, pipelineLayout_,
                                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                   0, sizeof(push), &push);
                vkCmdDrawIndexed(commandBuffer,
                                 static_cast<uint32_t>(indices_.size()), 1, 0, 0, 0);
            }
        };

        // Step 16: bullets. Drawn by worker 1 only, after its sprite range and
        // the particle draw, so every active bullet is drawn exactly once and
        // lands on top of the additive particles. The sprite pipeline, layout,
        // vertex/index buffers and descriptor set must be rebound here because
        // worker 1's previous draw was particlePipeline_ (mesh/instanced).
        // (Previously this loop lived outside the worker branch: both workers
        // executed it, and worker 1 pushed sprite constants into the particle
        // pipeline layout -> VUID-vkCmdDrawIndexed-stage-06481.)
        auto drawBullets = [&]() {
            uint32_t activeCount = 0;
            for (uint32_t b = 0; b < kMaxBullets; ++b) {
                if (bullets_[b].active) ++activeCount;
            }
            if (activeCount == 0) {
                return;
            }
            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              graphicsPipeline_);
            const VkDeviceSize offsets[] = {0};
            vkCmdBindVertexBuffers(commandBuffer, 0, 1, &vertexBuffer_, offsets);
            vkCmdBindIndexBuffer(commandBuffer, indexBuffer_, 0, VK_INDEX_TYPE_UINT32);
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    pipelineLayout_, 0, 1, &descriptorSets_[frameIndex],
                                    0, nullptr);
            for (uint32_t b = 0; b < kMaxBullets; ++b) {
                const game::Bullet& bullet = bullets_[b];
                if (!bullet.active) continue;
                PushConstants push{};
                push.model = bulletModelMatrix(bullet);
                push.tint = {1.0f, 1.0f, 0.2f, 1.0f};  // bright yellow
                push.textureIndex = 0;                  // player.png texture slot
                push.uiFlags = 0;                       // lit sprite path
                push.uvRect = {0.0f, 0.0f, 1.0f, 1.0f}; // full texture
                vkCmdPushConstants(commandBuffer, pipelineLayout_,
                                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                                   0, sizeof(push), &push);
                vkCmdDrawIndexed(commandBuffer,
                                 static_cast<uint32_t>(indices_.size()), 1, 0, 0, 0);
            }
            bulletDrawsByWorker_[workerIndex].fetch_add(activeCount,
                                                        std::memory_order_relaxed);
        };

        if (workerIndex == 0) {
            // Ray-traced floor: one full-screen triangle, 1 shadow ray / pixel toward
            // the orbiting light (background.frag, set 0 binding 3 = this slot's TLAS).
            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              backgroundPipeline_);
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    backgroundPipelineLayout_, 0, 1,
                                    &descriptorSets_[frameIndex], 0, nullptr);
            vkCmdDraw(commandBuffer, 3, 1, 0, 0);

            // Step 9: all GPU-driven decorative entities in ONE indirect task+mesh
            // draw (after the floor, before the gameplay sprites so player/enemies
            // stay on top). The indirect args (groupCountX = ceil(visible / 64))
            // and visible list were written by entity_cull.comp in the primary
            // command buffer; the primary's barriers make them visible before the
            // render pass starts. entity.task culls empty batches defensively and
            // emits 1 mesh workgroup per 64-entity batch; entity.mesh expands each
            // entity into a textured, tinted quad (4 vertices + 2 triangles).
            // Push RT LOD constants for entity.frag (and mesh for screen-space area).
            struct EntityLodPush {
                uint32_t rtEntityLod;
                float rtLodThreshold;
                uint32_t rtDecimation;
                uint32_t frameIndex;
            };
            EntityLodPush lodPush{rtEntityLod_, rtLodThreshold_, rtDecimation_, frameIndex};
            vkCmdPushConstants(commandBuffer, entityPipelineLayout_,
                               VK_SHADER_STAGE_TASK_BIT_EXT | VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(lodPush), &lodPush);

            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              entityPipeline_);
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    entityPipelineLayout_, 0, 1,
                                    &descriptorSets_[frameIndex], 0, nullptr);
            cmdDrawMeshTasksIndirect_(commandBuffer, entityArgsBuffer_,
                                      kEntityIndirectArgsOffset, 1,
                                      sizeof(VkDrawMeshTasksIndirectCommandEXT));

            drawEntities(0, kRecordingEntitySplit);
        } else {
            drawEntities(kRecordingEntitySplit, entities_.size());

            // Particles: VK_EXT_mesh_shader task+mesh draw (default) or the legacy
            // instanced particle.vert draw (--legacy-particles / unsupported device).
            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              particlePipeline_);
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    particlePipelineLayout_, 0, 1,
                                    &descriptorSets_[frameIndex], 0, nullptr);
            if (useMeshParticles_) {
                const ParticleMeshPushConstants particlePush{
                    particleCount_, particleMeshWorkgroups_};
                vkCmdPushConstants(commandBuffer, particlePipelineLayout_,
                                   VK_SHADER_STAGE_TASK_BIT_EXT, 0,
                                   sizeof(particlePush), &particlePush);
                // 1 task workgroup -> EmitMeshTasksEXT(particleMeshWorkgroups_, 1, 1).
                cmdDrawMeshTasks_(commandBuffer, 1, 1, 1);
            } else {
                vkCmdDraw(commandBuffer, 4, particleCount_, 0, 0);
            }

            // Step 16: bullets (single draw path: worker 1 only, sprite pipeline rebound).
            drawBullets();
        }

        check(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer(secondary)");
    }

    // Main-thread primary command buffer: compute particle simulation, TLAS
    // rebuild, then the render pass that executes the two worker secondaries.
    void recordCommandBuffer(VkCommandBuffer commandBuffer, uint32_t imageIndex,
                             uint32_t frameIndex) {
        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;

        check(vkBeginCommandBuffer(commandBuffer, &beginInfo),
              "vkBeginCommandBuffer");

        // ---- Step 9: per-stage timestamps for this frame slot --------------------
        // One start/end pair per stage (particle compute, entity update, entity cull,
        // write_tlas_instances, TLAS build). Reset the slot's range then write the
        // 10 timestamps; collectStageTimings() reads them once this slot's fence has
        // been signaled.
        if (timestampQueryPool_ != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(commandBuffer, timestampQueryPool_,
                                frameIndex * kStageQueriesPerSlot, kStageQueriesPerSlot);
        }
        auto writeStageTimestamp = [&](VkPipelineStageFlagBits stageFlag, uint32_t stage,
                                       bool end) {
            if (timestampQueryPool_ == VK_NULL_HANDLE) {
                return;
            }
            vkCmdWriteTimestamp(commandBuffer, stageFlag, timestampQueryPool_,
                                frameIndex * kStageQueriesPerSlot + stage * 2 +
                                    (end ? 1u : 0u));
        };

        // ---- Clear the entity indirect args buffer + WAR barrier ------------------
        // Order this frame's compute writes (entity SSBO, visible list, args) after
        // every consumer from previously submitted frames (task/mesh shaders, the
        // indirect draw reading the args, compute reads/writes, visibleCount copy).
        VkMemoryBarrier entityWarBarrier{};
        entityWarBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        entityWarBarrier.srcAccessMask =
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
            VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        entityWarBarrier.dstAccessMask =
            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
            VK_ACCESS_TRANSFER_WRITE_BIT;
        // Step 14: synchronization2
        VkMemoryBarrier2 entityWarBarrier2{};
        entityWarBarrier2.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        entityWarBarrier2.srcStageMask =
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
            VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
            VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
            VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        entityWarBarrier2.dstStageMask =
            VK_PIPELINE_STAGE_2_TRANSFER_BIT |
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        entityWarBarrier2.srcAccessMask = entityWarBarrier.srcAccessMask;
        entityWarBarrier2.dstAccessMask = entityWarBarrier.dstAccessMask;
        cmdPipelineBarrier2(commandBuffer, entityWarBarrier2);

        // Clear args (groupCountX/Y/Z + visibleCount) before entity_cull rewrites them.
        vkCmdFillBuffer(commandBuffer, entityArgsBuffer_, 0, sizeof(EntityDrawArgs), 0);
        // Step 14: synchronization2
        VkMemoryBarrier2 argsClearBarrier2{};
        argsClearBarrier2.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        argsClearBarrier2.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        argsClearBarrier2.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        argsClearBarrier2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        argsClearBarrier2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        cmdPipelineBarrier2(commandBuffer, argsClearBarrier2);

        // ---- Compute pass 1: simulate every particle in the SSBO ------------------
        // Runs on the same queue/family as graphics, before the render pass.
        ComputePushConstants computePush{};
        const Entity& player = entities_[0];
        computePush.player = {player.pos.x, player.pos.y, lastDeltaTime_, simulationTime_};
        const ViewBounds bounds = viewBounds();
        computePush.bounds = {bounds.halfWidth, bounds.halfHeight, 0.0f, 0.0f};
        for (uint32_t e = 0; e < kMaxAttackSources; ++e) {
            const Entity& enemy = entities_[1 + e];
            if (enemy.kind == EntityKind::Enemy && enemy.state == EnemyState::Attack) {
                // Pulse in sync with the Attack scale pulse (sin(stateTime * 18)).
                const float pulse = 0.55f + 0.45f * std::sin(enemy.stateTime * 18.0f);
                computePush.attacks[e] = {enemy.pos.x, enemy.pos.y, 1.0f, pulse};
            }
        }

        // The particle SSBO is read by the mesh shader (task+mesh path) or by the
        // legacy vertex shader (fallback); use the matching consumer stage in the
        // WAR/RAW barriers around the compute dispatch.
        // WAR barrier: the previous frame's particle mesh/vertex shader must finish
        // reading the SSBO before this frame's compute shader overwrites it.
        // Step 14: synchronization2
        VkMemoryBarrier2 particleWarBarrier2{};
        particleWarBarrier2.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        particleWarBarrier2.srcStageMask = useMeshParticles_ ? VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT
                                                             : VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
        particleWarBarrier2.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        particleWarBarrier2.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        particleWarBarrier2.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        cmdPipelineBarrier2(commandBuffer, particleWarBarrier2);

        writeStageTimestamp(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, kStageParticleCompute,
                            false);
        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computePipeline_);
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                computePipelineLayout_, 0, 1,
                                &descriptorSets_[frameIndex], 0, nullptr);
        vkCmdPushConstants(commandBuffer, computePipelineLayout_,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(computePush), &computePush);
        vkCmdDispatch(commandBuffer, particleWorkgroups_, 1, 1);
        writeStageTimestamp(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, kStageParticleCompute,
                            true);

        // RAW barrier: compute shader SSBO writes -> particle mesh/vertex shader reads.
        // Step 14: synchronization2
        VkMemoryBarrier2 particleBarrier2{};
        particleBarrier2.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        particleBarrier2.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        particleBarrier2.dstStageMask = useMeshParticles_ ? VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT
                                                          : VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT;
        particleBarrier2.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        particleBarrier2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        cmdPipelineBarrier2(commandBuffer, particleBarrier2);

        // ---- Compute pass 2 (step 9): simulate the entityCount_ decorative entities -
        // entity_update.comp: pos += vel*dt, rot += rotSpeed*dt, bounce off the view
        // bounds with the rotating-sprite safety radius, write back to the SSBO.
        // Runs on the graphics queue before the render pass, same as particles.
        EntityUpdatePushConstants updatePush{};
        updatePush.params = {lastDeltaTime_, simulationTime_, bounds.halfWidth,
                             bounds.halfHeight};
        writeStageTimestamp(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, kStageEntityUpdate,
                            false);
        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                          entityUpdatePipeline_);
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                entityComputePipelineLayout_, 0, 1,
                                &descriptorSets_[frameIndex], 0, nullptr);
        vkCmdPushConstants(commandBuffer, entityComputePipelineLayout_,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(updatePush),
                           &updatePush);
        vkCmdDispatch(commandBuffer, entityUpdateWorkgroups_, 1, 1);
        writeStageTimestamp(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, kStageEntityUpdate,
                            true);

        // RAW barrier: entity SSBO writes -> entity_cull + write_tlas_instances reads.
        // Step 14: synchronization2
        VkMemoryBarrier2 entityRawBarrier2{};
        entityRawBarrier2.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        entityRawBarrier2.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        entityRawBarrier2.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        entityRawBarrier2.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        entityRawBarrier2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        cmdPipelineBarrier2(commandBuffer, entityRawBarrier2);

        // ---- Compute pass 3 (step 9): cull visible entities + write indirect args -
        // entity_cull.comp: 1 workgroup of 256 loops over all entityCount_ entities, appends
        // visible indices through a shared-memory atomic, then writes
        // {ceil(visible/64), 1, 1} to args[0..11] and visibleCount to args[12].
        EntityCullPushConstants cullPush{};
        cullPush.bounds = {bounds.halfWidth, bounds.halfHeight, 0.0f, 0.0f};
        writeStageTimestamp(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, kStageEntityCull, false);
        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                          entityCullPipeline_);
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                entityComputePipelineLayout_, 0, 1,
                                &descriptorSets_[frameIndex], 0, nullptr);
        vkCmdPushConstants(commandBuffer, entityComputePipelineLayout_,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cullPush), &cullPush);
        vkCmdDispatch(commandBuffer, 1, 1, 1);
        writeStageTimestamp(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, kStageEntityCull, true);

        // RAW/WAR: cull writes visible list + args -> task/mesh shaders read them and
        // vkCmdDrawMeshTasksIndirectEXT reads args at the DRAW_INDIRECT stage; the
        // args buffer is also copied to the host-coherent staging buffer for logging.
        VkMemoryBarrier afterCullBarrier{};
        afterCullBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        afterCullBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        afterCullBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT |
                                         VK_ACCESS_INDIRECT_COMMAND_READ_BIT |
                                         VK_ACCESS_TRANSFER_READ_BIT;
        // Step 14: synchronization2
        VkMemoryBarrier2 afterCullBarrier2{};
        afterCullBarrier2.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        afterCullBarrier2.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        afterCullBarrier2.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        afterCullBarrier2.srcAccessMask = afterCullBarrier.srcAccessMask;
        afterCullBarrier2.dstAccessMask = afterCullBarrier.dstAccessMask;
        cmdPipelineBarrier2(commandBuffer, afterCullBarrier2);

        VkBufferCopy visibleCountCopy{};
        visibleCountCopy.srcOffset = 0;
        visibleCountCopy.dstOffset = 0;
        visibleCountCopy.size = sizeof(EntityDrawArgs);
        vkCmdCopyBuffer(commandBuffer, entityArgsBuffer_,
                        entityArgsStagingBuffers_[frameIndex], 1, &visibleCountCopy);

        // ---- Compute pass 4 (step 9): GPU writes all 6 + K TLAS instances -----------
        // write_tlas_instances.comp reads the 6 gameplay entities (binding 7, uploaded
        // by the CPU into this slot's SSBO) + the entityCount_ decorative entities
        // (binding 4, just simulated) and writes 6 + K VkAccelerationStructureInstanceKHR
        // into this slot's TLAS instance buffer (binding 8, DEVICE_LOCAL, also a TLAS
        // build input + shader device address).
        TlasWritePushConstants tlasPush{};
        tlasPush.blasAddressLo = static_cast<uint32_t>(
            static_cast<uint64_t>(blasAddress_) & 0xFFFFFFFFull);
        tlasPush.blasAddressHi =
            static_cast<uint32_t>(static_cast<uint64_t>(blasAddress_) >> 32);
        tlasPush.gameplayCount = kRtEntityInstanceCount;
        tlasPush.totalCount = totalTlasInstanceCount_;
        writeStageTimestamp(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, kStageWriteTlas, false);
        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                          writeTlasPipeline_);
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                entityComputePipelineLayout_, 0, 1,
                                &descriptorSets_[frameIndex], 0, nullptr);
        vkCmdPushConstants(commandBuffer, entityComputePipelineLayout_,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tlasPush), &tlasPush);
        vkCmdDispatch(commandBuffer, tlasWriteWorkgroups_, 1, 1);
        writeStageTimestamp(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, kStageWriteTlas, true);

        // RAW: compute writes the TLAS instance buffer -> acceleration structure build
        // reads it (access type ACCELERATION_STRUCTURE_READ at the AS build stage).
        // Step 14: synchronization2
        VkMemoryBarrier2 tlasInputBarrier2{};
        tlasInputBarrier2.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        tlasInputBarrier2.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        tlasInputBarrier2.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        tlasInputBarrier2.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        tlasInputBarrier2.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        cmdPipelineBarrier2(commandBuffer, tlasInputBarrier2);

        // ---- Ray tracing (step 6 + 9): rebuild this frame slot's TLAS from the ----
        // GPU-written instance buffer (6 + entityCount_ instances: 6 gameplay + K decorative).
        // The slot's previous frame already retired (fence waited in render()), so the
        // TLAS storage + scratch memory can be reused. No CPU instance upload happens.
        TlasSlot& tlasSlot = tlasSlots_[frameIndex];

        VkAccelerationStructureGeometryInstancesDataKHR tlasInstancesData{};
        tlasInstancesData.sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
        tlasInstancesData.arrayOfPointers = VK_FALSE;
        tlasInstancesData.data.deviceAddress = tlasSlot.instancesAddress;

        VkAccelerationStructureGeometryKHR tlasGeometry{};
        tlasGeometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
        tlasGeometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
        tlasGeometry.flags = VK_GEOMETRY_OPAQUE_BIT_KHR;
        tlasGeometry.geometry.instances = tlasInstancesData;

        // Step 10/11: choose the TLAS build mode. Each frame-in-flight slot needs
        // one BUILD on first use (an UPDATE requires a valid source acceleration
        // structure). Afterwards UPDATE is used while the instance count and BLAS
        // references are unchanged. --tlas-rebuild forces BUILD every frame; an
        // instance-count change automatically switches this frame to BUILD and the
        // next frame returns to UPDATE.
        const bool instanceCountChanged =
            (lastTlasInstanceCount_ != 0 &&
             lastTlasInstanceCount_ != totalTlasInstanceCount_);
        const uint32_t previousInstanceCount = lastTlasInstanceCount_;
        lastTlasInstanceCount_ = totalTlasInstanceCount_;
        const bool firstSlotUse = !tlasSlot.built;
        // Only these conditions force BUILD; after a forced BUILD frame the next
        // frame returns to UPDATE (unless --tlas-rebuild keeps forcing it).
        const bool forceBuild = firstSlotUse || tlasRebuild_ || instanceCountChanged;
        const VkBuildAccelerationStructureModeKHR tlasMode =
            forceBuild ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR
                       : VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
        const bool buildMode = (tlasMode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR);
        const VkBuildAccelerationStructureFlagBitsKHR tlasFlags =
            buildMode ? kTlasBuildFlags : kTlasUpdateFlags;

        VkAccelerationStructureBuildGeometryInfoKHR tlasBuild{};
        tlasBuild.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
        tlasBuild.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        tlasBuild.flags = tlasFlags;
        tlasBuild.mode = tlasMode;
        tlasBuild.geometryCount = 1;
        tlasBuild.pGeometries = &tlasGeometry;
        // For UPDATE mode, we must provide the source acceleration structure to update
        if (tlasMode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR) {
            tlasBuild.srcAccelerationStructure = tlasSlot.tlas;
        }
        tlasBuild.dstAccelerationStructure = tlasSlot.tlas;
        tlasBuild.scratchData.deviceAddress = tlasSlot.scratchAddress;

        VkAccelerationStructureBuildRangeInfoKHR tlasRange{};
        tlasRange.primitiveCount = totalTlasInstanceCount_;
        const VkAccelerationStructureBuildRangeInfoKHR* tlasRanges[] = {&tlasRange};
        writeStageTimestamp(VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                            kStageTlasBuild, false);
        rt_.cmdBuildAccelerationStructures(commandBuffer, 1, &tlasBuild, tlasRanges);
        writeStageTimestamp(VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                            kStageTlasBuild, true);

        // Log TLAS mode on first use, mode transition, instance-count change or
        // once when --tlas-rebuild selects BUILD every frame.
        const TlasUpdateMode chosenMode =
            buildMode ? TlasUpdateMode::Build : TlasUpdateMode::Update;
        const bool forcedByFlag = tlasRebuild_ && buildMode && !tlasRebuildLogged_;
        if (!tlasModeLogged_ || chosenMode != lastLoggedTlasMode_ ||
            firstSlotUse || instanceCountChanged || forcedByFlag) {
            std::cout << "  TLAS mode: " << (buildMode ? "BUILD" : "UPDATE");
            if (instanceCountChanged) {
                std::cout << " (instance count " << previousInstanceCount << " -> "
                          << totalTlasInstanceCount_ << ")";
            } else if (firstSlotUse) {
                std::cout << " (slot " << frameIndex << " first use)";
            }
            if (tlasRebuild_ && buildMode) {
                if (!tlasRebuildLogged_) {
                    std::cout << " (forced by --tlas-rebuild)";
                    tlasRebuildLogged_ = true;
                }
            }
            std::cout << "\n";
            lastLoggedTlasMode_ = chosenMode;
            tlasModeLogged_ = true;
        }
        tlasSlot.built = true;
        tlasMode_ = chosenMode;

        // Make the freshly built TLAS visible to the fragment shader ray queries.
        // Step 14: synchronization2
        VkMemoryBarrier2 tlasBarrier2{};
        tlasBarrier2.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        tlasBarrier2.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        tlasBarrier2.dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT;
        tlasBarrier2.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        tlasBarrier2.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        cmdPipelineBarrier2(commandBuffer, tlasBarrier2);

        // Step 17: record the UI text secondary on the main thread while the
        // workers are still recording (~40 glyph push+draw calls, negligible),
        // then wait for both worker secondaries before executing all three in
        // the render pass: background -> entities -> particles -> bullets -> UI.
        recordUiCommandBuffer(uiCommandBuffers_[frameIndex], frameIndex);

        // Step 8: the worker secondaries were dispatched before this primary
        // recording started, so they record in parallel with the compute + TLAS
        // section above. Wait for both before executing them in the render pass.
        waitForRecordingWorkers();

        // Step 11: GPU timestamps around the render pass (fragment/RT + mesh/RT
        // stages, 7th/6th query pairs of this slot).
        writeStageTimestamp(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, kStageFragment, false);
        writeStageTimestamp(VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT, kStageMesh, false);

        // Step 14: dynamic rendering - use vkCmdBeginRendering / vkCmdEndRendering
        // First, transition swapchain image from UNDEFINED to COLOR_ATTACHMENT_OPTIMAL
        // Step 14: synchronization2 - use VkImageMemoryBarrier2
        // srcStageMask includes COLOR_ATTACHMENT_OUTPUT to synchronize with the semaphore wait
        // from vkAcquireNextImageKHR (which waits at VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT).
        VkImageMemoryBarrier2 imageBarrier2{};
        imageBarrier2.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        imageBarrier2.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        imageBarrier2.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        imageBarrier2.srcAccessMask = 0;
        imageBarrier2.dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        imageBarrier2.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        imageBarrier2.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        imageBarrier2.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        imageBarrier2.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        imageBarrier2.image = swapchainImages_[imageIndex];
        imageBarrier2.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        imageBarrier2.subresourceRange.baseMipLevel = 0;
        imageBarrier2.subresourceRange.levelCount = 1;
        imageBarrier2.subresourceRange.baseArrayLayer = 0;
        imageBarrier2.subresourceRange.layerCount = 1;
        cmdPipelineBarrier2(commandBuffer, imageBarrier2);

        VkRenderingAttachmentInfo colorAttachment{};
        colorAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        colorAttachment.imageView = swapchainImageViews_[imageIndex];
        colorAttachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        colorAttachment.clearValue.color = {{0.03f, 0.03f, 0.05f, 1.0f}};

        VkRenderingInfo renderingInfo{};
        renderingInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        renderingInfo.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
        renderingInfo.renderArea = {{0, 0}, swapchainExtent_};
        renderingInfo.layerCount = 1;
        renderingInfo.colorAttachmentCount = 1;
        renderingInfo.pColorAttachments = &colorAttachment;

        // All draw commands live in secondary command buffers:
        //   secondary[0] = worker 0: RT background + entities[0..2]
        //   secondary[1] = worker 1: entities[3..5] + particle task/mesh + bullets
        //   secondary[2] = main thread (Step 17): unlit UI text on top of everything
        // Execution order preserves background -> sprites -> particles -> bullets
        // and puts the HUD text last.
        vkCmdBeginRendering(commandBuffer, &renderingInfo);
        std::array<VkCommandBuffer, kRecordingWorkerCount + 1> secondaries{};
        for (uint32_t w = 0; w < kRecordingWorkerCount; ++w) {
            secondaries[w] = recordingWorkers_[w].secondary[frameIndex];
        }
        secondaries[kRecordingWorkerCount] = uiCommandBuffers_[frameIndex];
        vkCmdExecuteCommands(commandBuffer,
                             static_cast<uint32_t>(secondaries.size()),
                             secondaries.data());
        vkCmdEndRendering(commandBuffer);

        // Transition swapchain image from COLOR_ATTACHMENT_OPTIMAL to PRESENT_SRC_KHR
        // Step 14: synchronization2 - use VkImageMemoryBarrier2
        VkImageMemoryBarrier2 presentImageBarrier2{};
        presentImageBarrier2.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
        presentImageBarrier2.srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
        presentImageBarrier2.dstStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
        presentImageBarrier2.srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT;
        presentImageBarrier2.dstAccessMask = 0;
        presentImageBarrier2.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        presentImageBarrier2.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        presentImageBarrier2.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        presentImageBarrier2.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        presentImageBarrier2.image = swapchainImages_[imageIndex];
        presentImageBarrier2.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        presentImageBarrier2.subresourceRange.baseMipLevel = 0;
        presentImageBarrier2.subresourceRange.levelCount = 1;
        presentImageBarrier2.subresourceRange.baseArrayLayer = 0;
        presentImageBarrier2.subresourceRange.layerCount = 1;
        cmdPipelineBarrier2(commandBuffer, presentImageBarrier2);

        writeStageTimestamp(VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, kStageFragment, true);
        writeStageTimestamp(VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT, kStageMesh, true);

        // Diagnostic: copy the args buffer after the entity draw to verify whether
        // the indirect args are still intact (catches cross-frame clobbering).
        VkMemoryBarrier postDrawBarrier{};
        postDrawBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        postDrawBarrier.srcAccessMask =
            VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
            VK_ACCESS_SHADER_WRITE_BIT;
        postDrawBarrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        // Step 14: synchronization2
        VkMemoryBarrier2 postDrawBarrier2{};
        postDrawBarrier2.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        postDrawBarrier2.srcStageMask =
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
            VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
            VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        postDrawBarrier2.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        postDrawBarrier2.srcAccessMask = postDrawBarrier.srcAccessMask;
        postDrawBarrier2.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        cmdPipelineBarrier2(commandBuffer, postDrawBarrier2);


        check(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer");
    }

    // Step 9 + 10: acquire -> submit -> present with fences + timeline semaphore signal.
    // Timeline semaphore is signaled each frame (for monitoring) but NOT waited on;
    // the standard fence-based double-buffering handles frame pacing correctly.
    void render() {
        // Step 11 validation fix: wait for the fence of this frame-in-flight slot
        // BEFORE acquiring the next image and before touching any per-slot resource.
        // The previous submission using imageAvailableSemaphores_[currentFrame_] has
        // then completed (its wait was consumed), so vkAcquireNextImageKHR does not
        // reuse a semaphore with pending operations, and the UBO/gameplay/timestamp
        // slot is safe to overwrite.
        auto phaseStart = std::chrono::steady_clock::now();
        check(vkWaitForFences(device_, 1, &inFlightFences_[currentFrame_], VK_TRUE,
                              UINT64_MAX),
              "vkWaitForFences");
        cpuLastMs_[kCpuPhaseFenceWait] += elapsedMs(phaseStart);

        // The previous frame using this slot has finished on the GPU: read and log
        // its GPU timestamps, overwrite the camera UBO, upload the 6 gameplay entities.
        phaseStart = std::chrono::steady_clock::now();
        collectStageTimings(currentFrame_);
        updateCameraUBO(currentFrame_);
        // Step 9: upload the 6 CPU gameplay entities into this slot's gameplay SSBO;
        // write_tlas_instances.comp merges them with the entityCount_ GPU entities.
        uploadGameplayEntities(currentFrame_);
        cpuLastMs_[kCpuPhaseSetup] += elapsedMs(phaseStart);

        uint32_t imageIndex = 0;
        phaseStart = std::chrono::steady_clock::now();
        VkResult result = vkAcquireNextImageKHR(
            device_, swapchain_, UINT64_MAX, imageAvailableSemaphores_[currentFrame_],
            VK_NULL_HANDLE, &imageIndex);
        cpuLastMs_[kCpuPhaseAcquire] += elapsedMs(phaseStart);
        if (result == VK_ERROR_OUT_OF_DATE_KHR) {
            recreateSwapchain();
            return;
        }
        if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) {
            check(result, "vkAcquireNextImageKHR");
        }

        check(vkResetFences(device_, 1, &inFlightFences_[currentFrame_]),
              "vkResetFences");
        check(vkResetCommandBuffer(commandBuffers_[currentFrame_], 0),
              "vkResetCommandBuffer");

        slotFrameNumber_[currentFrame_] = ++framesSubmitted_;

        // Step 8: wake the two worker threads first so they record their secondary
        // command buffers while the main thread records compute + TLAS in the
        // primary buffer. recordCommandBuffer() waits for them before executing
        // the secondaries inside the render pass.
        phaseStart = std::chrono::steady_clock::now();
        dispatchRecordingWorkers(imageIndex, currentFrame_);
        recordCommandBuffer(commandBuffers_[currentFrame_], imageIndex, currentFrame_);
        cpuLastMs_[kCpuPhaseRecord] += elapsedMs(phaseStart);

        const VkSemaphore waitSemaphores[] = {
            imageAvailableSemaphores_[currentFrame_],
        };
        const VkPipelineStageFlags waitStages[] = {
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        };
        // Step 10/11: binary renderFinished semaphore for present plus signal-only
        // timeline semaphore (value = framesSubmitted_). The timeline semaphore is
        // signaled every frame for progress monitoring but never waited on; the
        // per-slot fences still provide frame pacing.
        const VkSemaphore signalSemaphores[] = {
            renderFinishedSemaphores_[imageIndex],
            timelineSemaphore_,
        };
        const uint64_t waitValues[] = {0};
        const uint64_t signalValues[] = {0, framesSubmitted_};
        VkTimelineSemaphoreSubmitInfo timelineSubmitInfo{};
        timelineSubmitInfo.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        timelineSubmitInfo.waitSemaphoreValueCount = 1;
        timelineSubmitInfo.pWaitSemaphoreValues = waitValues;
        timelineSubmitInfo.signalSemaphoreValueCount = 2;
        timelineSubmitInfo.pSignalSemaphoreValues = signalValues;

        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.pNext = &timelineSubmitInfo;
        submitInfo.waitSemaphoreCount = 1;
        submitInfo.pWaitSemaphores = waitSemaphores;
        submitInfo.pWaitDstStageMask = waitStages;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &commandBuffers_[currentFrame_];
        submitInfo.signalSemaphoreCount = 2;
        submitInfo.pSignalSemaphores = signalSemaphores;

        phaseStart = std::chrono::steady_clock::now();
        check(vkQueueSubmit(graphicsQueue_, 1, &submitInfo,
                            inFlightFences_[currentFrame_]),
              "vkQueueSubmit");
        cpuLastMs_[kCpuPhaseSubmit] += elapsedMs(phaseStart);

        const VkSwapchainKHR swapchains[] = {swapchain_};
        VkPresentInfoKHR presentInfo{};
        presentInfo.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        presentInfo.waitSemaphoreCount = 1;
        presentInfo.pWaitSemaphores = signalSemaphores;  // first signal = renderFinished
        presentInfo.swapchainCount = 1;
        presentInfo.pSwapchains = swapchains;
        presentInfo.pImageIndices = &imageIndex;

        phaseStart = std::chrono::steady_clock::now();
        result = vkQueuePresentKHR(presentQueue_, &presentInfo);

        const bool recreate = result == VK_ERROR_OUT_OF_DATE_KHR ||
                              result == VK_SUBOPTIMAL_KHR ||
                              framebufferResized_;
        framebufferResized_ = false;

        if (recreate) {
            recreateSwapchain();
        } else if (result != VK_SUCCESS) {
            check(result, "vkQueuePresentKHR");
        }
        cpuLastMs_[kCpuPhasePresent] += elapsedMs(phaseStart);

        currentFrame_ = (currentFrame_ + 1) % kMaxFramesInFlight;
    }

    void recreateSwapchain() {
        int width = 0;
        int height = 0;
        glfwGetFramebufferSize(window_, &width, &height);
        while (width == 0 || height == 0) {
            glfwWaitEvents();
            glfwGetFramebufferSize(window_, &width, &height);
        }

        check(vkDeviceWaitIdle(device_), "vkDeviceWaitIdle");

        for (VkSemaphore semaphore : renderFinishedSemaphores_) {
            vkDestroySemaphore(device_, semaphore, nullptr);
        }
        renderFinishedSemaphores_.clear();

        cleanupSwapchain();

        createSwapchain();
        createImageViews();
        // Step 14: no render pass / framebuffers (dynamic rendering)
        createGraphicsPipeline();
        createBackgroundPipeline();
        createParticlePipeline();
        createEntityPipeline();      // Step 9: entity task+mesh pipeline
        createRenderFinishedSemaphores();

        std::cout << "Swapchain recreated for " << width << "x" << height << ".\n";
    }

    void mainLoop() {
        std::cout << "Game loop: " << entities_.size() << " entities (1 player + "
                  << (entities_.size() - 2) << " FSM enemies + 1 object), "
                  << "WASD/arrows to move.\n";
        for (size_t i = 1; i < entities_.size(); ++i) {
            const Entity& entity = entities_[i];
            if (entity.kind == EntityKind::Enemy) {
                std::cout << "  enemy[" << i << "]: state=" << enemyStateName(entity.state)
                          << ", detect=" << entity.detectRadius
                          << ", attack=" << entity.attackRadius
                          << ", idle=" << entity.idleDuration << "s\n";
            }
        }
        std::cout << "[Step 16] HP init: player=" << entities_[0].hp << "/" << entities_[0].maxHp
                  << " (--player-hp " << playerHp_ << "), enemies:";
        for (size_t i = 1; i < entities_.size(); ++i) {
            if (entities_[i].kind == EntityKind::Enemy) {
                std::cout << " enemy[" << i << "]=" << entities_[i].hp << "/"
                          << entities_[i].maxHp;
            }
        }
        std::cout << " (--enemy-hp " << enemyHp_ << "); invuln=" << invulnTime_
                  << "s, respawn=" << respawnTime_ << "s, fireCooldown=" << fireCooldown_
                  << "s, bulletSpeed=" << bulletSpeed_ << " units/s, bulletLife=" << bulletLife_
                  << "s, survive=" << surviveTime_ << "s\n";
        std::cout << "  textures (bindless slots): [0] player.png=player, "
                     "[1] enemy_idle.png=Idle/Patrol, [2] enemy_chase.png=Chase/Attack, "
                     "[3] obstacle.png=object, [4] font_atlas.png=UI text (Step 17)\n";
        std::cout << "  UI text (Step 17): font atlas slot " << kTextureFont << " ("
                  << kFontColumns << "x" << kFontRows << " cells of " << kFontCellPx
                  << "x" << kFontCellPx << " px, ASCII 0x" << std::hex << kFontFirstChar
                  << "..0x" << kFontLastChar << std::dec
                  << ", advance " << kFontAdvanceRatio << " x cell); 112-byte push constant "
                     "(model + tint + textureIndex + uiFlags + uvRect), one push+drawIndexed(6) "
                     "per non-space glyph, recorded by the main thread into a dedicated secondary "
                     "executed after both workers: HP, TIME, YOU WIN/LOSE, controls hint.\n";
        if (useMeshParticles_) {
            std::cout << "  particles: " << particleCount_ << " particles in one SSBO "
                         "(set 0 binding 2); compute (particle.comp) updates them every frame; "
                         "VK_EXT_mesh_shader ACTIVE: particle.task emits "
                      << particleMeshWorkgroups_ << " mesh workgroups, particle.mesh expands "
                      << kParticleMeshInvocations
                      << " particles/workgroup into quads (4 vertices + 2 triangles each), "
                         "particle.frag additive blend; vkCmdDrawMeshTasksEXT(1,1,1) replaces "
                         "the instanced particle.vert draw.\n";
        } else {
            std::cout << "  particles: " << particleCount_ << " particles in one SSBO "
                         "(set 0 binding 2); compute (particle.comp) updates them every frame; "
                         "LEGACY fallback: particle.vert instanced quad draw "
                         "(VK_EXT_mesh_shader task/mesh pipeline inactive"
                      << (meshShaderAvailable_ ? " because of --legacy-particles" : " (unsupported)")
                      << ").\n";
        }
        std::cout << "  command recording: " << kRecordingWorkerCount << " worker threads with "
                     "their own command pools record secondary command buffers in parallel "
                     "(worker 0: RT background + entities[0..2], worker 1: entities[3..5] + "
                     "particle draw + bullets); primary buffer records compute + TLAS, the main "
                     "thread records the UI text secondary, the primary executes all three "
                     "secondaries in the render pass (UI text last), one vkQueueSubmit on the "
                     "graphics queue.\n";
        std::cout << "  GPU-driven entities: " << entityCount_
                  << " decorative entities in one SSBO (set 0 binding 4: pos/vel/rot/rotSpeed/"
                     "scale/textureIndex/flags); entity_update.comp moves + bounces them, "
                     "entity_cull.comp writes the visible list + indirect args {ceil(visible/"
                  << kDecorativeBatchSize
                  << "),1,1}, ONE vkCmdDrawMeshTasksIndirectEXT runs entity.task + entity.mesh ("
                  << kDecorativeBatchSize
                  << " entities/workgroup = " << (kDecorativeBatchSize * 4) << " vertices + "
                  << (kDecorativeBatchSize * 2)
                  << " triangles, bindless texture, hue tint by flags, RT soft-shadow rays).\n";
        std::cout << "  GPU-written TLAS: " << totalTlasInstanceCount_ << " instances ("
                  << kRtEntityInstanceCount << " gameplay uploaded to the gameplay SSBO + "
                  << entityCount_
                  << " decorative) written every frame by write_tlas_instances.comp into the "
                     "device-local TLAS instance buffer; per-stage GPU timers (particle_compute, "
                     "entity_update, entity_cull, write_tlas_instances, tlas_build, fragment_rt, "
                     "mesh_rt) and CPU frame breakdown logged every "
                  << kStageLogInterval << " frames.\n";
        std::cout << "  ray tracing: VK_KHR_ray_query inline in sprite.frag + entity.frag + "
                     "background.frag: "
                  << rtSamples_ << " shadow ray(s)/pixel"
                  << (rtSamples_ > 1 ? " jittered over the light disk (fixed per-pixel hash)"
                                     : " (center sample, 1 ray/pixel baseline)")
                  << ", floor reflections " << (reflections_ ? "ENABLED (--reflections)" : "off")
                  << ", BLAS = unit box (z from -" << (0.5f * kRtBoxThickness)
                  << " to +scale*" << kRtBoxReflectionScale << "), TLAS = "
                  << totalTlasInstanceCount_
                  << " instances (BUILD/UPDATE), orbiting light (CameraUBO::light) + RT params "
                     "(CameraUBO::rtParams).\n";
        if (mlpEnabled_) {
            std::cout << "  enemy policy: MLP compute shader (mlp.comp): " << kMlpInputCount
                      << " -> " << kMlpHidden1 << " -> " << kMlpHidden2 << " -> "
                      << kMlpOutputCount << " ReLU/softmax, " << kMlpWeightCount
                      << " fixed weights (" << kMlpWeightCount * sizeof(float)
                      << " bytes) in SSBO, " << kMlpEnemyCount
                      << " enemies per dispatch every " << std::fixed
                      << std::setprecision(0) << (kMlpDecisionPeriod * 1000.0f)
                      << " ms (" << std::setprecision(1) << (1.0f / kMlpDecisionPeriod)
                      << " Hz), async staging readback; FSM kept as reference + fallback.\n"
                      << "  MLP inputs/enemy: [dist/detectRadius, atan2(dy,dx)/pi, "
                         "stateTime/idleDuration, playerMoving | one-hot Idle/Patrol/Chase/Attack]; "
                         "weights W1[24][8] b1[24] W2[16][24] b2[16] W3[4][16] b3[4].\n"
                      << std::defaultfloat << std::setprecision(6);
        } else {
            std::cout << "  enemy policy: pure C++ FSM (--fsm): MLP compute policy disabled, "
                         "enemies use fsmNextState() every frame.\n";
        }

        loopStartTime_ = glfwGetTime();
        cpuWindowStartTime_ = loopStartTime_;
        double previousTime = loopStartTime_;
        const double loopStart = loopStartTime_;
        uint64_t renderedFrames = 0;

        while (glfwWindowShouldClose(window_) == GLFW_FALSE) {
            const auto frameStart = std::chrono::steady_clock::now();
            glfwPollEvents();

            const double now = glfwGetTime();
            const float dt = std::clamp(
                static_cast<float>(now - previousTime), 0.0f, kMaxDeltaTime);
            previousTime = now;

            // Simulation inputs for this frame's compute dispatch.
            lastDeltaTime_ = dt;
            simulationTime_ += dt;

            // Step 7: pick up a finished MLP batch (non-blocking fence poll),
            // let updateGame apply it, then start the next ~10 Hz decision from
            // the freshly updated game state before recording this frame.
            pollMlpResult();
            updateGame(dt);
            submitMlpDecisionIfDue(dt);

            // Step 11 CPU profiling: setup covers poll/game/MLP + the slot prep
            // inside render(); render() fills fence_wait/acquire/record/submit/present.
            cpuLastMs_.fill(0.0);
            cpuLastWorkerAvgMs_ = 0.0;
            cpuLastMs_[kCpuPhaseSetup] = elapsedMs(frameStart);

            render();
            recordCpuProfileFrame(elapsedMs(frameStart));
            ++renderedFrames;

            // Step 13a: periodic memory budget logging (every kMemoryBudgetLogInterval frames)
            if (g_memBudgetAvailable && g_subAlloc &&
                renderedFrames % kMemoryBudgetLogInterval == 0) {
                logMemoryBudgetStatic(physicalDevice_);
            }

            if (maxFrames_ > 0 &&
                renderedFrames >= static_cast<uint64_t>(maxFrames_)) {
                std::cout << "Rendered " << renderedFrames
                          << " frame(s); exiting.\n";
                break;
            }
        }
        check(vkDeviceWaitIdle(device_), "vkDeviceWaitIdle");

        // A batch submitted on the very last frame was never polled/applied;
        // its fence is already signaled after vkDeviceWaitIdle, just retire it.
        if (mlpJobPending_) {
            check(vkWaitForFences(device_, 1, &mlpFence_, VK_TRUE, UINT64_MAX),
                  "vkWaitForFences(mlp)");
            mlpJobPending_ = false;
        }

        // All GPU work is idle now: read back the last in-flight timestamp pairs.
        for (uint32_t slot = 0; slot < static_cast<uint32_t>(kMaxFramesInFlight); ++slot) {
            collectStageTimings(slot);
        }
        const double elapsed = glfwGetTime() - loopStart;
        if (renderedFrames > 0 && elapsed > 0.0) {
            std::cout << "Particle summary: " << particleCount_ << " particles, "
                      << framesSubmitted_ << " frames, " << dispatchSamples_
                      << " GPU timer samples";
            if (dispatchSamples_ > 0) {
                std::cout << ", compute dispatch avg " << std::fixed
                          << std::setprecision(3)
                          << (dispatchMsSum_ / static_cast<double>(dispatchSamples_))
                          << " ms (min " << dispatchMsMin_ << " ms, max " << dispatchMsMax_
                          << " ms)";
            }
            std::cout << "; wall " << std::fixed << std::setprecision(3) << elapsed
                      << " s = " << std::setprecision(1)
                      << (static_cast<double>(renderedFrames) / elapsed) << " FPS."
                      << std::defaultfloat << std::setprecision(6) << "\n";
        }

        // Step 9: per-stage GPU timing averages (particle compute, entity update, entity
        // cull, write_tlas_instances, TLAS build) + GPU-driven entity / TLAS summary.
        if (stageStats_[kStageParticleCompute].samples > 0) {
            std::cout << "Step 9 summary: " << entityCount_
                      << " GPU-driven decorative entities, TLAS " << totalTlasInstanceCount_
                      << " instances (GPU-written), " << stageStats_[kStageParticleCompute].samples
                      << " frames sampled; stage avg (min/max) ms:";
            for (uint32_t stage = 0; stage < kStageCount; ++stage) {
                const StageTimingStats& stats = stageStats_[stage];
                if (stats.samples == 0) {
                    continue;
                }
                const double avg = stats.sum / static_cast<double>(stats.samples);
                std::cout << " " << stageName(stage) << "=" << std::fixed
                          << std::setprecision(3) << avg << " (" << stats.min << "/"
                          << stats.max << ")";
            }
            std::cout << std::defaultfloat << std::setprecision(6) << ".\n";
        }

        // Step 11: CPU/GPU headroom profile + bottleneck for this run (incl. --no-vsync).
        logCpuProfileSummary(elapsed);

        // Step 8: report the active particle renderer and the multi-thread recorder.
        if (useMeshParticles_) {
            std::cout << "Mesh shader summary: ACTIVE (VK_EXT_mesh_shader task + mesh): "
                      << particleMeshWorkgroups_ << " mesh workgroups x "
                      << kParticleMeshInvocations << " invocations, "
                      << (particleCount_ * 4) << " mesh vertices + " << (particleCount_ * 2)
                      << " triangles per frame; no instanced particle.vert draw.\n";
        } else {
            std::cout << "Mesh shader summary: INACTIVE (legacy particle.vert instanced draw, "
                      << particleCount_ << " quads/frame; "
                      << (meshShaderAvailable_ ? "--legacy-particles" : "mesh shader unsupported")
                      << ").\n";
        }
        if (recordingWindowSamples_ > 0) {
            std::cout << "Recording summary: " << kRecordingWorkerCount << " worker threads, "
                      << kRecordingWorkerCount << " dedicated command pools (graphics family "
                      << *queueFamilies_.graphics << "), "
                      << (kRecordingWorkerCount * kMaxFramesInFlight)
                      << " worker secondary command buffers + " << uiCommandBuffers_.size()
                      << " main-thread UI secondary command buffers; " << recordingJobs_
                      << " worker secondary recordings in " << recordingWindowSamples_
                      << " frames (2/frame in parallel) + " << uiFramesRecorded_
                      << " UI secondary recordings on the main thread, avg parallel window "
                      << std::fixed << std::setprecision(3)
                      << (recordingWindowMsSum_ /
                          static_cast<double>(recordingWindowSamples_))
                      << " ms (includes main-thread compute/TLAS + UI + worker recording); "
                         "secondaries (worker 0, worker 1, UI text last) executed by the primary "
                         "and submitted once per frame on the graphics queue.\n"
                      << std::defaultfloat << std::setprecision(6);
        }

        {
            const uint64_t draws0 =
                bulletDrawsByWorker_[0].load(std::memory_order_relaxed);
            const uint64_t draws1 =
                bulletDrawsByWorker_[1].load(std::memory_order_relaxed);
            std::cout << "Bullet draw summary: " << (draws0 + draws1)
                      << " bullet draws over " << framesSubmitted_ << " frames (worker 0: "
                      << draws0 << ", worker 1: " << draws1
                      << "; single draw path in worker 1 after particles).\n";
        }

        if (uiFramesRecorded_ > 0) {
            std::cout << "UI text summary: " << uiGlyphsRecorded_ << " glyph draws over "
                      << uiFramesRecorded_ << " frames (avg " << std::fixed
                      << std::setprecision(1)
                      << (static_cast<double>(uiGlyphsRecorded_) /
                          static_cast<double>(uiFramesRecorded_))
                      << " glyphs/frame; font atlas " << kTextureFiles[kTextureFont]
                      << " in bindless slot " << kTextureFont
                      << ", 112-byte push constants, unlit uiFlags=1 path, main-thread secondary "
                         "executed after both workers)."
                      << std::defaultfloat << std::setprecision(6) << "\n";
        }

        if (!mlpEnabled_) {
            std::cout << "MLP summary: disabled (--fsm pure C++ FSM fallback mode).\n";
        } else if (mlpBatchesSubmitted_ == 0) {
            std::cout << "MLP summary: no decision dispatched.\n";
        } else {
            std::cout << "MLP summary: " << mlpBatchesSubmitted_ << " GPU dispatches ("
                      << std::fixed << std::setprecision(1)
                      << (kMlpDecisionPeriod * 1000.0f) << " ms period), "
                      << mlpDecisionsEvaluated_ << " enemy decisions ("
                      << kMlpEnemyCount << " per batch)";
            if (mlpGpuSamples_ > 0) {
                std::cout << ", inference avg " << std::setprecision(4)
                          << (mlpGpuMsSum_ / static_cast<double>(mlpGpuSamples_))
                          << " ms (min " << mlpGpuMsMin_ << " ms, max " << mlpGpuMsMax_
                          << " ms)";
            }
            std::cout << "; MLP state changes " << mlpStateChanges_ << ", FSM fallbacks "
                      << mlpFallbacksApplied_ << ", agreement with FSM reference "
                      << mlpAgreements_ << "/" << mlpDecisionsEvaluated_;
            if (mlpDecisionsEvaluated_ > 0) {
                std::cout << " (" << std::setprecision(1)
                          << (100.0 * static_cast<double>(mlpAgreements_) /
                              static_cast<double>(mlpDecisionsEvaluated_))
                          << "%)";
            }
            std::cout << "." << std::defaultfloat << std::setprecision(6) << "\n";
        }
    }

    // ---------------------------------------------------------------- cleanup
    void cleanupSwapchain() {
        if (device_ == VK_NULL_HANDLE) {
            return;
        }

        // Step 14: no framebuffers to destroy (dynamic rendering)
        // swapchainFramebuffers_ is empty

        if (graphicsPipeline_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(device_, graphicsPipeline_, nullptr);
            graphicsPipeline_ = VK_NULL_HANDLE;
        }
        if (pipelineLayout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device_, pipelineLayout_, nullptr);
            pipelineLayout_ = VK_NULL_HANDLE;
        }
        if (particlePipeline_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(device_, particlePipeline_, nullptr);
            particlePipeline_ = VK_NULL_HANDLE;
        }
        if (particlePipelineLayout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device_, particlePipelineLayout_, nullptr);
            particlePipelineLayout_ = VK_NULL_HANDLE;
        }
        if (entityPipeline_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(device_, entityPipeline_, nullptr);
            entityPipeline_ = VK_NULL_HANDLE;
        }
        if (entityPipelineLayout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device_, entityPipelineLayout_, nullptr);
            entityPipelineLayout_ = VK_NULL_HANDLE;
        }
        if (backgroundPipeline_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(device_, backgroundPipeline_, nullptr);
            backgroundPipeline_ = VK_NULL_HANDLE;
        }
        if (backgroundPipelineLayout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device_, backgroundPipelineLayout_, nullptr);
            backgroundPipelineLayout_ = VK_NULL_HANDLE;
        }
        // Step 14: no render pass to destroy (dynamic rendering)

        for (VkImageView imageView : swapchainImageViews_) {
            vkDestroyImageView(device_, imageView, nullptr);
        }
        swapchainImageViews_.clear();

        if (swapchain_ != VK_NULL_HANDLE) {
            vkDestroySwapchainKHR(device_, swapchain_, nullptr);
            swapchain_ = VK_NULL_HANDLE;
        }
        swapchainImages_.clear();
    }

    void cleanup() {
        // Step 8: join the recording worker threads before any Vulkan object they
        // use (command pools, pipelines, render pass) is destroyed.
        shutdownRecordingWorkers();

        if (device_ != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device_);

            for (RecordingWorker& worker : recordingWorkers_) {
                if (worker.pool != VK_NULL_HANDLE) {
                    vkDestroyCommandPool(device_, worker.pool, nullptr);
                    worker.pool = VK_NULL_HANDLE;
                }
                worker.secondary.fill(VK_NULL_HANDLE);
            }

            for (VkSemaphore semaphore : renderFinishedSemaphores_) {
                vkDestroySemaphore(device_, semaphore, nullptr);
            }
            for (VkSemaphore semaphore : imageAvailableSemaphores_) {
                vkDestroySemaphore(device_, semaphore, nullptr);
            }
            for (VkFence fence : inFlightFences_) {
                vkDestroyFence(device_, fence, nullptr);
            }
        }
        renderFinishedSemaphores_.clear();
        imageAvailableSemaphores_.clear();
        inFlightFences_.clear();

        if (commandPool_ != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device_, commandPool_, nullptr);
            commandPool_ = VK_NULL_HANDLE;
        }

        if (device_ != VK_NULL_HANDLE) {
            for (size_t i = 0; i < uniformBuffers_.size(); ++i) {
                if (uniformBuffersMapped_[i] != nullptr) {
                    vkUnmapMemory(device_, uniformBufferMemories_[i]);
                }
                vkDestroyBuffer(device_, uniformBuffers_[i], nullptr);
                vkFreeMemory(device_, uniformBufferMemories_[i], nullptr);
            }
        }
        uniformBuffers_.clear();
        uniformBufferMemories_.clear();
        uniformBuffersMapped_.clear();

        if (device_ != VK_NULL_HANDLE) {
            if (descriptorPool_ != VK_NULL_HANDLE) {
                vkDestroyDescriptorPool(device_, descriptorPool_, nullptr);
            }
            descriptorPool_ = VK_NULL_HANDLE;

            for (Texture& texture : textures_) {
                if (texture.view != VK_NULL_HANDLE) {
                    vkDestroyImageView(device_, texture.view, nullptr);
                }
                if (texture.image != VK_NULL_HANDLE) {
                    vkDestroyImage(device_, texture.image, nullptr);
                }
                if (texture.memory != VK_NULL_HANDLE) {
                    vkFreeMemory(device_, texture.memory, nullptr);
                }
            }
            textures_.clear();

            if (textureSampler_ != VK_NULL_HANDLE) {
                vkDestroySampler(device_, textureSampler_, nullptr);
                textureSampler_ = VK_NULL_HANDLE;
            }

            if (vertexBuffer_ != VK_NULL_HANDLE) {
                vkDestroyBuffer(device_, vertexBuffer_, nullptr);
            }
            if (vertexBufferMemory_ != VK_NULL_HANDLE) {
                vkFreeMemory(device_, vertexBufferMemory_, nullptr);
            }
            if (indexBuffer_ != VK_NULL_HANDLE) {
                vkDestroyBuffer(device_, indexBuffer_, nullptr);
            }
            if (indexBufferMemory_ != VK_NULL_HANDLE) {
                vkFreeMemory(device_, indexBufferMemory_, nullptr);
            }
            vertexBuffer_ = VK_NULL_HANDLE;
            vertexBufferMemory_ = VK_NULL_HANDLE;
            indexBuffer_ = VK_NULL_HANDLE;
            indexBufferMemory_ = VK_NULL_HANDLE;

            // Compute particles: compute pipeline objects, GPU timer pool, SSBO.
            if (computePipeline_ != VK_NULL_HANDLE) {
                vkDestroyPipeline(device_, computePipeline_, nullptr);
                computePipeline_ = VK_NULL_HANDLE;
            }
            if (computePipelineLayout_ != VK_NULL_HANDLE) {
                vkDestroyPipelineLayout(device_, computePipelineLayout_, nullptr);
                computePipelineLayout_ = VK_NULL_HANDLE;
            }
            if (timestampQueryPool_ != VK_NULL_HANDLE) {
                vkDestroyQueryPool(device_, timestampQueryPool_, nullptr);
                timestampQueryPool_ = VK_NULL_HANDLE;
            }
            if (particleBuffer_ != VK_NULL_HANDLE) {
                vkDestroyBuffer(device_, particleBuffer_, nullptr);
                particleBuffer_ = VK_NULL_HANDLE;
            }
            if (particleBufferMemory_ != VK_NULL_HANDLE) {
                vkFreeMemory(device_, particleBufferMemory_, nullptr);
                particleBufferMemory_ = VK_NULL_HANDLE;
            }

            // Enemy MLP (step 7): compute pipeline, fence, weights/IO/staging buffers.
            // (mlpCommandBuffer_ is owned by commandPool_, already destroyed above.)
            if (mlpPipeline_ != VK_NULL_HANDLE) {
                vkDestroyPipeline(device_, mlpPipeline_, nullptr);
                mlpPipeline_ = VK_NULL_HANDLE;
            }
            if (mlpPipelineLayout_ != VK_NULL_HANDLE) {
                vkDestroyPipelineLayout(device_, mlpPipelineLayout_, nullptr);
                mlpPipelineLayout_ = VK_NULL_HANDLE;
            }
            if (mlpFence_ != VK_NULL_HANDLE) {
                vkDestroyFence(device_, mlpFence_, nullptr);
                mlpFence_ = VK_NULL_HANDLE;
            }
            if (mlpIoMapped_ != nullptr && mlpIoMemory_ != VK_NULL_HANDLE) {
                vkUnmapMemory(device_, mlpIoMemory_);
                mlpIoMapped_ = nullptr;
            }
            if (mlpStagingMapped_ != nullptr && mlpStagingMemory_ != VK_NULL_HANDLE) {
                vkUnmapMemory(device_, mlpStagingMemory_);
                mlpStagingMapped_ = nullptr;
            }
            if (mlpWeightsBuffer_ != VK_NULL_HANDLE) {
                vkDestroyBuffer(device_, mlpWeightsBuffer_, nullptr);
            }
            if (mlpWeightsMemory_ != VK_NULL_HANDLE) {
                vkFreeMemory(device_, mlpWeightsMemory_, nullptr);
            }
            if (mlpIoBuffer_ != VK_NULL_HANDLE) {
                vkDestroyBuffer(device_, mlpIoBuffer_, nullptr);
            }
            if (mlpIoMemory_ != VK_NULL_HANDLE) {
                vkFreeMemory(device_, mlpIoMemory_, nullptr);
            }
            if (mlpStagingBuffer_ != VK_NULL_HANDLE) {
                vkDestroyBuffer(device_, mlpStagingBuffer_, nullptr);
            }
            if (mlpStagingMemory_ != VK_NULL_HANDLE) {
                vkFreeMemory(device_, mlpStagingMemory_, nullptr);
            }
            mlpWeightsBuffer_ = VK_NULL_HANDLE;
            mlpWeightsMemory_ = VK_NULL_HANDLE;
            mlpIoBuffer_ = VK_NULL_HANDLE;
            mlpIoMemory_ = VK_NULL_HANDLE;
            mlpStagingBuffer_ = VK_NULL_HANDLE;
            mlpStagingMemory_ = VK_NULL_HANDLE;
            mlpDescriptorSet_ = VK_NULL_HANDLE;
            mlpCommandBuffer_ = VK_NULL_HANDLE;

            // Step 9 (GPU-driven entities): compute pipelines, entity/visible/args
            // buffers and the per-slot gameplay SSBOs + args staging buffers.
            if (entityUpdatePipeline_ != VK_NULL_HANDLE) {
                vkDestroyPipeline(device_, entityUpdatePipeline_, nullptr);
                entityUpdatePipeline_ = VK_NULL_HANDLE;
            }
            if (entityCullPipeline_ != VK_NULL_HANDLE) {
                vkDestroyPipeline(device_, entityCullPipeline_, nullptr);
                entityCullPipeline_ = VK_NULL_HANDLE;
            }
            if (writeTlasPipeline_ != VK_NULL_HANDLE) {
                vkDestroyPipeline(device_, writeTlasPipeline_, nullptr);
                writeTlasPipeline_ = VK_NULL_HANDLE;
            }
            if (entityComputePipelineLayout_ != VK_NULL_HANDLE) {
                vkDestroyPipelineLayout(device_, entityComputePipelineLayout_, nullptr);
                entityComputePipelineLayout_ = VK_NULL_HANDLE;
            }
            if (entityBuffer_ != VK_NULL_HANDLE) {
                vkDestroyBuffer(device_, entityBuffer_, nullptr);
                entityBuffer_ = VK_NULL_HANDLE;
            }
            if (entityBufferMemory_ != VK_NULL_HANDLE) {
                vkFreeMemory(device_, entityBufferMemory_, nullptr);
                entityBufferMemory_ = VK_NULL_HANDLE;
            }
            if (visibleEntityBuffer_ != VK_NULL_HANDLE) {
                vkDestroyBuffer(device_, visibleEntityBuffer_, nullptr);
                visibleEntityBuffer_ = VK_NULL_HANDLE;
            }
            if (visibleEntityBufferMemory_ != VK_NULL_HANDLE) {
                vkFreeMemory(device_, visibleEntityBufferMemory_, nullptr);
                visibleEntityBufferMemory_ = VK_NULL_HANDLE;
            }
            if (entityArgsBuffer_ != VK_NULL_HANDLE) {
                vkDestroyBuffer(device_, entityArgsBuffer_, nullptr);
                entityArgsBuffer_ = VK_NULL_HANDLE;
            }
            if (entityArgsBufferMemory_ != VK_NULL_HANDLE) {
                vkFreeMemory(device_, entityArgsBufferMemory_, nullptr);
                entityArgsBufferMemory_ = VK_NULL_HANDLE;
            }
            for (uint32_t slot = 0; slot < kMaxFramesInFlight; ++slot) {
                if (entityArgsStagingMapped_[slot] != nullptr &&
                    entityArgsStagingMemories_[slot] != VK_NULL_HANDLE) {
                    vkUnmapMemory(device_, entityArgsStagingMemories_[slot]);
                    entityArgsStagingMapped_[slot] = nullptr;
                }
                if (entityArgsStagingBuffers_[slot] != VK_NULL_HANDLE) {
                    vkDestroyBuffer(device_, entityArgsStagingBuffers_[slot], nullptr);
                    entityArgsStagingBuffers_[slot] = VK_NULL_HANDLE;
                }
                if (entityArgsStagingMemories_[slot] != VK_NULL_HANDLE) {
                    vkFreeMemory(device_, entityArgsStagingMemories_[slot], nullptr);
                    entityArgsStagingMemories_[slot] = VK_NULL_HANDLE;
                }
                if (gameplayEntityMapped_[slot] != nullptr &&
                    gameplayEntityMemories_[slot] != VK_NULL_HANDLE) {
                    vkUnmapMemory(device_, gameplayEntityMemories_[slot]);
                    gameplayEntityMapped_[slot] = nullptr;
                }
                if (gameplayEntityBuffers_[slot] != VK_NULL_HANDLE) {
                    vkDestroyBuffer(device_, gameplayEntityBuffers_[slot], nullptr);
                    gameplayEntityBuffers_[slot] = VK_NULL_HANDLE;
                }
                if (gameplayEntityMemories_[slot] != VK_NULL_HANDLE) {
                    vkFreeMemory(device_, gameplayEntityMemories_[slot], nullptr);
                    gameplayEntityMemories_[slot] = VK_NULL_HANDLE;
                }
            }

            // Ray tracing (step 6): TLAS slots first, then BLAS + build inputs.
            for (TlasSlot& slot : tlasSlots_) {
                if (slot.tlas != VK_NULL_HANDLE &&
                    rt_.destroyAccelerationStructure != nullptr) {
                    rt_.destroyAccelerationStructure(device_, slot.tlas, nullptr);
                }
                slot.tlas = VK_NULL_HANDLE;
                if (slot.instancesBuffer != VK_NULL_HANDLE) {
                    vkDestroyBuffer(device_, slot.instancesBuffer, nullptr);
                }
                if (slot.instancesMemory != VK_NULL_HANDLE) {
                    vkFreeMemory(device_, slot.instancesMemory, nullptr);
                }
                if (slot.tlasBuffer != VK_NULL_HANDLE) {
                    vkDestroyBuffer(device_, slot.tlasBuffer, nullptr);
                }
                if (slot.tlasMemory != VK_NULL_HANDLE) {
                    vkFreeMemory(device_, slot.tlasMemory, nullptr);
                }
                if (slot.scratchBuffer != VK_NULL_HANDLE) {
                    vkDestroyBuffer(device_, slot.scratchBuffer, nullptr);
                }
                if (slot.scratchMemory != VK_NULL_HANDLE) {
                    vkFreeMemory(device_, slot.scratchMemory, nullptr);
                }
                slot = TlasSlot{};
            }
            if (blas_ != VK_NULL_HANDLE && rt_.destroyAccelerationStructure != nullptr) {
                rt_.destroyAccelerationStructure(device_, blas_, nullptr);
            }
            blas_ = VK_NULL_HANDLE;
            if (blasBuffer_ != VK_NULL_HANDLE) {
                vkDestroyBuffer(device_, blasBuffer_, nullptr);
            }
            if (blasMemory_ != VK_NULL_HANDLE) {
                vkFreeMemory(device_, blasMemory_, nullptr);
            }
            if (blasScratchBuffer_ != VK_NULL_HANDLE) {
                vkDestroyBuffer(device_, blasScratchBuffer_, nullptr);
            }
            if (blasScratchMemory_ != VK_NULL_HANDLE) {
                vkFreeMemory(device_, blasScratchMemory_, nullptr);
            }
            if (rtBoxVertexBuffer_ != VK_NULL_HANDLE) {
                vkDestroyBuffer(device_, rtBoxVertexBuffer_, nullptr);
            }
            if (rtBoxVertexMemory_ != VK_NULL_HANDLE) {
                vkFreeMemory(device_, rtBoxVertexMemory_, nullptr);
            }
            if (rtBoxIndexBuffer_ != VK_NULL_HANDLE) {
                vkDestroyBuffer(device_, rtBoxIndexBuffer_, nullptr);
            }
            if (rtBoxIndexMemory_ != VK_NULL_HANDLE) {
                vkFreeMemory(device_, rtBoxIndexMemory_, nullptr);
            }
            blasBuffer_ = VK_NULL_HANDLE;
            blasMemory_ = VK_NULL_HANDLE;
            blasScratchBuffer_ = VK_NULL_HANDLE;
            blasScratchMemory_ = VK_NULL_HANDLE;
            rtBoxVertexBuffer_ = VK_NULL_HANDLE;
            rtBoxVertexMemory_ = VK_NULL_HANDLE;
            rtBoxIndexBuffer_ = VK_NULL_HANDLE;
            rtBoxIndexMemory_ = VK_NULL_HANDLE;
        }

        cleanupSwapchain();

        if (device_ != VK_NULL_HANDLE) {
            // Step 10: save pipeline cache to disk
            if (pipelineCache_ != VK_NULL_HANDLE) {
                size_t cacheSize = 0;
                VkResult result = vkGetPipelineCacheData(device_, pipelineCache_, &cacheSize, nullptr);
                if (result == VK_SUCCESS && cacheSize > 0) {
                    std::vector<char> cacheData(cacheSize);
                    result = vkGetPipelineCacheData(device_, pipelineCache_, &cacheSize, cacheData.data());
                    if (result == VK_SUCCESS) {
                        std::ofstream file(pipelineCachePath_, std::ios::binary);
                        if (file.is_open()) {
                            file.write(cacheData.data(), static_cast<std::streamsize>(cacheData.size()));
                            std::cout << "Pipeline cache saved to " << pipelineCachePath_.string()
                                      << " (" << cacheData.size() << " bytes)\n";
                        }
                    }
                }
            }

            if (mlpDescriptorSetLayout_ != VK_NULL_HANDLE) {
                vkDestroyDescriptorSetLayout(device_, mlpDescriptorSetLayout_, nullptr);
                mlpDescriptorSetLayout_ = VK_NULL_HANDLE;
            }
            if (descriptorSetLayout_ != VK_NULL_HANDLE) {
                vkDestroyDescriptorSetLayout(device_, descriptorSetLayout_, nullptr);
                descriptorSetLayout_ = VK_NULL_HANDLE;
            }
            if (pipelineCache_ != VK_NULL_HANDLE) {
                vkDestroyPipelineCache(device_, pipelineCache_, nullptr);
                pipelineCache_ = VK_NULL_HANDLE;
            }
            if (timelineSemaphore_ != VK_NULL_HANDLE) {
                vkDestroySemaphore(device_, timelineSemaphore_, nullptr);
                timelineSemaphore_ = VK_NULL_HANDLE;
            }

            // Step 13a: destroy sub-allocator AFTER all buffers are destroyed.
            if (g_subAlloc != nullptr) {
                g_subAlloc->destroy();
                delete g_subAlloc;
                g_subAlloc = nullptr;
            }

            // Step 13a: final memory budget
            if (g_memBudgetAvailable) {
                logMemoryBudgetStatic(physicalDevice_);
            }

            // Step 18: tear the audio device down before the Vulkan device.
            audio_shutdown(&audioEngineMember_);

            vkDestroyDevice(device_, nullptr);
            device_ = VK_NULL_HANDLE;
        }

        if (surface_ != VK_NULL_HANDLE) {
            vkDestroySurfaceKHR(instance_, surface_, nullptr);
            surface_ = VK_NULL_HANDLE;
        }

        if (debugMessenger_ != VK_NULL_HANDLE && destroyDebugUtilsMessenger_ != nullptr) {
            destroyDebugUtilsMessenger_(instance_, debugMessenger_, nullptr);
            debugMessenger_ = VK_NULL_HANDLE;
        }

        if (instance_ != VK_NULL_HANDLE) {
            vkDestroyInstance(instance_, nullptr);
            instance_ = VK_NULL_HANDLE;
        }

        if (window_ != nullptr) {
            glfwDestroyWindow(window_);
            window_ = nullptr;
        }
        if (glfwInitialized_) {
            glfwTerminate();
            glfwInitialized_ = false;
        }

        // Step 10: log memory allocation summary
        std::cout << "\nMemory allocation summary:\n"
                  << "  Device-local (VRAM): " << (totalDeviceAllocated_ / 1024.0 / 1024.0)
                  << " MB\n"
                  << "  Host-visible (RAM):  " << (totalHostAllocated_ / 1024.0 / 1024.0)
                  << " MB\n"
                  << "  Total:               " << ((totalDeviceAllocated_ + totalHostAllocated_) / 1024.0 / 1024.0)
                  << " MB\n";
    }

    // ---------------------------------------------------------------- members
    GLFWwindow* window_ = nullptr;
    bool glfwInitialized_ = false;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debugMessenger_ = VK_NULL_HANDLE;
    PFN_vkDestroyDebugUtilsMessengerEXT destroyDebugUtilsMessenger_ = nullptr;
    bool useValidationLayers_ = false;

    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue graphicsQueue_ = VK_NULL_HANDLE;
    VkQueue presentQueue_ = VK_NULL_HANDLE;
    QueueFamilyIndices queueFamilies_;

    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    std::vector<VkImage> swapchainImages_;
    VkFormat swapchainFormat_ = VK_FORMAT_UNDEFINED;
    VkExtent2D swapchainExtent_{};
    std::vector<VkImageView> swapchainImageViews_;

    VkRenderPass renderPass_ = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptorSetLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline graphicsPipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout backgroundPipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline backgroundPipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout particlePipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline particlePipeline_ = VK_NULL_HANDLE;
    std::vector<VkFramebuffer> swapchainFramebuffers_;

    // Step 8 (VK_EXT_mesh_shader): device support / active particle path.
    bool meshShaderAvailable_ = false;  // extension + taskShader + meshShader reported by the GPU
    bool useMeshParticles_ = false;     // true when the task+mesh particle pipeline is active
    PFN_vkCmdDrawMeshTasksEXT cmdDrawMeshTasks_ = nullptr;
    PFN_vkCmdDrawMeshTasksIndirectEXT cmdDrawMeshTasksIndirect_ = nullptr;

    // Step 9 (per-stage GPU timestamps): sum/min/max per stage, logged every N frames.
    struct StageTimingStats {
        double sum = 0.0;
        double min = 0.0;
        double max = 0.0;
        uint64_t samples = 0;
    };
    std::array<StageTimingStats, kStageCount> stageStats_{};
    uint64_t nextStageLogFrame_ = kStageLogInterval;
    double loopStartTime_ = 0.0;

    // Step 11: CPU frame profiling accumulators (per-frame phases, 60-frame window
    // and overall averages) + runtime configuration (RT / entity / particle scale).
    std::array<double, kCpuPhaseCount> cpuLastMs_{};
    std::array<double, kCpuPhaseCount> cpuWindowSumMs_{};
    std::array<double, kCpuPhaseCount> cpuOverallSumMs_{};
    double cpuLastWorkerAvgMs_ = 0.0;
    double cpuWorkerWindowSumMs_ = 0.0;
    double cpuWorkerOverallSumMs_ = 0.0;
    uint64_t cpuWindowFrames_ = 0;
    uint64_t cpuOverallFrames_ = 0;
    double cpuWindowStartTime_ = 0.0;

    uint32_t rtSamples_ = kDefaultRtSamples;
    bool reflections_ = false;
    uint32_t entityCount_ = kDefaultEntityCount;
    uint32_t particleCount_ = kDefaultParticleCount;
    // Step 12: RT LOD / decimation parameters (runtime, from command line).
    uint32_t rtEntityLod_ = kDefaultRtEntityLod;
    float rtLodThreshold_ = kDefaultRtLodThreshold;
    uint32_t rtDecimation_ = kDefaultRtDecimation;
    uint32_t reflectionDecimation_ = kDefaultReflectionDecimation;  // Step 15: floor reflection decimation
    uint32_t particleWorkgroups_ = 0;
    uint32_t particleMeshWorkgroups_ = 0;
    uint32_t entityUpdateWorkgroups_ = 0;
    uint32_t totalTlasInstanceCount_ = 0;
    uint32_t tlasWriteWorkgroups_ = 0;

    // Step 9 (GPU-driven entities + GPU-written TLAS instances): graphics task+mesh
    // pipeline (tied to renderPass_) + 3 compute pipelines (shared layout) + buffers.
    VkPipelineLayout entityPipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline entityPipeline_ = VK_NULL_HANDLE;
    VkPipelineLayout entityComputePipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline entityUpdatePipeline_ = VK_NULL_HANDLE;
    VkPipeline entityCullPipeline_ = VK_NULL_HANDLE;
    VkPipeline writeTlasPipeline_ = VK_NULL_HANDLE;
    VkBuffer entityBuffer_ = VK_NULL_HANDLE;  // binding 4: entityCount_ x EntityGPU
    VkDeviceMemory entityBufferMemory_ = VK_NULL_HANDLE;
    VkBuffer visibleEntityBuffer_ = VK_NULL_HANDLE;  // binding 5: entityCount_ x uint index
    VkDeviceMemory visibleEntityBufferMemory_ = VK_NULL_HANDLE;
    VkBuffer entityArgsBuffer_ = VK_NULL_HANDLE;  // binding 6: indirect args + visibleCount
    VkDeviceMemory entityArgsBufferMemory_ = VK_NULL_HANDLE;
    std::array<VkBuffer, kMaxFramesInFlight> entityArgsStagingBuffers_{};
    std::array<VkDeviceMemory, kMaxFramesInFlight> entityArgsStagingMemories_{};
    std::array<void*, kMaxFramesInFlight> entityArgsStagingMapped_{};
    std::array<VkBuffer, kMaxFramesInFlight> gameplayEntityBuffers_{};  // binding 7: 6 entities
    std::array<VkDeviceMemory, kMaxFramesInFlight> gameplayEntityMemories_{};
    std::array<void*, kMaxFramesInFlight> gameplayEntityMapped_{};

    // Compute particle simulation: standalone compute pipeline, particle SSBO, GPU timer.
    VkPipelineLayout computePipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline computePipeline_ = VK_NULL_HANDLE;
    VkBuffer particleBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory particleBufferMemory_ = VK_NULL_HANDLE;
    VkQueryPool timestampQueryPool_ = VK_NULL_HANDLE;
    double timestampPeriodNs_ = 1.0;
    std::array<uint64_t, kMaxFramesInFlight> slotFrameNumber_{};
    uint64_t framesSubmitted_ = 0;
    double dispatchMsSum_ = 0.0;
    double dispatchMsMin_ = 0.0;
    double dispatchMsMax_ = 0.0;
    uint64_t dispatchSamples_ = 0;
    float lastDeltaTime_ = 0.0f;
    float simulationTime_ = 0.0f;
    Vec4 uboLight_{0.0f, 0.0f, kLightIntensity, 0.0f};  // orbiting light for RT shading

    // Enemy MLP (step 7): compute policy, fixed weights -> SSBO, async 10 Hz decisions.
    VkDescriptorSetLayout mlpDescriptorSetLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout mlpPipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline mlpPipeline_ = VK_NULL_HANDLE;
    VkDescriptorSet mlpDescriptorSet_ = VK_NULL_HANDLE;
    VkBuffer mlpWeightsBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory mlpWeightsMemory_ = VK_NULL_HANDLE;
    VkBuffer mlpIoBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory mlpIoMemory_ = VK_NULL_HANDLE;
    void* mlpIoMapped_ = nullptr;
    VkBuffer mlpStagingBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory mlpStagingMemory_ = VK_NULL_HANDLE;
    void* mlpStagingMapped_ = nullptr;
    VkCommandBuffer mlpCommandBuffer_ = VK_NULL_HANDLE;
    VkFence mlpFence_ = VK_NULL_HANDLE;
    std::array<MlpDecision, kMlpEnemyCount> mlpInFlight_{};  // snapshot of the in-flight GPU job
    std::array<MlpDecision, kMlpEnemyCount> mlpReady_{};     // latest read-back decisions
    bool mlpResultReady_ = false;
    bool mlpJobPending_ = false;
    bool playerMoving_ = false;
    float mlpDecisionAccumulator_ = kMlpDecisionPeriod;  // first batch at the end of frame 1
    uint64_t mlpBatchesSubmitted_ = 0;
    uint64_t mlpDecisionsEvaluated_ = 0;
    uint64_t mlpAgreements_ = 0;
    uint64_t mlpStateChanges_ = 0;
    uint64_t mlpFallbacksApplied_ = 0;
    double mlpGpuMsSum_ = 0.0;
    double mlpGpuMsMin_ = 0.0;
    double mlpGpuMsMax_ = 0.0;
    uint64_t mlpGpuSamples_ = 0;

    // Ray tracing (step 6 + 9 + 11): VK_KHR_ray_query. BLAS = unit box (12 triangles,
    // sprite footprint extruded above/below the floor), one TLAS slot per frame in
    // flight (6 + entityCount_ GPU-written instances, BUILD once per slot/count change
    // then UPDATE); the instance buffer is device-local and never mapped by the CPU.
    struct TlasSlot {
        VkBuffer instancesBuffer = VK_NULL_HANDLE;
        VkDeviceMemory instancesMemory = VK_NULL_HANDLE;
        VkDeviceAddress instancesAddress = 0;
        VkBuffer tlasBuffer = VK_NULL_HANDLE;
        VkDeviceMemory tlasMemory = VK_NULL_HANDLE;
        VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
        VkBuffer scratchBuffer = VK_NULL_HANDLE;
        VkDeviceMemory scratchMemory = VK_NULL_HANDLE;
        VkDeviceAddress scratchAddress = 0;
        bool built = false;  // false until this slot's TLAS has been built once
    };
    RayTracingFunctions rt_;
    uint32_t rtScratchAlignment_ = 256;
    VkAccelerationStructureKHR blas_ = VK_NULL_HANDLE;
    VkBuffer blasBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory blasMemory_ = VK_NULL_HANDLE;
    VkDeviceSize blasSize_ = 0;
    VkDeviceAddress blasAddress_ = 0;
    VkBuffer blasScratchBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory blasScratchMemory_ = VK_NULL_HANDLE;
    VkBuffer rtBoxVertexBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory rtBoxVertexMemory_ = VK_NULL_HANDLE;
    VkBuffer rtBoxIndexBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory rtBoxIndexMemory_ = VK_NULL_HANDLE;
    std::array<TlasSlot, kMaxFramesInFlight> tlasSlots_{};
    VkDeviceSize tlasSize_ = 0;
    VkDeviceSize tlasScratchSize_ = 0;
    VkDeviceSize tlasScratchAllocationSize_ = 0;

    VkCommandPool commandPool_ = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> commandBuffers_;

    // Step 8 (multi-thread command buffer recording): one persistent worker
    // thread + own command pool + one secondary command buffer per frame slot.
    struct RecordingWorker {
        VkCommandPool pool = VK_NULL_HANDLE;
        std::array<VkCommandBuffer, kMaxFramesInFlight> secondary{};
        VkCommandBuffer jobCommandBuffer = VK_NULL_HANDLE;
        uint32_t jobImageIndex = 0;
        uint32_t jobFrameIndex = 0;
        uint32_t generation = 0;
        bool stop = false;
        bool done = false;
        double lastRecordMs = 0.0;
        std::exception_ptr error;
        std::mutex mutex;
        std::condition_variable cv;
        std::thread thread;
    };
    std::array<RecordingWorker, kRecordingWorkerCount> recordingWorkers_{};
    std::chrono::steady_clock::time_point recordingWindowStart_{};
    uint64_t recordingJobs_ = 0;
    double recordingWindowMsSum_ = 0.0;
    uint64_t recordingWindowSamples_ = 0;

    // Geometry: one textured quad (4 vertices, 2 triangles).
    std::vector<Vertex> vertices_ = {
        {{-0.5f, 0.5f}, {1.0f, 1.0f, 1.0f}, {0.0f, 0.0f}},  // top-left
        {{0.5f, 0.5f}, {1.0f, 1.0f, 1.0f}, {1.0f, 0.0f}},    // top-right
        {{0.5f, -0.5f}, {1.0f, 1.0f, 1.0f}, {1.0f, 1.0f}},   // bottom-right
        {{-0.5f, -0.5f}, {1.0f, 1.0f, 1.0f}, {0.0f, 1.0f}},  // bottom-left
    };
    std::vector<uint32_t> indices_ = {0, 1, 2, 2, 3, 0};

    VkBuffer vertexBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory vertexBufferMemory_ = VK_NULL_HANDLE;
    VkBuffer indexBuffer_ = VK_NULL_HANDLE;
    VkDeviceMemory indexBufferMemory_ = VK_NULL_HANDLE;

    std::vector<VkBuffer> uniformBuffers_;
    std::vector<VkDeviceMemory> uniformBufferMemories_;
    std::vector<void*> uniformBuffersMapped_;

    VkDescriptorPool descriptorPool_ = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> descriptorSets_;

    // Bindless texture array: textures_[t] is sampled when textureIndex == t.
    std::vector<Texture> textures_;
    VkSampler textureSampler_ = VK_NULL_HANDLE;  // shared by every bindless slot

    std::vector<VkSemaphore> imageAvailableSemaphores_;
    std::vector<VkSemaphore> renderFinishedSemaphores_;
    std::vector<VkFence> inFlightFences_;
    uint32_t currentFrame_ = 0;
    bool framebufferResized_ = false;

    Camera camera_;

    // Step 16: gameplay parameters
    int playerHp_ = 3;
    int enemyHp_ = 3;
    float invulnTime_ = 1.0f;
    float respawnTime_ = 3.0f;
    float fireCooldown_ = 0.25f;
    float bulletSpeed_ = 4.0f;
    float bulletLife_ = 2.0f;
    float surviveTime_ = 60.0f;

    // Step 16: runtime gameplay state
    float fireCooldownTimer_ = 0.0f;
    float gameTime_ = 0.0f;
    game::GameState gameState_ = game::GameState::Playing;

    // Step 16: bullet pool
    static constexpr uint32_t kMaxBullets = 32;
    std::array<game::Bullet, kMaxBullets> bullets_{};
    // Step 17: UI text secondary (recorded on the main thread, executed last) + stats.
    std::array<VkCommandBuffer, kMaxFramesInFlight> uiCommandBuffers_{};
    uint64_t uiGlyphsRecorded_ = 0;
    uint64_t uiFramesRecorded_ = 0;

    // Step 16: proof that bullets are drawn once (worker 1 only, after particles).
    std::array<std::atomic<uint64_t>, kRecordingWorkerCount> bulletDrawsByWorker_{};

    // entities_[0] = player (WASD/arrows).
    // entities_[1..4] = FSM enemies (home, scale, rot, rotSpeed, patrolRange,
    //                   patrolSpeed, chaseSpeed, idleDuration).
    // entities_[5] = static spinning object.
    std::array<Entity, 6> entities_ = {{
        makePlayerEntity(playerHp_),
        makeEnemyEntity({-1.15f, 0.50f}, 0.46f, 0.25f, 0.50f, 0.20f, 0.22f, 0.58f, 0.9f, enemyHp_),
        makeEnemyEntity({1.10f, 0.52f}, 0.38f, -0.35f, -0.70f, 0.18f, 0.26f, 0.64f, 1.2f, enemyHp_),
        makeEnemyEntity({-1.12f, -0.52f}, 0.52f, 0.55f, 0.35f, 0.20f, 0.20f, 0.56f, 1.5f, enemyHp_),
        makeEnemyEntity({1.15f, -0.48f}, 0.34f, -0.20f, -0.55f, 0.20f, 0.28f, 0.66f, 1.8f, enemyHp_),
        makeObjectEntity({0.0f, 0.68f}, 0.40f, 0.10f, 0.20f),
    }};

    int maxFrames_ = 0;
    bool mlpEnabled_ = true;  // false with --fsm: pure C++ FSM path (no MLP dispatches)
    bool forceLegacyParticles_ = false;  // true with --legacy-particles: skip mesh pipeline
    bool noVsync_ = false;        // --no-vsync: use MAILBOX/IMMEDIATE present mode
    bool tlasRebuild_ = false;    // --tlas-rebuild: force full rebuild every frame
    bool useDescriptorBuffer_ = false;  // --descriptor-buffer: experimental VK_EXT_descriptor_buffer

    TlasUpdateMode tlasMode_ = kDefaultTlasMode;  // TLAS update mode chosen this frame
    uint32_t lastTlasInstanceCount_ = 0;          // previous frame's TLAS instance count
    TlasUpdateMode lastLoggedTlasMode_ = TlasUpdateMode::Update;
    bool tlasModeLogged_ = false;
    bool tlasRebuildLogged_ = false;

    // Step 10: timeline semaphore for frame synchronization
    VkSemaphore timelineSemaphore_ = VK_NULL_HANDLE;
    uint64_t timelineValue_ = 0;

    // Step 10: pipeline cache
    VkPipelineCache pipelineCache_ = VK_NULL_HANDLE;
    std::filesystem::path pipelineCachePath_;
    bool pipelineCacheLoaded_ = false;

    // Step 10: memory allocator statistics
    uint64_t totalDeviceAllocated_ = 0;
    uint64_t totalHostAllocated_ = 0;
};

}  // namespace

int main(int argc, char** argv) {
    int maxFrames = 0;
    bool mlpEnabled = true;
    bool forceLegacyParticles = false;
    bool noVsync = false;
    bool tlasRebuild = false;
    bool reflections = false;
    uint32_t rtSamples = kDefaultRtSamples;
    uint32_t entityCount = kDefaultEntityCount;
    uint32_t particleCount = kDefaultParticleCount;
    uint32_t rtEntityLod = kDefaultRtEntityLod;
    float rtLodThreshold = kDefaultRtLodThreshold;
    uint32_t rtDecimation = kDefaultRtDecimation;
    uint32_t reflectionDecimation = kDefaultReflectionDecimation;  // Step 15: floor reflection decimation
    bool useDescriptorBuffer = false;  // Step 13b: experimental descriptor buffer

    // Step 16: gameplay parameters
    int playerHp = 3;              // --player-hp
    int enemyHp = 3;               // --enemy-hp
    bool noAudio = false;          // --no-audio
    float invulnTime = 1.0f;       // --invuln-time
    float respawnTime = 3.0f;      // --respawn-time
    float fireCooldown = 0.25f;    // --fire-cooldown
    float bulletSpeed = 4.0f;      // --bullet-speed
    float bulletLife = 2.0f;       // --bullet-life
    float surviveTime = 60.0f;     // --survive-time

    auto parseUnsigned = [](const char* text, uint32_t& out) -> bool {
        if (text == nullptr || *text == '\0' || *text == '-') {
            return false;
        }
        char* end = nullptr;
        errno = 0;
        const unsigned long value = std::strtoul(text, &end, 10);
        if (errno != 0 || end == text || *end != '\0' || value > 0xFFFFFFFFul) {
            return false;
        }
        out = static_cast<uint32_t>(value);
        return true;
    };

    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--frames" && i + 1 < argc) {
            maxFrames = std::atoi(argv[++i]);
        } else if (argument == "--fsm") {
            mlpEnabled = false;
        } else if (argument == "--legacy-particles") {
            forceLegacyParticles = true;
        } else if (argument == "--no-vsync") {
            noVsync = true;
        } else if (argument == "--no-audio") {
            noAudio = true;
        } else if (argument == "--tlas-rebuild") {
            tlasRebuild = true;
        } else if (argument == "--reflections") {
            reflections = true;
        } else if (argument == "--reflection-decimation" && i + 1 < argc) {
            uint32_t value = 0;
            if (!parseUnsigned(argv[++i], value) || value == 0 || (value & (value - 1)) != 0 || value > 4) {
                std::cerr << "--reflection-decimation expects 1, 2 or 4 (power of two, max 4)\n";
                return EXIT_FAILURE;
            }
            reflectionDecimation = value;
        } else if (argument == "--rt-samples" && i + 1 < argc) {
            uint32_t value = 0;
            if (!parseUnsigned(argv[++i], value) ||
                (value != 1 && value != 2 && value != 4 && value != 8)) {
                std::cerr << "--rt-samples expects 1, 2, 4 or 8\n";
                return EXIT_FAILURE;
            }
            rtSamples = value;
        } else if (argument == "--entity-count" && i + 1 < argc) {
            uint32_t value = 0;
            if (!parseUnsigned(argv[++i], value) || value == 0 ||
                (value % kDecorativeBatchSize) != 0 ||
                value > kMaxSupportedEntityCount) {
                std::cerr << "--entity-count expects a positive multiple of "
                          << kDecorativeBatchSize << " up to " << kMaxSupportedEntityCount
                          << "\n";
                return EXIT_FAILURE;
            }
            entityCount = value;
        } else if (argument == "--rt-entity-lod" && i + 1 < argc) {
            uint32_t value = 0;
            if (!parseUnsigned(argv[++i], value) || value > kMaxSupportedEntityCount) {
                std::cerr << "--rt-entity-lod expects 0.." << kMaxSupportedEntityCount << " (0 = all entities full RT)\n";
                return EXIT_FAILURE;
            }
            rtEntityLod = value;
        } else if (argument == "--rt-lod-threshold" && i + 1 < argc) {
            char* end = nullptr;
            errno = 0;
            float value = std::strtof(argv[++i], &end);
            if (errno != 0 || end == argv[i] || *end != '\0' || value < 0.0f) {
                std::cerr << "--rt-lod-threshold expects a non-negative float (screen-space pixels^2)\n";
                return EXIT_FAILURE;
            }
            rtLodThreshold = value;
        } else if (argument == "--rt-decimation" && i + 1 < argc) {
            uint32_t value = 0;
            if (!parseUnsigned(argv[++i], value) || value == 0 || (value & (value - 1)) != 0 || value > 16) {
                std::cerr << "--rt-decimation expects a power of two between 1 and 16\n";
                return EXIT_FAILURE;
            }
            rtDecimation = value;
        } else if (argument == "--descriptor-buffer") {
            // Step 13b: experimental descriptor buffer for UBO+TLAS
            useDescriptorBuffer = true;
        } else if (argument == "--player-hp" && i + 1 < argc) {
            uint32_t value = 0;
            if (!parseUnsigned(argv[++i], value) || value == 0 || value > 10) {
                std::cerr << "--player-hp expects 1..10\n";
                return EXIT_FAILURE;
            }
            playerHp = static_cast<int>(value);
        } else if (argument == "--enemy-hp" && i + 1 < argc) {
            uint32_t value = 0;
            if (!parseUnsigned(argv[++i], value) || value == 0 || value > 10) {
                std::cerr << "--enemy-hp expects 1..10\n";
                return EXIT_FAILURE;
            }
            enemyHp = static_cast<int>(value);
        } else if (argument == "--invuln-time" && i + 1 < argc) {
            char* end = nullptr;
            errno = 0;
            float value = std::strtof(argv[++i], &end);
            if (errno != 0 || end == argv[i] || *end != '\0' || value < 0.0f || value > 5.0f) {
                std::cerr << "--invuln-time expects 0..5 seconds\n";
                return EXIT_FAILURE;
            }
            invulnTime = value;
        } else if (argument == "--respawn-time" && i + 1 < argc) {
            char* end = nullptr;
            errno = 0;
            float value = std::strtof(argv[++i], &end);
            if (errno != 0 || end == argv[i] || *end != '\0' || value < 0.0f || value > 10.0f) {
                std::cerr << "--respawn-time expects 0..10 seconds\n";
                return EXIT_FAILURE;
            }
            respawnTime = value;
        } else if (argument == "--fire-cooldown" && i + 1 < argc) {
            char* end = nullptr;
            errno = 0;
            float value = std::strtof(argv[++i], &end);
            if (errno != 0 || end == argv[i] || *end != '\0' || value < 0.05f || value > 2.0f) {
                std::cerr << "--fire-cooldown expects 0.05..2.0 seconds\n";
                return EXIT_FAILURE;
            }
            fireCooldown = value;
        } else if (argument == "--bullet-speed" && i + 1 < argc) {
            char* end = nullptr;
            errno = 0;
            float value = std::strtof(argv[++i], &end);
            if (errno != 0 || end == argv[i] || *end != '\0' || value < 0.5f || value > 20.0f) {
                std::cerr << "--bullet-speed expects 0.5..20.0 units/s\n";
                return EXIT_FAILURE;
            }
            bulletSpeed = value;
        } else if (argument == "--bullet-life" && i + 1 < argc) {
            char* end = nullptr;
            errno = 0;
            float value = std::strtof(argv[++i], &end);
            if (errno != 0 || end == argv[i] || *end != '\0' || value < 0.1f || value > 10.0f) {
                std::cerr << "--bullet-life expects 0.1..10.0 seconds\n";
                return EXIT_FAILURE;
            }
            bulletLife = value;
        } else if (argument == "--survive-time" && i + 1 < argc) {
            char* end = nullptr;
            errno = 0;
            float value = std::strtof(argv[++i], &end);
            if (errno != 0 || end == argv[i] || *end != '\0' || value < 1.0f || value > 300.0f) {
                std::cerr << "--survive-time expects 1..300 seconds\n";
                return EXIT_FAILURE;
            }
            surviveTime = value;
        } else if (argument == "--particle-count" && i + 1 < argc) {
            uint32_t value = 0;
            if (!parseUnsigned(argv[++i], value) || value == 0 ||
                (value % kParticleMeshInvocations) != 0 ||
                value > kMaxSupportedParticleCount) {
                std::cerr << "--particle-count expects a positive multiple of "
                          << kParticleMeshInvocations << " up to "
                          << kMaxSupportedParticleCount << "\n";
                return EXIT_FAILURE;
            }
            particleCount = value;
        } else if (argument == "--help" || argument == "-h") {
            std::cout << "Usage: vulkan_and_game [--frames N] [--fsm] [--legacy-particles] "
                         "[--no-vsync] [--tlas-rebuild] [--descriptor-buffer]\n"
                         "       [--rt-samples N] [--reflections] [--reflection-decimation N] [--entity-count K] "
                         "[--particle-count P] [--rt-entity-lod K] [--rt-lod-threshold F] [--rt-decimation N]\n"
                         "       [--player-hp N] [--enemy-hp N] [--invuln-time S] [--respawn-time S] "
                         "[--fire-cooldown S] [--bullet-speed V] [--bullet-life S] [--survive-time S]\n"
                         "  --frames N           render N frames, then exit (0 = run until window closes)\n"
                         "  --fsm                disable the GPU MLP policy and use the pure C++ FSM only\n"
                         "  --legacy-particles   use the old particle.vert instanced quad draw instead of\n"
                         "                       the VK_EXT_mesh_shader task+mesh particle pipeline\n"
                         "  --no-vsync           disable vsync (use MAILBOX or IMMEDIATE present mode)\n"
                         "  --tlas-rebuild       force TLAS full rebuild every frame (instead of UPDATE mode)\n"
                         "  --descriptor-buffer  (experimental) use VK_EXT_descriptor_buffer for UBO+TLAS\n"
                         "  --rt-samples N       shadow rays per RT pixel: 1 (A/B baseline), 2, 4 (default), 8\n"
                         "  --reflections        enable floor RT reflections in background.frag\n"
                         "  --reflection-decimation N  floor reflection decimation: 1 (default), 2 (checkerboard), 4 (block)\n"
                         "  --entity-count K     decorative GPU entities (multiple of 64, default 4096)\n"
                         "  --particle-count P   particles (multiple of 64, default 16384)\n"
                         "  --rt-entity-lod K    max decorative entities with full RT (0 = all, default 512)\n"
                         "  --rt-lod-threshold F screen-space area threshold (pixels^2, 0 = count-based)\n"
                         "  --rt-decimation N    pixel decimation for decorative (1,2,4,8,16; default 1)\n"
                         "  --player-hp N        player HP (1..10, default 3)\n"
                         "  --enemy-hp N         enemy HP (1..10, default 3)\n"
                         "  --invuln-time S      invulnerability after a hit (0..5 s, default 1)\n"
                         "  --respawn-time S     enemy respawn delay after death (0..10 s, default 3)\n"
                         "  --fire-cooldown S    delay between bullets (0.05..2 s, default 0.25)\n"
                         "  --bullet-speed V     bullet speed (0.5..20 units/s, default 4)\n"
                         "  --bullet-life S      bullet lifetime (0.1..10 s, default 2)\n"
                         "  --survive-time S     survive this long to win (1..300 s, default 60)\n";
            return EXIT_SUCCESS;
        } else {
            std::cerr << "Unknown or incomplete argument: " << argument << "\n";
            return EXIT_FAILURE;
        }
    }

    std::cout << "Vulkan sprite starting ("
              << (kEnableValidationLayers ? "debug build, validation requested"
                                          : "release build")
              << ", " << kWidth << "x" << kHeight << ", rt-samples=" << rtSamples
              << ", reflections=" << (reflections ? "on" : "off")
              << ", entities=" << entityCount << ", particles=" << particleCount
              << ", rt-entity-lod=" << rtEntityLod
              << ", rt-lod-threshold=" << rtLodThreshold
              << ", rt-decimation=" << rtDecimation << ")\n";

    // Step 18: honour --no-audio before the audio engine is created.
    g_no_audio = noAudio;

    try {
        VulkanApp app(maxFrames, mlpEnabled, forceLegacyParticles, noVsync, tlasRebuild,
                      rtSamples, reflections, entityCount, particleCount,
                      rtEntityLod, rtLodThreshold, rtDecimation, reflectionDecimation, useDescriptorBuffer,
                      playerHp, enemyHp, invulnTime, respawnTime,
                      fireCooldown, bulletSpeed, bulletLife, surviveTime);
        app.run();
    } catch (const std::exception& error) {
        std::cerr << "FATAL: " << error.what() << "\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
