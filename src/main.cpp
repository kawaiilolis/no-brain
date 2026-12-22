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
//   * compute particles              -> particle.comp writes a 16384-particle SSBO
//                                       (binding 2); barrier COMPUTE->VERTEX; particle.vert
//                                       reads it via gl_InstanceIndex (instanced quad draw),
//                                       GPU timestamps measure the dispatch time per frame
//   * ray tracing (ray query)        -> VK_KHR_ray_query: BLAS = unit thin box (sprite quad
//                                       extruded), TLAS = 6 entity instances rebuilt every
//                                       frame; binding 3 = TLAS; sprite.frag + background.frag
//                                       cast 1 ray/pixel toward an orbiting point light for
//                                       2D lighting + ray-traced shadows

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>
#include <windows.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "stb_image.h"
#include "game.h"

namespace {

using game::AABB;
using game::distance;
using game::Entity;
using game::EnemyState;
using game::EntityKind;
using game::enemyStateName;
using game::keepInsideView;
using game::makeAABB;
using game::overlaps;
using game::updateEnemy;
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
constexpr uint32_t kTextureCount = 4;
static_assert(kTextureCount <= kMaxTextures, "Texture count must fit MAX_TEXTURES slots");

constexpr const char* kTextureFiles[kTextureCount] = {
    "textures/player.png",
    "textures/enemy_idle.png",
    "textures/enemy_chase.png",
    "textures/obstacle.png",
};

// Compute particles (step 5): one SSBO shared by particle.comp (write) and
// particle.vert (read). 16384 particles x 32 bytes = 512 KiB.
constexpr uint32_t kParticleCount = 16384;
constexpr uint32_t kParticleWorkgroupSize = 256;
constexpr uint32_t kParticleWorkgroups =
    (kParticleCount + kParticleWorkgroupSize - 1) / kParticleWorkgroupSize;
constexpr uint32_t kMaxAttackSources = 4;  // the 4 FSM enemies (entities_[1..4])

// Ray tracing (step 6): VK_KHR_ray_query, exactly one ray per fragment, inline
// in the fragment shaders (no ray tracing pipeline). Each entity is a thin box
// (the sprite quad extruded along Z) in the TLAS; rays travel in the z = 0 plane
// toward an orbiting point light stored in CameraUBO::light.
constexpr float kRtBoxThickness = 0.12f;     // world-space box thickness around z = 0
constexpr float kLightOrbitSpeed = 0.55f;    // radians / second
constexpr float kLightOrbitRadiusX = 1.38f;
constexpr float kLightOrbitRadiusY = 0.66f;
constexpr float kLightIntensity = 1.0f;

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
    Mat4 viewProj;  // offset 0,  64 bytes
    Vec4 light;     // offset 64, 16 bytes: xy = light position, z = intensity, w = time
};
static_assert(sizeof(CameraUBO) == 80, "CameraUBO must be 80 bytes (mat4 viewProj + vec4 light)");
static_assert(offsetof(CameraUBO, light) == 64, "CameraUBO::light must be at offset 64");

// Per-sprite push constants: model matrix = T * Rz * S (vertex stage), state tint
// colour and bindless texture index (fragment stage). 64 + 16 + 4 bytes padded to
// 96 bytes so the block stays a 16-byte multiple and below the guaranteed 128-byte
// minimum. Offsets match the GLSL `layout(push_constant)` block in both shaders.
struct alignas(16) PushConstants {
    Mat4 model;             // offset 0,  64 bytes
    Vec4 tint;              // offset 64, 16 bytes
    int32_t textureIndex;   // offset 80,  4 bytes -> index into textures[]
    int32_t padding[3];     // offset 84, 12 bytes -> total 96 bytes
};

static_assert(sizeof(PushConstants) == 96,
              "Push constant block must be 64 + 16 + 4 (+12 padding) = 96 bytes");
static_assert(alignof(PushConstants) == 16, "Push constant block must stay 16-byte aligned");
static_assert(offsetof(PushConstants, tint) == 64, "tint must be at offset 64");
static_assert(offsetof(PushConstants, textureIndex) == 80, "textureIndex must be at offset 80");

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
    }
    return {1.0f, 1.0f, 1.0f, 1.0f};
}

Vec4 entityTint(const Entity& entity) {
    return entity.kind == EntityKind::Enemy
        ? enemyStateTint(entity.state)
        : Vec4{1.0f, 1.0f, 1.0f, 1.0f};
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

Entity makePlayerEntity() {
    Entity entity;
    entity.kind = EntityKind::Player;
    entity.pos = {0.0f, 0.0f};
    entity.baseScale = kPlayerScale;
    entity.scale = kPlayerScale;
    return entity;
}

Entity makeEnemyEntity(Vec2 home, float baseScale, float rot, float rotSpeed,
                       float patrolRange, float patrolSpeed, float chaseSpeed,
                       float idleDuration) {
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
    explicit VulkanApp(int maxFrames) : maxFrames_(maxFrames) {}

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
                                   "Vulkan Sprite - AMD RX 7600", nullptr, nullptr);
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
        createSwapchain();
        createImageViews();
        createRenderPass();
        createDescriptorSetLayout();
        createGraphicsPipeline();
        createBackgroundPipeline();  // ray-traced floor, depends on renderPass_ + layout
        createParticlePipeline();    // depends on renderPass_ + descriptorSetLayout_
        createComputePipeline();     // depends on descriptorSetLayout_
        createFramebuffers();
        createCommandPool();
        createRayTracingAccelerationStructures();  // BLAS + 2 TLAS slots (uses commandPool_)
        createTextureSampler();
        createTextures();
        createVertexBuffer();
        createIndexBuffer();
        createUniformBuffers();
        createParticleBuffer();    // SSBO must exist before createDescriptorSets()
        createDescriptorPool();
        createDescriptorSets();
        createTimestampQueryPool();
        createCommandBuffers();
        createSyncObjects();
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
                             "         MSYS2: set VK_LAYER_PATH=%MSYS2_ROOT%\\ucrt64\\bin\n"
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

    // Step 3: enumerate devices, print details, choose the RX 7600.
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

            int score = 100;
            if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                score += 100;
            }
            if (std::string(properties.deviceName).find("RX 7600") != std::string::npos) {
                score += 1000;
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
        VkPhysicalDeviceAccelerationStructureFeaturesKHR supportedAs{};
        supportedAs.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
        VkPhysicalDeviceRayQueryFeaturesKHR supportedRq{};
        supportedRq.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
        supportedRq.pNext = &supportedAs;
        VkPhysicalDeviceRayTracingPipelineFeaturesKHR supportedRtp{};
        supportedRtp.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR;
        supportedRtp.pNext = &supportedRq;
        VkPhysicalDeviceVulkan12Features supported12{};
        supported12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        supported12.pNext = &supportedRtp;
        VkPhysicalDeviceFeatures2 supported2{};
        supported2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        supported2.pNext = &supported12;
        vkGetPhysicalDeviceFeatures2(physicalDevice_, &supported2);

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
                  << " (not required: inline ray query path)\n";

        if (!rtExtensions || !supportedAs.accelerationStructure || !supportedRq.rayQuery ||
            !supported12.bufferDeviceAddress) {
            throw std::runtime_error(
                "Device does not support VK_KHR_ray_query + VK_KHR_acceleration_structure "
                "requirements");
        }

        VkPhysicalDeviceAccelerationStructureFeaturesKHR enabledAs{};
        enabledAs.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
        enabledAs.accelerationStructure = VK_TRUE;

        VkPhysicalDeviceRayQueryFeaturesKHR enabledRq{};
        enabledRq.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
        enabledRq.rayQuery = VK_TRUE;
        enabledRq.pNext = &enabledAs;

        VkPhysicalDeviceVulkan12Features enabled12{};
        enabled12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        enabled12.descriptorIndexing = VK_TRUE;
        enabled12.runtimeDescriptorArray = VK_TRUE;
        enabled12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
        enabled12.descriptorBindingPartiallyBound = VK_TRUE;
        enabled12.bufferDeviceAddress = VK_TRUE;
        enabled12.pNext = &enabledRq;

        VkPhysicalDeviceFeatures2 enabledFeatures{};
        enabledFeatures.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        enabledFeatures.pNext = &enabled12;

        const char* deviceExtensions[] = {
            VK_KHR_SWAPCHAIN_EXTENSION_NAME,
            VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
            VK_KHR_RAY_QUERY_EXTENSION_NAME,
            VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME,
            VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME,
        };

        VkDeviceCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        createInfo.pNext = &enabledFeatures;
        createInfo.queueCreateInfoCount =
            static_cast<uint32_t>(queueCreateInfos.size());
        createInfo.pQueueCreateInfos = queueCreateInfos.data();
        createInfo.pEnabledFeatures = nullptr;  // features are passed via enabledFeatures
        createInfo.enabledExtensionCount =
            static_cast<uint32_t>(std::size(deviceExtensions));
        createInfo.ppEnabledExtensionNames = deviceExtensions;

        check(vkCreateDevice(physicalDevice_, &createInfo, nullptr, &device_),
              "vkCreateDevice");

        vkGetDeviceQueue(device_, *queueFamilies_.graphics, 0, &graphicsQueue_);
        vkGetDeviceQueue(device_, *queueFamilies_.present, 0, &presentQueue_);

        std::cout << "VkDevice created with VK_KHR_swapchain + descriptor indexing "
                     "(bindless textures) + VK_KHR_acceleration_structure + "
                     "VK_KHR_ray_query + VK_KHR_buffer_device_address; queues retrieved.\n";

        loadRayTracingFunctions();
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

    static VkPresentModeKHR chooseSwapPresentMode(
        const std::vector<VkPresentModeKHR>& presentModes) {
        for (VkPresentModeKHR mode : presentModes) {
            if (mode == VK_PRESENT_MODE_FIFO_KHR) {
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
    void createRenderPass() {
        VkAttachmentDescription colorAttachment{};
        colorAttachment.format = swapchainFormat_;
        colorAttachment.samples = VK_SAMPLE_COUNT_1_BIT;
        colorAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        colorAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        colorAttachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        colorAttachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        colorAttachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        colorAttachment.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

        VkAttachmentReference colorAttachmentRef{};
        colorAttachmentRef.attachment = 0;
        colorAttachmentRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &colorAttachmentRef;

        VkSubpassDependency dependency{};
        dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
        dependency.dstSubpass = 0;
        dependency.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependency.srcAccessMask = 0;
        dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

        VkRenderPassCreateInfo renderPassInfo{};
        renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        renderPassInfo.attachmentCount = 1;
        renderPassInfo.pAttachments = &colorAttachment;
        renderPassInfo.subpassCount = 1;
        renderPassInfo.pSubpasses = &subpass;
        renderPassInfo.dependencyCount = 1;
        renderPassInfo.pDependencies = &dependency;

        check(vkCreateRenderPass(device_, &renderPassInfo, nullptr, &renderPass_),
              "vkCreateRenderPass");
        std::cout << "Render pass created (clear -> present).\n";
    }

    // Descriptor set layout shared by the graphics, background, particle, compute
    // and ray query shaders:
    //   binding 0 = camera UBO + orbiting light (vertex + fragment shaders)
    //   binding 1 = bindless combined image sampler array with kMaxTextures slots
    //               (fragment shader, runtime-sized sampler2D[], PARTIALLY_BOUND_BIT)
    //   binding 2 = particle storage buffer (compute shader writes, particle vertex
    //               shader reads; 16384 particles x 32 bytes)
    //   binding 3 = top-level acceleration structure for VK_KHR_ray_query (sprite.frag,
    //               background.frag; one TLAS per frame in flight)
    void createDescriptorSetLayout() {
        VkDescriptorSetLayoutBinding uboBinding{};
        uboBinding.binding = 0;
        uboBinding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        uboBinding.descriptorCount = 1;
        uboBinding.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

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
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT;

        VkDescriptorSetLayoutBinding tlasBinding{};
        tlasBinding.binding = 3;
        tlasBinding.descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
        tlasBinding.descriptorCount = 1;
        tlasBinding.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

        const VkDescriptorSetLayoutBinding bindings[] = {
            uboBinding, textureBinding, particleBinding, tlasBinding,
        };
        const VkDescriptorBindingFlags bindingFlags[] = {
            0,
            VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT,
            0,
            0,
        };
        VkDescriptorSetLayoutBindingFlagsCreateInfo bindingFlagsInfo{};
        bindingFlagsInfo.sType =
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
        bindingFlagsInfo.bindingCount = 4;
        bindingFlagsInfo.pBindingFlags = bindingFlags;

        VkDescriptorSetLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        layoutInfo.pNext = &bindingFlagsInfo;
        layoutInfo.bindingCount = 4;
        layoutInfo.pBindings = bindings;

        check(vkCreateDescriptorSetLayout(device_, &layoutInfo, nullptr,
                                          &descriptorSetLayout_),
              "vkCreateDescriptorSetLayout");
        std::cout << "Descriptor set layout created (0: camera UBO + light "
                     "(vertex+fragment), 1: bindless sampler2D["
                  << kMaxTextures
                  << "] runtime array (PARTIALLY_BOUND_BIT), 2: particle SSBO "
                     "(vertex+compute), 3: TLAS acceleration structure (fragment)).\n";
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

        // 96-byte push constants per sprite: model (vertex) + tint + textureIndex (fragment).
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

        VkGraphicsPipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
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
        pipelineInfo.renderPass = renderPass_;
        pipelineInfo.subpass = 0;
        pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;

        check(vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &pipelineInfo,
                                        nullptr, &graphicsPipeline_),
              "vkCreateGraphicsPipelines");

        vkDestroyShaderModule(device_, fragModule, nullptr);
        vkDestroyShaderModule(device_, vertModule, nullptr);

        std::cout << "Graphics pipeline created (push constants: 96-byte model + tint + textureIndex).\n";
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

        VkGraphicsPipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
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
        pipelineInfo.renderPass = renderPass_;
        pipelineInfo.subpass = 0;
        pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;

        check(vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &pipelineInfo,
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

    // Step 5 (compute particles): graphics pipeline used to draw every particle as
    // an instanced quad. No vertex buffer: particle.vert builds the 4 triangle-strip
    // corners from gl_VertexIndex and reads the particle SSBO (binding 2) with
    // gl_InstanceIndex. Additive blending makes the particles glow over the sprites.
    void createParticlePipeline() {
        const std::filesystem::path vertPath = findAsset("shaders/particle.vert.spv");
        const std::filesystem::path fragPath = findAsset("shaders/particle.frag.spv");
        std::cout << "Loading particle shaders:\n  " << vertPath.string() << "\n  "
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

        // No vertex bindings / attributes: positions come from the particle SSBO.
        VkPipelineVertexInputStateCreateInfo vertexInput{};
        vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        vertexInput.vertexBindingDescriptionCount = 0;
        vertexInput.vertexAttributeDescriptionCount = 0;

        VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
        inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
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

        // Same descriptor set layout as the sprite pipeline (camera UBO + SSBO),
        // but no push constants are needed for particles.
        VkPipelineLayoutCreateInfo layoutInfo{};
        layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &descriptorSetLayout_;
        check(vkCreatePipelineLayout(device_, &layoutInfo, nullptr,
                                     &particlePipelineLayout_),
              "vkCreatePipelineLayout");

        VkGraphicsPipelineCreateInfo pipelineInfo{};
        pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pipelineInfo.stageCount = 2;
        pipelineInfo.pStages = shaderStages;
        pipelineInfo.pVertexInputState = &vertexInput;
        pipelineInfo.pInputAssemblyState = &inputAssembly;
        pipelineInfo.pViewportState = &viewportState;
        pipelineInfo.pRasterizationState = &rasterizer;
        pipelineInfo.pMultisampleState = &multisampling;
        pipelineInfo.pColorBlendState = &colorBlending;
        pipelineInfo.pDynamicState = &dynamicState;
        pipelineInfo.layout = particlePipelineLayout_;
        pipelineInfo.renderPass = renderPass_;
        pipelineInfo.subpass = 0;
        pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;

        check(vkCreateGraphicsPipelines(device_, VK_NULL_HANDLE, 1, &pipelineInfo,
                                        nullptr, &particlePipeline_),
              "vkCreateGraphicsPipelines");

        vkDestroyShaderModule(device_, fragModule, nullptr);
        vkDestroyShaderModule(device_, vertModule, nullptr);

        std::cout << "Particle graphics pipeline created (TRIANGLE_STRIP quad, "
                     "instanced draw, additive blend).\n";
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
        check(vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipelineInfo,
                                       nullptr, &computePipeline_),
              "vkCreateComputePipelines");

        vkDestroyShaderModule(device_, compModule, nullptr);
        std::cout << "Compute pipeline created (particle.comp: " << kParticleWorkgroupSize
                  << " invocations/workgroup, " << kParticleWorkgroups
                  << " workgroups/frame, " << sizeof(ComputePushConstants)
                  << "-byte push constants, same graphics+compute queue family).\n";
    }

    // Step 7 (continued): one framebuffer per swapchain image.
    void createFramebuffers() {
        swapchainFramebuffers_.resize(swapchainImageViews_.size());
        for (size_t i = 0; i < swapchainImageViews_.size(); ++i) {
            const VkImageView attachments[] = {swapchainImageViews_[i]};

            VkFramebufferCreateInfo framebufferInfo{};
            framebufferInfo.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
            framebufferInfo.renderPass = renderPass_;
            framebufferInfo.attachmentCount = 1;
            framebufferInfo.pAttachments = attachments;
            framebufferInfo.width = swapchainExtent_.width;
            framebufferInfo.height = swapchainExtent_.height;
            framebufferInfo.layers = 1;

            check(vkCreateFramebuffer(device_, &framebufferInfo, nullptr,
                                      &swapchainFramebuffers_[i]),
                  "vkCreateFramebuffer");
        }
        std::cout << "Created " << swapchainFramebuffers_.size() << " framebuffers.\n";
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

        VkMemoryAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocInfo.allocationSize = memoryRequirements.size;
        allocInfo.memoryTypeIndex =
            findMemoryType(memoryRequirements.memoryTypeBits, properties);

        check(vkAllocateMemory(device_, &allocInfo, nullptr, &memory),
              "vkAllocateMemory");
        check(vkBindBufferMemory(device_, buffer, memory, 0), "vkBindBufferMemory");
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

        vkCmdPipelineBarrier(commandBuffer, sourceStage, destinationStage, 0, 0,
                             nullptr, 0, nullptr, 1, &barrier);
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
        const VkDeviceSize size = sizeof(Particle) * kParticleCount;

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

        std::vector<Particle> initial(kParticleCount);
        uint32_t plasmaCount = 0;
        uint32_t emberCount = 0;
        for (uint32_t i = 0; i < kParticleCount; ++i) {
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
        std::cout << "Particle SSBO created: " << kParticleCount << " particles x "
                  << sizeof(Particle) << " bytes = " << size << " bytes (" << plasmaCount
                  << " plasma + " << emberCount << " embers), memory = HOST_VISIBLE | "
                  << "HOST_COHERENT" << (deviceLocal ? " | DEVICE_LOCAL" : " (fallback: no DEVICE_LOCAL type)")
                  << "; initial upload " << size << " bytes via vkMapMemory.\n";
    }

    // GPU timestamps for the compute dispatch: 2 timestamps per frame in flight
    // (written at the start and at the end of the compute shader stage).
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
        poolInfo.queryCount = static_cast<uint32_t>(kMaxFramesInFlight) * 2;
        check(vkCreateQueryPool(device_, &poolInfo, nullptr, &timestampQueryPool_),
              "vkCreateQueryPool");
        std::cout << "Timestamp query pool created (" << kMaxFramesInFlight * 2
                  << " queries, " << validBits << " valid bits, timestampPeriod = "
                  << timestampPeriodNs_ << " ns/tick).\n";
    }

    // Reads the two timestamps written around the compute dispatch of the frame that
    // previously used `slot` (its fence has just been waited on) and logs the time.
    void collectParticleTiming(uint32_t slot) {
        if (slotFrameNumber_[slot] == 0) {
            return;
        }
        if (timestampQueryPool_ == VK_NULL_HANDLE) {
            slotFrameNumber_[slot] = 0;
            return;
        }

        uint64_t timestamps[2] = {0, 0};
        const VkResult result = vkGetQueryPoolResults(
            device_, timestampQueryPool_, slot * 2, 2, sizeof(timestamps), timestamps,
            sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
        if (result == VK_SUCCESS) {
            const double ms = static_cast<double>(timestamps[1] - timestamps[0]) *
                              timestampPeriodNs_ / 1'000'000.0;
            if (dispatchSamples_ == 0) {
                dispatchMsMin_ = ms;
                dispatchMsMax_ = ms;
            } else {
                dispatchMsMin_ = std::min(dispatchMsMin_, ms);
                dispatchMsMax_ = std::max(dispatchMsMax_, ms);
            }
            dispatchMsSum_ += ms;
            ++dispatchSamples_;

            std::cout << "[Particles] frame " << slotFrameNumber_[slot] << ": "
                      << kParticleCount << " particles, " << kParticleWorkgroups << "x"
                      << kParticleWorkgroupSize << " workgroups, compute dispatch = "
                      << std::fixed << std::setprecision(3) << ms << " ms (GPU)"
                      << std::defaultfloat << std::setprecision(6) << "\n";
        }
        slotFrameNumber_[slot] = 0;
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
        const VkDeviceSize instanceBytes =
            sizeof(VkAccelerationStructureInstanceKHR) * kRtEntityInstanceCount;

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
                          &tlasBuild, &kRtEntityInstanceCount, &tlasSizes);
        tlasSize_ = tlasSizes.accelerationStructureSize;
        tlasScratchSize_ = tlasSizes.buildScratchSize;
        tlasScratchAllocationSize_ = tlasScratchSize_ + rtScratchAlignment_;

        for (TlasSlot& slot : tlasSlots_) {
            createAddressableBuffer(
                instanceBytes,
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                hostFlags, slot.instancesBuffer, slot.instancesMemory);
            check(vkMapMemory(device_, slot.instancesMemory, 0, instanceBytes, 0,
                              &slot.instancesMapped),
                  "vkMapMemory");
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
                  << "  BLAS: unit thin box (sprite quad extruded, " << kRtBoxPrimitiveCount
                  << " triangles, " << kRtBoxVertices.size() << " vertices), " << blasSize_
                  << " bytes, scratch " << blasSizes.buildScratchSize
                  << " bytes, deviceAddress = 0x" << std::hex << blasAddress_ << std::dec
                  << "\n"
                  << "  TLAS: " << kMaxFramesInFlight
                  << " slots (1 per frame in flight), " << kRtEntityInstanceCount
                  << " instances each, " << tlasSize_ << " bytes each, scratch "
                  << tlasScratchSize_ << " bytes each, rebuilt every frame\n"
                  << "  scratch offset alignment = " << rtScratchAlignment_ << " bytes\n";
        std::cout << "[RT] active mode: VK_KHR_ray_query (inline ray query in fragment "
                     "shaders, 1 ray/pixel, no ray tracing pipeline):\n"
                     "     sprite.frag     -> per-pixel shadow ray + 2D direct lighting "
                     "toward the orbiting light\n"
                     "     background.frag -> per-pixel shadow ray on the floor (6 sprite "
                     "boxes in the TLAS)\n";
    }

    // Step 6: rewrite the 6 TLAS instance descriptors for this frame slot from
    // the current entity transforms (called after the slot's fence was waited on).
    void updateTlasInstances(uint32_t frameIndex) {
        auto* instances = static_cast<VkAccelerationStructureInstanceKHR*>(
            tlasSlots_[frameIndex].instancesMapped);
        for (uint32_t i = 0; i < kRtEntityInstanceCount; ++i) {
            const Mat4 model = entityModelMatrix(entities_[i]);

            VkAccelerationStructureInstanceKHR instance{};
            // VkTransformMatrixKHR is row-major 3x4; Mat4 is column-major.
            for (uint32_t row = 0; row < 3; ++row) {
                for (uint32_t col = 0; col < 4; ++col) {
                    instance.transform.matrix[row][col] = model.m[col][row];
                }
            }
            // Thin slab around z = 0: keep the quad footprint/rotation/scale from
            // the model matrix, fix the Z scale to the constant world thickness.
            instance.transform.matrix[2][0] = 0.0f;
            instance.transform.matrix[2][1] = 0.0f;
            instance.transform.matrix[2][2] = kRtBoxThickness;
            instance.transform.matrix[2][3] = 0.0f;
            instance.instanceCustomIndex = i;
            instance.mask = 0xFF;
            instance.instanceShaderBindingTableRecordOffset = 0;
            instance.flags = VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR;
            instance.accelerationStructureReference = blasAddress_;
            instances[i] = instance;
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
                  << " bytes (camera viewProj + orbiting light, 1 update/frame).\n";
    }

    void createDescriptorPool() {
        // Every frame-in-flight set owns all kMaxTextures sampled-image slots.
        const uint32_t sampledSlots =
            static_cast<uint32_t>(kMaxFramesInFlight) * kMaxTextures;
        const VkDescriptorPoolSize poolSizes[] = {
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, static_cast<uint32_t>(kMaxFramesInFlight)},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, sampledSlots},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, static_cast<uint32_t>(kMaxFramesInFlight)},
            {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR,
             static_cast<uint32_t>(kMaxFramesInFlight)},
        };

        VkDescriptorPoolCreateInfo poolInfo{};
        poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        poolInfo.poolSizeCount = static_cast<uint32_t>(std::size(poolSizes));
        poolInfo.pPoolSizes = poolSizes;
        poolInfo.maxSets = kMaxFramesInFlight;

        check(vkCreateDescriptorPool(device_, &poolInfo, nullptr, &descriptorPool_),
              "vkCreateDescriptorPool");
        std::cout << "Descriptor pool created (" << kMaxFramesInFlight << " sets, "
                  << sampledSlots << " sampled-image slots, " << kMaxFramesInFlight
                  << " storage-buffer slots, " << kMaxFramesInFlight
                  << " acceleration-structure slots).\n";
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
        particleInfo.range = sizeof(Particle) * kParticleCount;

        for (int i = 0; i < kMaxFramesInFlight; ++i) {
            VkDescriptorBufferInfo bufferInfo{};
            bufferInfo.buffer = uniformBuffers_[i];
            bufferInfo.offset = 0;
            bufferInfo.range = sizeof(CameraUBO);

            // Binding 3: this frame slot's TLAS (written by vkCmdBuildAccelerationStructuresKHR
            // in the same command buffer, read by the fragment shaders' ray queries).
            VkWriteDescriptorSetAccelerationStructureKHR tlasInfo{};
            tlasInfo.sType =
                VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
            tlasInfo.accelerationStructureCount = 1;
            tlasInfo.pAccelerationStructures = &tlasSlots_[i].tlas;

            VkWriteDescriptorSet writes[4]{};

            writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[0].dstSet = descriptorSets_[i];
            writes[0].dstBinding = 0;
            writes[0].dstArrayElement = 0;
            writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            writes[0].descriptorCount = 1;
            writes[0].pBufferInfo = &bufferInfo;

            writes[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[1].dstSet = descriptorSets_[i];
            writes[1].dstBinding = 1;
            writes[1].dstArrayElement = 0;  // start at textures[0]
            writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[1].descriptorCount = static_cast<uint32_t>(imageInfos.size());
            writes[1].pImageInfo = imageInfos.data();

            writes[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[2].dstSet = descriptorSets_[i];
            writes[2].dstBinding = 2;
            writes[2].dstArrayElement = 0;
            writes[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[2].descriptorCount = 1;
            writes[2].pBufferInfo = &particleInfo;

            writes[3].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[3].pNext = &tlasInfo;
            writes[3].dstSet = descriptorSets_[i];
            writes[3].dstBinding = 3;
            writes[3].dstArrayElement = 0;
            writes[3].descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
            writes[3].descriptorCount = 1;

            vkUpdateDescriptorSets(device_, 4, writes, 0, nullptr);
        }
        std::cout << "Descriptor sets written (UBO + " << textures_.size() << "/"
                  << kMaxTextures << " bindless texture slots + particle SSBO ("
                  << particleInfo.range << " bytes) + TLAS per set, "
                  << (kMaxTextures - textures_.size()) << " texture slots left unbound).\n";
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
        std::cout << "Allocated " << commandBuffers_.size() << " command buffers.\n";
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

        createRenderFinishedSemaphores();
        std::cout << "Synchronization objects created (" << kMaxFramesInFlight
                  << " frames in flight, " << renderFinishedSemaphores_.size()
                  << " swapchain images).\n";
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
            player.pos.x += dirX * kPlayerSpeed * dt;
            player.pos.y += dirY * kPlayerSpeed * dt;
        }

        const ViewBounds bounds = viewBounds();
        keepInsideView(player, bounds, false, false);

        const AABB playerBox = makeAABB(player.pos, player.baseScale);

        for (size_t i = 1; i < entities_.size(); ++i) {
            Entity& entity = entities_[i];

            if (entity.kind == EntityKind::Enemy) {
                const EnemyState previous = entity.state;
                updateEnemy(entity, player.pos, bounds, dt);

                if (entity.state != previous) {
                    std::cout << "[FSM] enemy[" << i << "]: "
                              << enemyStateName(previous) << " -> "
                              << enemyStateName(entity.state)
                              << " (dist=" << distance(entity.pos, player.pos) << ")\n";
                }

                // AABB collision between the player and this enemy. Log only when an
                // overlap starts, otherwise it would spam every frame while touching.
                const AABB enemyBox = makeAABB(entity.pos, entity.baseScale);
                if (overlaps(playerBox, enemyBox)) {
                    if (!entity.collidingWithPlayer) {
                        std::cout << "Hit: player-enemy[" << i << "]\n";
                        entity.collidingWithPlayer = true;
                    }
                } else {
                    entity.collidingWithPlayer = false;
                }
            } else {
                // Static object: only spins in place.
                entity.rot += entity.rotSpeed * dt;
                keepInsideView(entity, bounds, true, false);
            }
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
        std::memcpy(uniformBuffersMapped_[frameIndex], &ubo, sizeof(ubo));
    }

    // Per-sprite model matrix: translate * rotate around Z * scale.
    static Mat4 entityModelMatrix(const Entity& entity) {
        return multiply(
            multiply(translationMatrix(entity.pos.x, entity.pos.y, 0.0f),
                     rotationZMatrix(entity.rot)),
            scaleMatrix(entity.scale));
    }

    // ---------------------------------------------------------------- recording + drawing

    void recordCommandBuffer(VkCommandBuffer commandBuffer, uint32_t imageIndex,
                             uint32_t frameIndex) {
        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;

        check(vkBeginCommandBuffer(commandBuffer, &beginInfo),
              "vkBeginCommandBuffer");

        // ---- Compute pass: simulate every particle in the SSBO -------------------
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

        // WAR barrier: the previous frame's particle vertex shader must finish
        // reading the SSBO before this frame's compute shader overwrites it.
        VkMemoryBarrier particleWarBarrier{};
        particleWarBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        particleWarBarrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        particleWarBarrier.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                             &particleWarBarrier, 0, nullptr, 0, nullptr);

        // GPU timestamps around the dispatch (read back two frames later, once the
        // fence of this frame slot has been signaled).
        if (timestampQueryPool_ != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(commandBuffer, timestampQueryPool_, frameIndex * 2, 2);
            vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                timestampQueryPool_, frameIndex * 2);
        }

        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, computePipeline_);
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                computePipelineLayout_, 0, 1,
                                &descriptorSets_[frameIndex], 0, nullptr);
        vkCmdPushConstants(commandBuffer, computePipelineLayout_,
                           VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(computePush), &computePush);
        vkCmdDispatch(commandBuffer, kParticleWorkgroups, 1, 1);

        if (timestampQueryPool_ != VK_NULL_HANDLE) {
            vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                timestampQueryPool_, frameIndex * 2 + 1);
        }

        // RAW barrier: compute shader SSBO writes -> particle vertex shader SSBO reads.
        VkMemoryBarrier particleBarrier{};
        particleBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        particleBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        particleBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, 0, 1,
                             &particleBarrier, 0, nullptr, 0, nullptr);

        // ---- Ray tracing (step 6): rebuild this frame slot's TLAS -----------------
        // The slot's previous frame already retired (fence waited in render()), so
        // its mapped instance buffer and TLAS/scratch memory can be reused. The 6
        // entity transforms come straight from the current game state; the TLAS is
        // rebuilt compactly (6 instances) every frame.
        updateTlasInstances(frameIndex);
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

        VkAccelerationStructureBuildGeometryInfoKHR tlasBuild{};
        tlasBuild.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
        tlasBuild.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        tlasBuild.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
        tlasBuild.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        tlasBuild.geometryCount = 1;
        tlasBuild.pGeometries = &tlasGeometry;
        tlasBuild.dstAccelerationStructure = tlasSlot.tlas;
        tlasBuild.scratchData.deviceAddress = tlasSlot.scratchAddress;

        VkAccelerationStructureBuildRangeInfoKHR tlasRange{};
        tlasRange.primitiveCount = kRtEntityInstanceCount;
        const VkAccelerationStructureBuildRangeInfoKHR* tlasRanges[] = {&tlasRange};
        rt_.cmdBuildAccelerationStructures(commandBuffer, 1, &tlasBuild, tlasRanges);

        // Make the freshly built TLAS visible to the fragment shader ray queries.
        VkMemoryBarrier tlasBarrier{};
        tlasBarrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        tlasBarrier.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        tlasBarrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        vkCmdPipelineBarrier(commandBuffer,
                             VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1,
                             &tlasBarrier, 0, nullptr, 0, nullptr);

        VkRenderPassBeginInfo renderPassInfo{};
        renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        renderPassInfo.renderPass = renderPass_;
        renderPassInfo.framebuffer = swapchainFramebuffers_[imageIndex];
        renderPassInfo.renderArea.offset = {0, 0};
        renderPassInfo.renderArea.extent = swapchainExtent_;

        VkClearValue clearColor{};
        clearColor.color = {{0.03f, 0.03f, 0.05f, 1.0f}};
        renderPassInfo.clearValueCount = 1;
        renderPassInfo.pClearValues = &clearColor;

        vkCmdBeginRenderPass(commandBuffer, &renderPassInfo,
                             VK_SUBPASS_CONTENTS_INLINE);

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

        // Ray-traced floor: one full-screen triangle, 1 shadow ray / pixel toward
        // the orbiting light (background.frag, set 0 binding 3 = this slot's TLAS).
        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          backgroundPipeline_);
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                backgroundPipelineLayout_, 0, 1,
                                &descriptorSets_[frameIndex], 0, nullptr);
        vkCmdDraw(commandBuffer, 3, 1, 0, 0);

        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          graphicsPipeline_);

        const VkDeviceSize offsets[] = {0};
        vkCmdBindVertexBuffers(commandBuffer, 0, 1, &vertexBuffer_, offsets);
        vkCmdBindIndexBuffer(commandBuffer, indexBuffer_, 0, VK_INDEX_TYPE_UINT32);
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                pipelineLayout_, 0, 1, &descriptorSets_[frameIndex],
                                0, nullptr);

        // One draw per entity: push the 96-byte block (model + tint + textureIndex),
        // then draw the shared quad. The fragment shader samples textures[textureIndex].
        for (const Entity& entity : entities_) {
            PushConstants push{};
            push.model = entityModelMatrix(entity);
            push.tint = entityTint(entity);
            push.textureIndex = static_cast<int32_t>(entityTextureIndex(entity));
            vkCmdPushConstants(commandBuffer, pipelineLayout_,
                               VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(push), &push);
            vkCmdDrawIndexed(commandBuffer,
                             static_cast<uint32_t>(indices_.size()), 1, 0, 0, 0);
        }

        // Particles: one instanced draw = 4 quad vertices x 16384 instances.
        // particle.vert reads the particle SSBO (set 0, binding 2) with gl_InstanceIndex.
        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          particlePipeline_);
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                particlePipelineLayout_, 0, 1,
                                &descriptorSets_[frameIndex], 0, nullptr);
        vkCmdDraw(commandBuffer, 4, kParticleCount, 0, 0);
        vkCmdEndRenderPass(commandBuffer);

        check(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer");
    }

    // Step 9 + 10: acquire -> submit -> present with fences/semaphores.
    // Draws the current game state; it does not advance gameplay or read input.
    void render() {
        check(vkWaitForFences(device_, 1, &inFlightFences_[currentFrame_], VK_TRUE,
                              UINT64_MAX),
              "vkWaitForFences");

        // The frame that previously used this slot has finished on the GPU: read and
        // log the compute dispatch time it recorded (slot is now free for reuse).
        collectParticleTiming(currentFrame_);

        // The previous frame using this UBO slot has finished, so it is safe to overwrite it.
        // The camera (view * projection) is updated once per frame for all sprites.
        updateCameraUBO(currentFrame_);

        uint32_t imageIndex = 0;
        VkResult result = vkAcquireNextImageKHR(
            device_, swapchain_, UINT64_MAX, imageAvailableSemaphores_[currentFrame_],
            VK_NULL_HANDLE, &imageIndex);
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
        recordCommandBuffer(commandBuffers_[currentFrame_], imageIndex, currentFrame_);

        const VkSemaphore waitSemaphores[] = {
            imageAvailableSemaphores_[currentFrame_],
        };
        const VkPipelineStageFlags waitStages[] = {
            VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        };
        const VkSemaphore signalSemaphores[] = {
            renderFinishedSemaphores_[imageIndex],
        };

        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.waitSemaphoreCount = 1;
        submitInfo.pWaitSemaphores = waitSemaphores;
        submitInfo.pWaitDstStageMask = waitStages;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &commandBuffers_[currentFrame_];
        submitInfo.signalSemaphoreCount = 1;
        submitInfo.pSignalSemaphores = signalSemaphores;

        check(vkQueueSubmit(graphicsQueue_, 1, &submitInfo,
                            inFlightFences_[currentFrame_]),
              "vkQueueSubmit");

        const VkSwapchainKHR swapchains[] = {swapchain_};
        VkPresentInfoKHR presentInfo{};
        presentInfo.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        presentInfo.waitSemaphoreCount = 1;
        presentInfo.pWaitSemaphores = signalSemaphores;
        presentInfo.swapchainCount = 1;
        presentInfo.pSwapchains = swapchains;
        presentInfo.pImageIndices = &imageIndex;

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
        createRenderPass();
        createGraphicsPipeline();
        createBackgroundPipeline();  // ray-traced floor pipeline is tied to renderPass_
        createParticlePipeline();    // particle pipeline is tied to renderPass_
        createFramebuffers();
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
        std::cout << "  textures (bindless slots): [0] player.png=player, "
                     "[1] enemy_idle.png=Idle/Patrol, [2] enemy_chase.png=Chase/Attack, "
                     "[3] obstacle.png=object\n";
        std::cout << "  particles: " << kParticleCount << " particles in one SSBO "
                     "(set 0 binding 2), compute updates them every frame, one instanced "
                     "draw renders them.\n";
        std::cout << "  ray tracing: VK_KHR_ray_query inline in sprite.frag + "
                     "background.frag (1 ray/pixel), BLAS = unit thin box, TLAS = "
                  << kRtEntityInstanceCount
                  << " entity instances rebuilt every frame, orbiting light "
                     "(CameraUBO::light).\n";

        double previousTime = glfwGetTime();
        const double loopStart = previousTime;
        uint64_t renderedFrames = 0;

        while (glfwWindowShouldClose(window_) == GLFW_FALSE) {
            glfwPollEvents();

            const double now = glfwGetTime();
            const float dt = std::clamp(
                static_cast<float>(now - previousTime), 0.0f, kMaxDeltaTime);
            previousTime = now;

            // Simulation inputs for this frame's compute dispatch.
            lastDeltaTime_ = dt;
            simulationTime_ += dt;

            updateGame(dt);
            render();
            ++renderedFrames;

            if (maxFrames_ > 0 &&
                renderedFrames >= static_cast<uint64_t>(maxFrames_)) {
                std::cout << "Rendered " << renderedFrames
                          << " frame(s); exiting.\n";
                break;
            }
        }
        check(vkDeviceWaitIdle(device_), "vkDeviceWaitIdle");

        // All GPU work is idle now: read back the last in-flight timestamp pairs.
        for (uint32_t slot = 0; slot < static_cast<uint32_t>(kMaxFramesInFlight); ++slot) {
            collectParticleTiming(slot);
        }
        const double elapsed = glfwGetTime() - loopStart;
        if (renderedFrames > 0 && elapsed > 0.0) {
            std::cout << "Particle summary: " << kParticleCount << " particles, "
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
    }

    // ---------------------------------------------------------------- cleanup
    void cleanupSwapchain() {
        if (device_ == VK_NULL_HANDLE) {
            return;
        }

        for (VkFramebuffer framebuffer : swapchainFramebuffers_) {
            vkDestroyFramebuffer(device_, framebuffer, nullptr);
        }
        swapchainFramebuffers_.clear();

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
        if (backgroundPipeline_ != VK_NULL_HANDLE) {
            vkDestroyPipeline(device_, backgroundPipeline_, nullptr);
            backgroundPipeline_ = VK_NULL_HANDLE;
        }
        if (backgroundPipelineLayout_ != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(device_, backgroundPipelineLayout_, nullptr);
            backgroundPipelineLayout_ = VK_NULL_HANDLE;
        }
        if (renderPass_ != VK_NULL_HANDLE) {
            vkDestroyRenderPass(device_, renderPass_, nullptr);
            renderPass_ = VK_NULL_HANDLE;
        }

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
        if (device_ != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device_);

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

            // Ray tracing (step 6): TLAS slots first, then BLAS + build inputs.
            for (TlasSlot& slot : tlasSlots_) {
                if (slot.instancesMapped != nullptr) {
                    vkUnmapMemory(device_, slot.instancesMemory);
                    slot.instancesMapped = nullptr;
                }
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
            if (descriptorSetLayout_ != VK_NULL_HANDLE) {
                vkDestroyDescriptorSetLayout(device_, descriptorSetLayout_, nullptr);
                descriptorSetLayout_ = VK_NULL_HANDLE;
            }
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

    // Ray tracing (step 6): VK_KHR_ray_query. BLAS = unit thin box (12 triangles),
    // one TLAS slot per frame in flight (6 entity instances, rebuilt every frame).
    struct TlasSlot {
        VkBuffer instancesBuffer = VK_NULL_HANDLE;
        VkDeviceMemory instancesMemory = VK_NULL_HANDLE;
        void* instancesMapped = nullptr;
        VkDeviceAddress instancesAddress = 0;
        VkBuffer tlasBuffer = VK_NULL_HANDLE;
        VkDeviceMemory tlasMemory = VK_NULL_HANDLE;
        VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
        VkBuffer scratchBuffer = VK_NULL_HANDLE;
        VkDeviceMemory scratchMemory = VK_NULL_HANDLE;
        VkDeviceAddress scratchAddress = 0;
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

    // entities_[0] = player (WASD/arrows).
    // entities_[1..4] = FSM enemies (home, scale, rot, rotSpeed, patrolRange,
    //                   patrolSpeed, chaseSpeed, idleDuration).
    // entities_[5] = static spinning object.
    std::array<Entity, 6> entities_ = {{
        makePlayerEntity(),
        makeEnemyEntity({-1.15f, 0.50f}, 0.46f, 0.25f, 0.50f, 0.20f, 0.22f, 0.58f, 0.9f),
        makeEnemyEntity({1.10f, 0.52f}, 0.38f, -0.35f, -0.70f, 0.18f, 0.26f, 0.64f, 1.2f),
        makeEnemyEntity({-1.12f, -0.52f}, 0.52f, 0.55f, 0.35f, 0.20f, 0.20f, 0.56f, 1.5f),
        makeEnemyEntity({1.15f, -0.48f}, 0.34f, -0.20f, -0.55f, 0.20f, 0.28f, 0.66f, 1.8f),
        makeObjectEntity({0.0f, 0.68f}, 0.40f, 0.10f, 0.20f),
    }};

    int maxFrames_ = 0;
};

}  // namespace

int main(int argc, char** argv) {
    int maxFrames = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];
        if (argument == "--frames" && i + 1 < argc) {
            maxFrames = std::atoi(argv[++i]);
        } else if (argument == "--help" || argument == "-h") {
            std::cout << "Usage: vulkan_and_game [--frames N]\n"
                         "  --frames N   render N frames, then exit (0 = run until window closes)\n";
            return EXIT_SUCCESS;
        } else {
            std::cerr << "Unknown argument: " << argument << "\n";
            return EXIT_FAILURE;
        }
    }

    std::cout << "Vulkan sprite starting ("
              << (kEnableValidationLayers ? "debug build, validation requested"
                                          : "release build")
              << ", " << kWidth << "x" << kHeight << ")\n";

    try {
        VulkanApp app(maxFrames);
        app.run();
    } catch (const std::exception& error) {
        std::cerr << "FATAL: " << error.what() << "\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
