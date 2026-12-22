// Vulkan triangle on Windows (GLFW + validation layers).
//
// Covers the 10-step plan:
//   1. environment / vulkaninfo      -> see README.md
//   2. instance + instance layers    -> createInstance()
//   3. physical device selection     -> pickPhysicalDevice()
//   4. logical device + queue        -> createLogicalDevice()
//   5. GLFW window + surface         -> initWindow(), createSurface()
//   6. swapchain                     -> createSwapchain()
//   7. render pass + framebuffers    -> createRenderPass(), createFramebuffers()
//   8. shaders + pipeline            -> createGraphicsPipeline()
//   9. command buffers + draw loop   -> recordCommandBuffer(), drawFrame()
//  10. synchronization              -> createSyncObjects(), drawFrame()

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define GLFW_INCLUDE_VULKAN
#include <GLFW/glfw3.h>
#include <windows.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kWidth = 1280;
constexpr uint32_t kHeight = 720;
constexpr int kMaxFramesInFlight = 2;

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

std::filesystem::path findShader(const std::string& name) {
    const std::vector<std::filesystem::path> candidates = {
        executableDir() / "shaders" / name,
        std::filesystem::current_path() / "shaders" / name,
    };
    for (const auto& path : candidates) {
        if (std::filesystem::exists(path)) {
            return path;
        }
    }
    std::string message = "Shader not found: " + name + ". Looked in:";
    for (const auto& path : candidates) {
        message += "\n  " + path.string();
    }
    throw std::runtime_error(message);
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
                                   "Vulkan Triangle - AMD RX 7600", nullptr, nullptr);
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
        createGraphicsPipeline();
        createFramebuffers();
        createCommandPool();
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
        appInfo.pApplicationName = "Vulkan Triangle";
        appInfo.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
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

        VkPhysicalDeviceFeatures deviceFeatures{};

        const char* deviceExtensions[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};

        VkDeviceCreateInfo createInfo{};
        createInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        createInfo.queueCreateInfoCount =
            static_cast<uint32_t>(queueCreateInfos.size());
        createInfo.pQueueCreateInfos = queueCreateInfos.data();
        createInfo.pEnabledFeatures = &deviceFeatures;
        createInfo.enabledExtensionCount = 1;
        createInfo.ppEnabledExtensionNames = deviceExtensions;

        check(vkCreateDevice(physicalDevice_, &createInfo, nullptr, &device_),
              "vkCreateDevice");

        vkGetDeviceQueue(device_, *queueFamilies_.graphics, 0, &graphicsQueue_);
        vkGetDeviceQueue(device_, *queueFamilies_.present, 0, &presentQueue_);

        std::cout << "VkDevice created with VK_KHR_swapchain; queues retrieved.\n";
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

    // Step 8: GLSL -> SPIR-V shaders + graphics pipeline with dynamic viewport/scissor.
    void createGraphicsPipeline() {
        const std::filesystem::path vertPath = findShader("triangle.vert.spv");
        const std::filesystem::path fragPath = findShader("triangle.frag.spv");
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

        VkPipelineVertexInputStateCreateInfo vertexInput{};
        vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;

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

        VkPipelineColorBlendAttachmentState colorBlendAttachment{};
        colorBlendAttachment.blendEnable = VK_FALSE;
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

        VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
        pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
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

        std::cout << "Graphics pipeline created.\n";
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

    void recordCommandBuffer(VkCommandBuffer commandBuffer, uint32_t imageIndex) {
        VkCommandBufferBeginInfo beginInfo{};
        beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;

        check(vkBeginCommandBuffer(commandBuffer, &beginInfo),
              "vkBeginCommandBuffer");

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
        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          graphicsPipeline_);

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

        vkCmdDraw(commandBuffer, 3, 1, 0, 0);
        vkCmdEndRenderPass(commandBuffer);

        check(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer");
    }

    // Step 9 + 10: acquire -> submit -> present with fences/semaphores.
    void drawFrame() {
        check(vkWaitForFences(device_, 1, &inFlightFences_[currentFrame_], VK_TRUE,
                              UINT64_MAX),
              "vkWaitForFences");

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

        recordCommandBuffer(commandBuffers_[currentFrame_], imageIndex);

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
        createFramebuffers();
        createRenderFinishedSemaphores();

        std::cout << "Swapchain recreated for " << width << "x" << height << ".\n";
    }

    void mainLoop() {
        uint64_t renderedFrames = 0;
        while (glfwWindowShouldClose(window_) == GLFW_FALSE) {
            glfwPollEvents();
            drawFrame();
            ++renderedFrames;

            if (maxFrames_ > 0 &&
                renderedFrames >= static_cast<uint64_t>(maxFrames_)) {
                std::cout << "Rendered " << renderedFrames
                          << " frame(s); exiting.\n";
                break;
            }
        }
        check(vkDeviceWaitIdle(device_), "vkDeviceWaitIdle");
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
        }

        for (VkSemaphore semaphore : renderFinishedSemaphores_) {
            vkDestroySemaphore(device_, semaphore, nullptr);
        }
        renderFinishedSemaphores_.clear();

        for (VkSemaphore semaphore : imageAvailableSemaphores_) {
            vkDestroySemaphore(device_, semaphore, nullptr);
        }
        imageAvailableSemaphores_.clear();

        for (VkFence fence : inFlightFences_) {
            vkDestroyFence(device_, fence, nullptr);
        }
        inFlightFences_.clear();

        if (commandPool_ != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device_, commandPool_, nullptr);
            commandPool_ = VK_NULL_HANDLE;
        }

        cleanupSwapchain();

        if (device_ != VK_NULL_HANDLE) {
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
    VkPipelineLayout pipelineLayout_ = VK_NULL_HANDLE;
    VkPipeline graphicsPipeline_ = VK_NULL_HANDLE;
    std::vector<VkFramebuffer> swapchainFramebuffers_;

    VkCommandPool commandPool_ = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> commandBuffers_;

    std::vector<VkSemaphore> imageAvailableSemaphores_;
    std::vector<VkSemaphore> renderFinishedSemaphores_;
    std::vector<VkFence> inFlightFences_;
    uint32_t currentFrame_ = 0;
    bool framebufferResized_ = false;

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

    std::cout << "Vulkan triangle starting ("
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
