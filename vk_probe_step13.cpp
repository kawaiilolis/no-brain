#include <vulkan/vulkan.h>
#include <iostream>
#include <vector>
#include <cstring>

int main() {
    VkApplicationInfo ai{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    ai.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &ai;
    VkInstance inst;
    if (vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) {
        std::cout << "instance fail\n";
        return 1;
    }
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    std::vector<VkPhysicalDevice> pds(n);
    vkEnumeratePhysicalDevices(inst, &n, pds.data());

    for (auto pd : pds) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(pd, &p);
        if (std::strstr(p.deviceName, "RX 7600") == nullptr) continue;

        std::cout << "Device: " << p.deviceName << "\n";

        // Memory budget
        VkPhysicalDeviceMemoryBudgetPropertiesEXT mb{};
        mb.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;

        VkPhysicalDeviceMemoryProperties2 mp2{};
        mp2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
        mp2.pNext = &mb;
        vkGetPhysicalDeviceMemoryProperties2(pd, &mp2);

        std::cout << "Memory heaps: " << mp2.memoryProperties.memoryHeapCount << "\n";
        for (uint32_t i = 0; i < mp2.memoryProperties.memoryHeapCount; ++i) {
            const auto& hp = mp2.memoryProperties.memoryHeaps[i];
            const auto& b = mb.heapBudget[i];
            const auto& u = mb.heapUsage[i];
            std::cout << "  Heap " << i << ": size=" << hp.size
                      << " flags=" << hp.flags
                      << " budget=" << b
                      << " usage=" << u
                      << " free=" << (b > u ? b - u : 0)
                      << " usage%=" << (b > 0 ? (double)u * 100.0 / b : 0.0) << "%\n";
        }

        // Descriptor buffer
        VkPhysicalDeviceDescriptorBufferPropertiesEXT db{};
        db.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &db;
        vkGetPhysicalDeviceProperties2(pd, &p2);

        VkPhysicalDeviceDescriptorBufferFeaturesEXT dbf{};
        dbf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT;
        VkPhysicalDeviceVulkan12Features v12f{};
        v12f.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f2.pNext = &v12f;
        v12f.pNext = &dbf;
        vkGetPhysicalDeviceFeatures2(pd, &f2);

        std::cout << "Descriptor buffer:\n";
        std::cout << "  descriptorBuffer=" << dbf.descriptorBuffer << "\n";
        std::cout << "  descriptorBufferCaptureReplay=" << dbf.descriptorBufferCaptureReplay << "\n";
        std::cout << "  bufferDeviceAddress (Vulkan 1.2)=" << v12f.bufferDeviceAddress << "\n";
        std::cout << "  combinedImageSamplerDescriptorSingleArray=" << db.combinedImageSamplerDescriptorSingleArray << "\n";
        std::cout << "  maxSamplerDescriptorBufferRange=" << db.maxSamplerDescriptorBufferRange << "\n";
        std::cout << "  maxResourceDescriptorBufferRange=" << db.maxResourceDescriptorBufferRange << "\n";
        std::cout << "  descriptorBufferOffsetAlignment=" << db.descriptorBufferOffsetAlignment << "\n";
    }
    vkDestroyInstance(inst, nullptr);
    return 0;
}