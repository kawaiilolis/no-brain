// Step 13a: minimal block sub-allocator for device-local buffer memory.
//
// Design (kept deliberately simple):
//   * One 256 MiB VkDeviceMemory block per device-local memory type that fits.
//     If 256 MiB fails (older GPU / small heap), retries at 128 MiB.
//   * Linear bump allocation inside each block; freed ranges are collected in a
//     free-list and reused before a new block is created.
//   * The caller keeps using VkBindBufferMemory(buffer, blockMem, offset) — the
//     SubAllocator never touches buffers, it only owns VkDeviceMemory blocks.
//   * destroy() frees every block and logs allocation stats + leak check.
//
// The allocator is intentionally header-only so main.cpp includes it without a
// new translation unit (keeps build.bat unchanged).

#pragma once

#include <vulkan/vulkan.h>

#include <cstdint>
#include <cstdio>
#include <iostream>
#include <iomanip>
#include <vector>

namespace step13 {

struct SuballocBlock {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize   size   = 0;    // total block bytes
    VkDeviceSize   offset = 0;    // next free byte (linear bump)
    uint32_t       memoryTypeIndex = 0;

    // Simple free-list: (offset, size) pairs returned by free().
    std::vector<std::pair<VkDeviceSize, VkDeviceSize>> freeRanges;
};

struct SubAllocation {
    VkDeviceMemory memory = VK_NULL_HANDLE;  // owning block
    VkDeviceSize   offset = 0;               // offset within the block
    uint32_t       blockIndex = 0;
};

class SubAllocator {
public:
    // Try to init with a 256 MiB block; on failure retry at 128 MiB.
    // Returns true when at least the block size has been decided (blocks are
    // created lazily on first allocate()).
    bool init(VkDevice device) {
        device_ = device;
        blockSize_ = 256ull * 1024 * 1024;  // 256 MiB
        blockSizeFallback_ = 128ull * 1024 * 1024;
        totalAllocated_ = 0;
        totalFreed_ = 0;
        allocationCount_ = 0;
        return true;
    }

    // Free every block and log stats. Must be called after all buffers bound
    // to these blocks have been destroyed (vkDestroyBuffer).
    void destroy() {
        const size_t blockCount = blocks_.size();
        for (auto& b : blocks_) {
            if (b.memory != VK_NULL_HANDLE) {
                vkFreeMemory(device_, b.memory, nullptr);
                b.memory = VK_NULL_HANDLE;
            }
        }
        blocks_.clear();

        std::cout << "[SubAlloc] destroy: " << blockCount << " block(s) freed, "
                  << allocationCount_ << " allocation(s), "
                  << "total allocated " << fmt_(totalAllocated_)
                  << ", individual frees " << fmt_(totalFreed_)
                  << " (remaining freed with blocks: " << fmt_(totalAllocated_ - totalFreed_) << ")";
        std::cout << "\n";
    }

    // Try to allocate `reqs.size` bytes with `reqs.alignment` alignment from a
    // device-local block. Returns false when no block can hold the request
    // (caller falls back to vkAllocateMemory).
    bool allocate(const VkMemoryRequirements& reqs, SubAllocation& out) {
        if (device_ == VK_NULL_HANDLE) return false;

        // Try existing blocks first (bump pointer or free-list).
        for (uint32_t i = 0; i < blocks_.size(); ++i) {
            SuballocBlock& b = blocks_[i];
            if (tryFit(b, reqs, out, i)) return true;
        }

        // Create a new block (try 256 MiB, then 128 MiB fallback).
        if (createBlock(reqs.memoryTypeBits, blockSize_) ||
            (blockSizeFallback_ > 0 && createBlock(reqs.memoryTypeBits, blockSizeFallback_))) {
            SuballocBlock& b = blocks_.back();
            return tryFit(b, reqs, out, static_cast<uint32_t>(blocks_.size() - 1));
        }

        return false;
    }

    // Return a range to the free-list (caller must have called vkDestroyBuffer).
    void free(VkDeviceSize offset, VkDeviceSize size, uint32_t blockIndex) {
        if (blockIndex >= blocks_.size()) return;
        blocks_[blockIndex].freeRanges.emplace_back(offset, size);
        totalFreed_ += size;
        ++freeCount_;
    }

    // ---- stats ----
    size_t      blockCount()       const { return blocks_.size(); }
    uint64_t    totalAllocated()   const { return totalAllocated_; }
    uint64_t    totalFreed()       const { return totalFreed_; }
    uint64_t    allocationCount()  const { return allocationCount_; }
    VkDeviceSize blockSize()        const { return blockSize_; }

private:
    VkDevice device_ = VK_NULL_HANDLE;
    VkDeviceSize blockSize_         = 0;
    VkDeviceSize blockSizeFallback_ = 0;

    std::vector<SuballocBlock> blocks_;

    uint64_t totalAllocated_  = 0;
    uint64_t totalFreed_      = 0;
    uint64_t allocationCount_ = 0;
    uint64_t freeCount_       = 0;

    // Try to place `reqs` inside block `b`; fills `out` on success.
    bool tryFit(SuballocBlock& b, const VkMemoryRequirements& reqs,
                SubAllocation& out, uint32_t blockIdx) {
        // 1) Try free-list (first-fit).
        for (size_t r = 0; r < b.freeRanges.size(); ++r) {
            auto& range = b.freeRanges[r];
            const VkDeviceSize aligned =
                (range.first + reqs.alignment - 1) & ~(reqs.alignment - 1);
            const VkDeviceSize pad = aligned - range.first;
            if (pad + reqs.size <= range.second) {
                out.memory     = b.memory;
                out.offset     = aligned;
                out.blockIndex = blockIdx;
                // Shrink or remove the range.
                const VkDeviceSize remainderStart = aligned + reqs.size;
                const VkDeviceSize remainderEnd   = range.first + range.second;
                if (remainderStart >= remainderEnd) {
                    b.freeRanges.erase(b.freeRanges.begin() + static_cast<long>(r));
                } else {
                    range.first  = remainderStart;
                    range.second = remainderEnd - remainderStart;
                }
                totalAllocated_ += reqs.size;
                ++allocationCount_;
                return true;
            }
        }

        // 2) Try linear bump.
        const VkDeviceSize aligned =
            (b.offset + reqs.alignment - 1) & ~(reqs.alignment - 1);
        if (aligned + reqs.size <= b.size) {
            out.memory     = b.memory;
            out.offset     = aligned;
            out.blockIndex = blockIdx;
            b.offset       = aligned + reqs.size;
            totalAllocated_ += reqs.size;
            ++allocationCount_;
            return true;
        }
        return false;
    }

    // Allocate a new device-local block. Returns true on success.
    bool createBlock(uint32_t memoryTypeBits, VkDeviceSize size) {
        // Find a DEVICE_LOCAL memory type that satisfies memoryTypeBits.
        VkPhysicalDeviceMemoryProperties memProps{};
        // We need the physical device; cache it on first call.
        if (physicalDevice_ == VK_NULL_HANDLE) return false;
        vkGetPhysicalDeviceMemoryProperties(physicalDevice_, &memProps);

        uint32_t typeIdx = UINT32_MAX;
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
            if ((memoryTypeBits & (1u << i)) &&
                (memProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                typeIdx = i;
                break;
            }
        }
        if (typeIdx == UINT32_MAX) return false;

        VkMemoryAllocateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        info.allocationSize  = size;
        info.memoryTypeIndex = typeIdx;

        VkDeviceMemory mem = VK_NULL_HANDLE;
        if (vkAllocateMemory(device_, &info, nullptr, &mem) != VK_SUCCESS) return false;

        SuballocBlock b;
        b.memory          = mem;
        b.size            = size;
        b.offset          = 0;
        b.memoryTypeIndex = typeIdx;
        blocks_.push_back(std::move(b));

        std::cout << "[SubAlloc] block " << (blocks_.size() - 1) << " created: "
                  << fmt_(size) << " device-local (type " << typeIdx << ")\n";
        return true;
    }

    static const char* fmt_(uint64_t bytes) {
        static thread_local char buf[32];
        if (bytes >= 1024ull * 1024) {
            snprintf(buf, sizeof(buf), "%.2f MB", bytes / (1024.0 * 1024.0));
        } else {
            snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes));
        }
        return buf;
    }

    // Set by init() via setPhysicalDevice().
    friend void setPhysicalDevice(SubAllocator& alloc, VkPhysicalDevice pd);

    VkPhysicalDevice physicalDevice_ = VK_NULL_HANDLE;
};

// Helper to inject the physical device (needed by createBlock to query memory types).
inline void setPhysicalDevice(SubAllocator& alloc, VkPhysicalDevice pd) {
    alloc.physicalDevice_ = pd;
}

}  // namespace step13
