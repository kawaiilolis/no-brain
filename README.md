| `run.bat --frames 60 --no-vsync --entity-count 65536 --rt-decimation 2` | 0 validation, **234.3 FPS** |
| `run.bat --frames 60 --no-vsync --entity-count 65536 --rt-lod-threshold 100` | 0 validation, **239.6 FPS** |

### 7. Pipeline / Resource mới hoặc thay đổi (Step 12)

- **Push constants entity pipeline** (16 bytes): `rtEntityLod` (uint), `rtLodThreshold` (float), `rtDecimation` (uint), `frameIndex` (uint) — visible to task, mesh, frag.
- **`entity.mesh` output mới**: `fragScreenArea` (location 6, flat float) — screen-space area pixels².
- **`entity.frag` logic mới**: LOD decision (`useFullRT`), decimation grid check, dome+ambient fallback.
- **Log khởi động**: in `[RT] ... LOD: max full-RT decorative = 512, screen-area threshold = 0 (count-based), decimation = 1x1`.
- File sửa: `src/main.cpp`, `shaders/entity.mesh`, `shaders/entity.frag`, `README.md`.

---

## Mở rộng 16 - Step 13a: Memory Budget + Sub-allocator

Bước này thêm **block sub-allocator** (header-only `src/sub_allocator.h`) và **VK_EXT_memory_budget** logging cho việc giám sát VRAM:

### 1. Block Sub-allocator (device-local only)
- **Device-local (VRAM)**: block 256 MB (memory type 0, `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT`)
- **Host-visible (RAM)**: **chưa implement** — fallback `vkAllocateMemory` cho buffer có `HOST_VISIBLE`
- **Tham số**: alignment 256 KiB, fallback 128 MB nếu block chưa đủ
- **API**: `SubAllocator::alloc(size, alignment, requireDeviceLocal, memoryTypeIndex, outOffset, outMemory)` + `SubAllocator::free(offset, size, memory)`
- **Tích hợp**: `createBuffer()` dùng sub-allocator cho pure device-local buffer (không `HOST_VISIBLE`); fallback `vkAllocateMemory` cho buffer khác.
- **Leak check**: `destroy()` log tổng allocated/freed, cảnh báo nếu có leak.

### 2. VK_EXT_memory_budget
- Probe lúc `initVulkan()` sau `vkCreateDevice`; nếu extension có thì `g_memBudgetAvailable = true`.
- Log mỗi **60 frame** (`kMemoryBudgetLogInterval`) + log cuối cùng khi cleanup:
  - In tổng số heap, mỗi heap: `budget (MB)`, `usage (MB)`, `usage%`
  - **Cảnh báo >85%**: dấu `** WARNING >85% **` nếu heap usage vượt 85% budget.
- Query dùng `vkGetPhysicalDeviceMemoryProperties2` + `VkPhysicalDeviceMemoryBudgetPropertiesEXT` trong pNext chain (không cần function pointer riêng).

### 3. Kết quả kiểm chứng
| Test | Kết quả |
|---|---|
| `run.bat --frames 60 --no-vsync` | SubAlloc: 1 block 256MB VRAM, 4 alloc, **no leak**; MemoryBudget: heap 0 host 7466MB/34MB (0.46%), heap 1 VRAM 7365MB/385MB (5.23%) @frame60; heap 1 VRAM 0MB @cleanup |
| `run.bat --frames 60 --no-vsync --entity-count 65536` | SubAlloc: 1 block 256MB VRAM, 4 alloc, **no leak**; VRAM usage 444MB (6.03%) @frame60, 0MB @cleanup |

### 4. File mới/thay đổi (Step 13a)
- **Mới**: `src/sub_allocator.h` (header-only block sub-allocator)
- **Sửa**: `src/main.cpp` (global `g_subAlloc`, `g_memBudgetAvailable`, `logMemoryBudgetStatic`, tích hợp vào `createBuffer`/`initVulkan`/`cleanup`/`mainLoop`)
- **Sửa**: `README.md` (nội dung này)

---

## Mở rộng 17 - Step 13b (partial): Worker Balance Detection + Descriptor Buffer Extension Probe

Bước này thêm:
1. **Worker balance detection**: Phát hiện imbalance >30% giữa 2 worker thread, log tối đa 5 lần (**detection only, no rebalancing**).
2. **`--descriptor-buffer` flag** (probed + enabled only): bật `VK_EXT_descriptor_buffer` extension + feature, **chưa dùng descriptor buffer API** (vẫn dùng descriptor set truyền thống).

### 1. Worker Balance Detection (detection only)
- **Cơ chế**: Mỗi frame, sau khi 2 worker hoàn tất secondary recording, tính `cpuLastWorkerAvgMs_` và so sánh mỗi worker với trung bình.
- **Ngưỡng**: >30% deviation (`std::abs(workerTime - avg) / avg > 0.30`).
- **Log**: `[WorkerBalance] Worker W imbalance: X.XX% (avg=Y.YY ms, worker=Z.ZZ ms)`.
- **Giới hạn**: Tối đa 5 log (tránh spam console).
- **Không có rebalancing**: chỉ phát hiện và log, không phân chia lại công việc.

### 2. Descriptor Buffer (extension probed + enabled, usage deferred)
- **Flag**: `--descriptor-buffer` bật `VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME` khi `createLogicalDevice` + enable feature `descriptorBuffer = VK_TRUE` trong pNext chain.
- **Trạng thái thực tế**: Extension có trên RX 7600 (log `VK_EXT_descriptor_buffer: enabled`), feature enabled, **nhưng runtime vẫn tạo descriptor pool/set như bình thường**. Các API `vkGetDescriptorSetLayoutSizeEXT`, `vkGetDescriptorEXT`, `vkCmdBindDescriptorBuffersEXT`, `vkCmdSetDescriptorBufferOffsetsEXT` **chưa được gọi**.
- **Mục đích**: Groundwork cho implementation sau (Step 13c/14), A/B comparison placeholder.

### 3. Kết quả kiểm chứng
| Test | Kết quả |
|---|---|
| `run.bat --frames 60 --no-vsync --entity-count 65536` | Worker imbalance detected: Worker 0 (RT background + entities[0..2]) ~46-52% slower than Worker 1 (entities[3..5] + particle); 5 log entries max (detection only) |
| `run.bat --frames 60 --no-vsync --descriptor-buffer` | Extension enabled, feature enabled; **vẫn dùng descriptor set**; 0 validation error; FPS comparable |

### 4. File mới/thay đổi (Step 13b partial)
- **Sửa**: `src/main.cpp` (flag `--descriptor-buffer`, `useDescriptorBuffer_`, enable extension/feature, worker balance detection trong `waitForRecordingWorkers`)
- **Sửa**: `README.md` (nội dung này)

---

## Mở rộng 18 - Step 14: Dynamic Rendering + Synchronization2

Bước này chuyển đổi toàn bộ pipeline từ render pass truyền thống (`VkRenderPass` + `VkFramebuffer`) sang **VK_KHR_dynamic_rendering** (Vulkan 1.3 core) và chuyển toàn bộ barrier sang **VK_KHR_synchronization2** (`vkCmdPipelineBarrier2` + `VkDependencyInfo`).

### 1. Dynamic Rendering (VK_KHR_dynamic_rendering)
- **Bỏ hoàn toàn**: `createRenderPass()`, `createFramebuffers()`, `VkRenderPass`, `VkFramebuffer`.
- **Pipeline creation**: Mọi graphics pipeline (sprite, background, particle, entity) dùng `VkPipelineRenderingCreateInfo` với `colorAttachmentCount=1`, `pColorAttachmentFormats=&swapchainFormat_`, `renderPass=VK_NULL_HANDLE`.
- **Render loop**: Thay `vkCmdBeginRenderPass`/`vkCmdEndRenderPass` bằng `vkCmdBeginRendering`/`vkCmdEndRendering` với `VkRenderingInfo` + `VkRenderingAttachmentInfo`.
  - `VkRenderingInfo::flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT` (vì dùng secondary command buffers).
  - `VkRenderingAttachmentInfo`: `imageView = swapchainImageViews_[imageIndex]`, `loadOp=CLEAR`, `storeOp=STORE`, `clearValue` dark blue.
- **Secondary command buffers**: Được record với `VkCommandBufferInheritanceRenderingInfo` (colorAttachmentCount=1, pColorAttachmentFormats=&swapchainFormat_, rasterizationSamples=VK_SAMPLE_COUNT_1_BIT) trong `pNext` của `VkCommandBufferInheritanceInfo`. Flags: `VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT`.
- **Image layout transitions**: Trước rendering: `UNDEFINED` → `COLOR_ATTACHMENT_OPTIMAL`; sau rendering: `COLOR_ATTACHMENT_OPTIMAL` → `PRESENT_SRC_KHR` (qua `vkCmdPipelineBarrier2` với `VkImageMemoryBarrier2`).
- **Resize**: Không cần tạo lại render pass/framebuffer; pipeline giữ nguyên vì `swapchainFormat_` không đổi. Chỉ `swapchainImageViews_` được tạo lại.
- **Cleanup**: Không destroy render pass/framebuffer (chỉ destroy pipelines + swapchain image views).

### 2. Synchronization2 (VK_KHR_synchronization2)
- **Helper function**: `cmdPipelineBarrier2()` wrapper nhận `VkMemoryBarrier2` / `VkImageMemoryBarrier2` (đã chứa `srcStageMask`/`dstStageMask`), xây `VkDependencyInfo` và gọi `vkCmdPipelineBarrier2`.
- **Chuyển đổi toàn bộ barrier** (15+ barriers):
  - `transitionImageLayout` (single-time): `VkImageMemoryBarrier2`
  - MLP compute: host→compute, compute→transfer (`VkMemoryBarrier2`)
  - Compute pass barriers: entity WAR, args clear, particle WAR/RAW, entity RAW, after-cull, TLAS input, TLAS build completion (`VkMemoryBarrier2` với stage flags `*_2_*` + `VK_ACCESS_2_*`)
  - Dynamic rendering image transitions: `UNDEFINED`→`COLOR_ATTACHMENT_OPTIMAL` (pre), `COLOR_ATTACHMENT_OPTIMAL`→`PRESENT_SRC_KHR` (post) dùng `VkImageMemoryBarrier2`
  - Post-draw diagnostic barrier: `VkMemoryBarrier2`
- **Stage/Access flags**: Dùng `VK_PIPELINE_STAGE_2_*_BIT` / `VK_ACCESS_2_*_BIT` (Vulkan 1.3 core).

### 3. Vulkan 1.3 Feature Probe
- `VkPhysicalDeviceVulkan13Features`: `dynamicRendering = 1`, `synchronization2 = 1` (bắt buộc trên RX 7600).
- Enabled features chain: `enabled13.dynamicRendering = VK_TRUE`, `enabled13.synchronization2 = VK_TRUE` trong pNext chain trước `VkPhysicalDeviceVulkan12Features`.

### 4. Kết quả kiểm chứng
| Test | Kết quả |
|---|---|
| `run.bat --frames 120 --no-vsync` | 0 validation error; dynamic rendering + sync2 hoạt động; 0 leak |
| `run.bat --frames 60 --no-vsync --entity-count 65536` | 0 validation error; 65536 entities + RT + dynamic rendering + sync2 |
| `run.bat --frames 60 --no-vsync --reflections` | 0 validation error; RT reflections + dynamic rendering |
| `run.bat --frames 60 --no-vsync --fsm --legacy-particles --tlas-rebuild --descriptor-buffer` | 0 validation error; mọi cờ Step 12/13a/13b hoạt động |
| `run.bat --frames 120` (vsync) | 0 validation error; resize sạch, present pacing đúng |
| **Resize test** (kéo cửa sổ lúc chạy) | Sạch, không validation error, không crash |

### 5. Performance Impact (so với Step 13 baseline)
- **CPU record phase**: Giảm nhẹ do bỏ render pass begin/end overhead và framebuffer binding.
- **GPU**: Giống hệt nhau (cùng shader, cùng workload).
- **Validation layer overhead**: Giảm đáng kể do bỏ render pass/framebuffer object management.
- **Resize**: Nhanh hơn do không recreate render pass/framebuffer.

### 6. File mới/thay đổi (Step 14)
- **Sửa**: `src/main.cpp` (probe Vulkan 1.3 features, dynamic rendering, synchronization2, helper `cmdPipelineBarrier2`, chuyển đổi 15+ barriers, render loop, secondary command buffer inheritance)
- **Sửa**: `README.md` (nội dung này)

---

## Ghi chú khi chuyển sang Visual Studio 2022

Project này không phụ thuộc MSYS2 ở mức source/CMake:

1. Cài VS2022 với workload **Desktop development with C++** (kèm CMake + Ninja).
2. Cài **Vulkan SDK** từ LunarG (đặt biến `VULKAN_SDK`).
3. Cài GLFW (vcpkg hoặc CMake FetchContent) — hiện `CMakeLists.txt` dùng
   `find_package(glfw3 CONFIG REQUIRED)`.
4. Mở thư mục project bằng **File → Open → Folder**, chọn preset/kit MSVC, build target
   `vulkan_and_game`.

Khi dùng Vulkan SDK chính thức, không cần `VK_LAYER_PATH`; layer được đăng ký qua registry.

Nếu muốn cài đúng bộ VS2022 + Vulkan SDK chính thức (cần quyền admin, tải vài GB):

```powershell
winget install --id Microsoft.VisualStudio.2022.Community -e
winget install --id KhronosGroup.VulkanSDK -e
```

Với VS2022, chọn workload **Desktop development with C++** trong Visual Studio Installer.

## Lỗi thường gặp

| Hiện tượng | Nguyên nhân / cách xử lý |
|---|---|
| `glfw3.dll was not found` | Chạy bằng `run.bat`, hoặc thêm `%MSYS2_ROOT%\ucrt64\bin` vào PATH |
| `VK_LAYER_KHRONOS_validation was not found` | Đặt `VK_LAYER_PATH=%MSYS2_ROOT%\ucrt64\bin` |
| `Asset not found: shaders/...` hoặc `textures/...` | Build lại để CMake copy `shaders/` + `textures/` cạnh exe |
| `vkCreateInstance failed (-9)` | Thiếu runtime Vulkan / driver; chạy lại `vulkaninfo --summary` |
| `SPIR-V Capability DemoteToHelperInvocation was declared...` | `discard` trong fragment shader biên dịch với `--target-env=vulkan1.3` cần feature `shaderDemoteToHelperInvocation`; `particle.frag` không dùng `discard` (xuất 0 ngoài hình tròn, additive blend) |
| `'rayQueryEXT' : undeclared identifier` khi compile shader RT | glslang/glslc 16.7 cần `#version 460` (không phải 450) cùng `#extension GL_EXT_ray_query : enable` và `--target-env=vulkan1.3` |
| `'gl_RayFlagsCullBackFaceEXT' : undeclared identifier` | Hằng này thuộc `GLSL_EXT_ray_tracing`; với `GL_EXT_ray_query` dùng `gl_RayFlagsCullBackFacingTrianglesEXT` |
| `Device does not support VK_KHR_ray_query ...` | Driver/GPU không expose RT extension hoặc feature `rayQuery`/`accelerationStructure`/`bufferDeviceAddress`; kiểm tra `vulkaninfo | findstr /i "ray_query acceleration_structure"` và cập nhật driver |
| Log có `[MLP] ... FSM-fallback ...` | Kết quả GPU không hợp lệ (NaN, tổng xác suất lệch 1, `action != argmax`), độ tự tin `conf < 0.34`, hoặc snapshot cũ (`state` đổi trong lúc chờ GPU). FSM C++ quyết định thay; xem `p=[...] conf=...` để biết lý do. Nếu lặp lại liên tục, kiểm tra layout `kMlpWeights` / `MlpEnemyIo` có khớp `mlp.comp` không |
| Muốn chạy lại hành vi FSM thuần (bước 4–6) | `run.bat --fsm` (hoặc `.\build\vulkan_and_game.exe --fsm`): MLP không dispatch, log `[FSM]` và `MLP summary: disabled ...` |
| Train lại MLP / đổi kiến trúc | Sửa `tools/train_enemy_mlp.py` (kiến trúc, dữ liệu, target), chạy `python tools/train_enemy_mlp.py` → copy 684 số trong `tools/enemy_mlp_weights.txt` vào `kMlpWeights` (`src/main.cpp`, đúng thứ tự W1[24][8] neuron-major, b1[24], W2[16][24], b2[16], W3[4][16], b3[4]); nếu đổi kích thước layer phải sửa thêm hằng số + offset trong `mlp.comp` và `main.cpp` |
| `Asset not found: shaders/mlp.comp.spv` | Build lại bằng `build.bat` để CMake compile + copy `mlp.comp.spv` cạnh exe |
| `Asset not found: shaders/particle.task.spv` / `particle.mesh.spv` | Build lại bằng `build.bat` để CMake compile + copy 2 shader mesh/task cạnh exe |
| Validation ERROR `OpExecutionMode LocalSizeId is used but maintenance4 feature was not enabled` | glslc `--target-env=vulkan1.3` phát SPIR-V 1.6 `LocalSizeId` cho task/mesh; compile `particle.task`/`particle.mesh` bằng `--target-env=vulkan1.2` (SPIR-V 1.5, `OpExecutionMode LocalSize`) như `CMakeLists.txt` |
| Validation ERROR `descriptor [Set 0, Binding 0/2] ... stageFlags was VERTEX\|FRAGMENT (or VERTEX\|COMPUTE)` | Thêm `VK_SHADER_STAGE_MESH_BIT_EXT` vào `stageFlags` của binding 0 (camera UBO) và binding 2 (particle SSBO) trong `createDescriptorSetLayout()` khi `useMeshParticles_` |
| `FATAL: vkQueueSubmit failed (VkResult = -4)` (device lost) khi mới bật mesh particle | `layout(triangles, max_vertices = ..., max_primitives = ...)` là **tổng output của cả workgroup** (không phải mỗi invocation); 64 invocation × 4 đỉnh/2 tam giác cần `max_vertices = 256, max_primitives = 128` |
| Muốn so sánh mesh shader với instanced draw cũ | `run.bat --legacy-particles` (log `Mesh shader summary: INACTIVE ...`); bản cài dùng task+mesh (mặc định) |
| Log `Mesh shader summary: INACTIVE ... (mesh shader unsupported)` | GPU/driver không có `VK_EXT_mesh_shader` hoặc thiếu feature `taskShader`/`meshShader`; app tự fallback `particle.vert` (không bắt mesh gì) |
| Cửa sổ mở rồi đóng ngay | Bạn đang dùng `--frames N`; bỏ tham số để chạy liên tục |