# Vulkan Triangle — Windows 11 + AMD RX 7600

Project C++20/CMake vẽ tam giác bằng Vulkan, đi đúng 10 bước đã đặt ra.
Trên máy này toolchain dùng **MSYS2 UCRT64** (không cần quyền admin) vì máy chưa cài
Visual Studio 2022 và Vulkan SDK; project vẫn là CMake chuẩn nên mở được bằng VS2022 sau này.

## Trạng thái đã kiểm chứng trên máy này

| Hạng mục | Kết quả |
|---|---|
| GPU | AMD Radeon RX 7600, `PHYSICAL_DEVICE_TYPE_DISCRETE_GPU` |
| Driver | AMD proprietary 26.12.1 (LLPC), `driverVersion = 2.0.424` |
| Vulkan runtime | loader 1.4.363, device API 1.4.367 |
| Validation layer | `VK_LAYER_KHRONOS_validation` 1.4.370 (MSYS2) |
| Build | CMake 4.5.2 + Ninja + GCC 16.2.0, không warning |
| Chạy thử | 60 frame, không có thông báo validation nào |

## Cấu trúc

```
vulkan_and_game/
├── CMakeLists.txt          # link Vulkan + GLFW, compile GLSL bằng glslc
├── build.bat               # configure + build bằng MSYS2
├── run.bat                 # đặt PATH + VK_LAYER_PATH rồi chạy
├── shaders/
│   ├── triangle.vert       # tam giác sinh bằng gl_VertexIndex
│   └── triangle.frag
└── src/main.cpp            # toàn bộ 10 bước
```

## Build và chạy

```bat
build.bat
run.bat                 :: chạy tới khi đóng cửa sổ
run.bat --frames 60     :: chạy 60 frame rồi tự thoát (smoke test)
```

Hoặc bằng PowerShell:

```powershell
$env:Path = "%MSYS2_ROOT%\ucrt64\bin;%MSYS2_ROOT%\usr\bin;" + $env:Path
$env:VK_LAYER_PATH = "%MSYS2_ROOT%\ucrt64\bin"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCMAKE_PREFIX_PATH=${MSYS2_ROOT}/ucrt64
cmake --build build
.\build\vulkan_and_game.exe --frames 60
```

---

## Bước 1 — Môi trường và `vulkaninfo`

Đã cài qua pacman (không cần admin):

```
mingw-w64-ucrt-x86_64-cmake
mingw-w64-ucrt-x86_64-ninja
mingw-w64-ucrt-x86_64-glfw
mingw-w64-ucrt-x86_64-vulkan-headers
mingw-w64-ucrt-x86_64-vulkan-loader
mingw-w64-ucrt-x86_64-vulkan-validation-layers
mingw-w64-ucrt-x86_64-shaderc      (glslc)
mingw-w64-ucrt-x86_64-glslang
```

Kiểm tra:

```powershell
vulkaninfo --summary
```

Các dòng cần thấy trên máy này:

```
Vulkan Instance Version: 1.4.363

GPU0:
    apiVersion         = 1.4.367
    driverVersion      = 2.0.424
    vendorID           = 0x1002
    deviceID           = 0x7480
    deviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU
    deviceName         = AMD Radeon RX 7600
    driverID           = DRIVER_ID_AMD_PROPRIETARY
    driverName         = AMD proprietary driver
    driverInfo         = 26.12.1 (LLPC)
    conformanceVersion = 1.4.3.3
```

Cách đọc:

- **`Vulkan Instance Version`** — loader đã nạp được; nếu thiếu dòng này là runtime/loader có vấn đề.
- **`deviceName = AMD Radeon RX 7600`** — đúng GPU, không phải iGPU/software.
- **`deviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU`** — GPU rời.
- **`apiVersion`** — phải ≥ 1.3; ở đây 1.4.367.
- **`driverID = DRIVER_ID_AMD_PROPRIETARY`** — đang dùng driver AMD thật, không phải lavapipe.
- Trong `vulkaninfo` đầy đủ, phần `Instance Extensions` phải có `VK_KHR_surface` và
  `VK_KHR_win32_surface` (đã có, revision 25 và 6).
- `Instance Layers` phải có `VK_LAYER_KHRONOS_validation`. Với MSYS2, layer JSON nằm ở
  `%MSYS2_ROOT%\ucrt64\bin` nên phải đặt `VK_LAYER_PATH` trước khi chạy (xem `run.bat`).

> Cảnh báo `VK_LAYER_ASUS_GTIII_OSD uses API version 1.3 ...` là của ASUS GPU Tweak III,
> không ảnh hưởng chương trình.

## Bước 2 — Instance trống + in instance layer

`createInstance()` trong `src/main.cpp`:

1. Gọi `vkEnumerateInstanceVersion` in phiên bản loader.
2. Gọi `vkEnumerateInstanceLayerProperties` và in **toàn bộ** layer khả dụng.
3. Kiểm tra `VK_LAYER_KHRONOS_validation`; nếu không thấy thì cảnh báo và tắt validation
   thay vì crash.
4. Lấy extension bắt buộc từ GLFW (`VK_KHR_surface`, `VK_KHR_win32_surface`) và thêm
   `VK_EXT_debug_utils` khi bật validation.
5. `vkCreateInstance`, sau đó tạo debug messenger.

Output thực tế:

```
Instance layers (3):
  - VK_LAYER_AMD_switchable_graphics
  - VK_LAYER_ASUS_GTIII_OSD
  - VK_LAYER_KHRONOS_validation
...
VkInstance created.
Debug messenger created.
```

## Bước 3 — Chọn physical device

`pickPhysicalDevice()`:

- `vkEnumeratePhysicalDevices` → in tên, loại, API version, vendor/device ID, driver version.
- Với từng device, in các queue family: số queue, flags, có hỗ trợ present không.
- Kiểm tra extension `VK_KHR_swapchain`.
- Chấm điểm: discrete +100, tên chứa `RX 7600` +1000, API ≥ 1.3 +10, có graphics+present
  +100. Chọn điểm cao nhất.

Output thực tế:

```
Physical devices (1):
  [0] AMD Radeon RX 7600
      type        : DISCRETE_GPU
      apiVersion  : 1.4.367
      driver      : 0x8001a8 (vendor 0x1002, device 0x7480)
      queue family 0: count = 8, flags = GRAPHICS|COMPUTE|TRANSFER|SPARSE, present = yes
      ...
Selected physical device: AMD Radeon RX 7600
  graphics queue family = 0
  present  queue family = 0
```

## Bước 4 — Logical device + queue

`createLogicalDevice()`:

- Gom graphics/present family vào `std::set` để không tạo trùng queue create info.
- Mỗi family tạo 1 queue, priority 1.0.
- Bật `VK_KHR_swapchain`.
- `vkCreateDevice`, sau đó `vkGetDeviceQueue` cho graphics và present.

Output: `VkDevice created with VK_KHR_swapchain; queues retrieved.`

## Bước 5 — Cửa sổ GLFW + surface

`initWindow()` tạo cửa sổ 1280×720 với `GLFW_CLIENT_API = GLFW_NO_API` (GLFW không tạo
context OpenGL), có callback resize.

`createSurface()` gọi `glfwCreateWindowSurface` để lấy `VkSurfaceKHR`.

CMake link `glfw` và `Vulkan::Vulkan`; runtime cần `glfw3.dll` + `vulkan-1.dll` trong PATH
(`run.bat` lo việc này).

## Bước 6 — Swapchain

`createSwapchain()`:

- Query capabilities/formats/present modes.
- Ưu tiên `VK_FORMAT_B8G8R8A8_SRGB` + `VK_COLOR_SPACE_SRGB_NONLINEAR_KHR`; fallback format
  đầu tiên kèm cảnh báo.
- Present mode **FIFO** (vsync, luôn được hỗ trợ).
- `minImageCount + 1`, clamp theo `maxImageCount`.
- Nếu graphics family khác present family thì dùng `VK_SHARING_MODE_CONCURRENT`.
- Chọn `compositeAlpha` từ `supportedCompositeAlpha`.
- Tạo image views cho từng swapchain image.

Output thực tế:

```
Swapchain created: 3 images, VK_FORMAT_B8G8R8A8_SRGB (50), FIFO, 1280x720
Created 3 image views.
```

Khi resize cửa sổ, `recreateSwapchain()` destroy swapchain cũ, tạo lại swapchain + image
views + render pass + pipeline + framebuffers + render-finished semaphores.

## Bước 7 — Render pass + framebuffer

`createRenderPass()`:

- 1 color attachment, `loadOp = CLEAR`, `storeOp = STORE`.
- `initialLayout = UNDEFINED`, `finalLayout = PRESENT_SRC_KHR`.
- Subpass dependency chuyển từ `COLOR_ATTACHMENT_OUTPUT` (external) sang
  `COLOR_ATTACHMENT_WRITE` của subpass 0.

`createFramebuffers()` tạo 1 framebuffer cho mỗi image view, kích thước bằng swapchain extent.

## Bước 8 — Shader + pipeline

`shaders/triangle.vert` sinh 3 đỉnh từ `gl_VertexIndex` (không cần vertex buffer), mỗi đỉnh
một màu; `triangle.frag` xuất màu đó.

CMake dùng `glslc`:

```cmake
glslc -fshader-stage=vert --target-env=vulkan1.3 triangle.vert -o triangle.vert.spv
glslc -fshader-stage=frag --target-env=vulkan1.3 triangle.frag -o triangle.frag.spv
```

`createGraphicsPipeline()`:

- 2 shader stage, `pName = "main"`.
- Vertex input rỗng (vị trí sinh trong shader).
- Topology `TRIANGLE_LIST`.
- Dynamic state `VIEWPORT` + `SCISSOR` (set lúc record command buffer).
- Không depth/stencil, không blend, không cull.
- Pipeline layout rỗng (chưa cần descriptor).

## Bước 9 — Command buffer + vòng lặp

`recordCommandBuffer()` ghi:

```
begin render pass (clear màu nền 0.03, 0.03, 0.05)
bind pipeline
set viewport + scissor theo extent
draw 3 vertex
end render pass
```

`drawFrame()` mỗi frame:

1. `vkWaitForFences` chờ frame slot trước xong.
2. `vkAcquireNextImageKHR` lấy swapchain image.
3. Reset fence + command buffer, record lại.
4. `vkQueueSubmit` với wait `imageAvailable`, signal `renderFinished`.
5. `vkQueuePresentKHR`.

`mainLoop()` chạy `glfwPollEvents` + `drawFrame`; `--frames N` để tự thoát sau N frame.

## Bước 10 — Đồng bộ + validation

- `imageAvailableSemaphores_`: 1 cho mỗi frame-in-flight.
- `renderFinishedSemaphores_`: **1 cho mỗi swapchain image** (tránh dùng lại semaphore khi
  present chưa xong — đây là pattern đúng chuẩn, không phải per-frame).
- `inFlightFences_`: 1 cho mỗi frame-in-flight, khởi tạo signaled.
- Chỉ reset fence **sau khi** acquire thành công; nếu `VK_ERROR_OUT_OF_DATE_KHR` thì recreate
  và return, không reset.
- `vkDeviceWaitIdle` trước khi recreate/cleanup.

Validation layer bật ở debug build (`VK_LAYER_KHRONOS_validation` + `VK_EXT_debug_utils`).
Lần chạy thử 60 frame không có message WARNING/ERROR nào.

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
| `Shader not found` | Build lại để CMake copy `build\shaders` cạnh exe |
| `vkCreateInstance failed (-9)` | Thiếu runtime Vulkan / driver; chạy lại `vulkaninfo --summary` |
| Cửa sổ mở rồi đóng ngay | Bạn đang dùng `--frames N`; bỏ tham số để chạy liên tục |
