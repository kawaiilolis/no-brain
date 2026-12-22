# Vulkan Sprite — Windows 11 + AMD RX 7600

Project C++20/CMake vẽ nhiều sprite có texture bằng Vulkan: bắt đầu từ 10 bước dựng tam giác,
sau đó mở rộng thêm **vertex + index buffer**, **uniform buffer camera + descriptor set**,
**texture + sampler**, **input + vòng lặp game có delta time** và **nhiều sprite + camera +
push constant** (1 player điều khiển bằng WASD / mũi tên + 5 enemy/object).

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
| Chạy thử | 120 frame + resize cửa sổ + test phím, không có thông báo validation nào |
| Nội dung | 6 sprite (1 player + 5 enemy/object) dùng chung texture `textures/sprite.png` (512×512 RGBA), alpha blend |
| Camera | 1 `CameraUBO` (`view * projection`, 64 byte) cập nhật 1 lần/frame, dùng chung cho mọi sprite |
| Model | Push constant 64 byte (`mat4 model`) cho từng sprite, `vkCmdPushConstants` + `vkCmdDrawIndexed` mỗi entity |
| Điều khiển | `WASD` / phím mũi tên di chuyển player, `Esc` thoát; tốc độ tính theo `dt` (giây) |

## Cấu trúc

```
vulkan_and_game/
├── CMakeLists.txt          # link Vulkan + GLFW, compile GLSL bằng glslc, copy shader/texture
├── build.bat               # configure + build bằng MSYS2
├── run.bat                 # đặt PATH + VK_LAYER_PATH rồi chạy
├── shaders/
│   ├── sprite.vert         # vertex input (pos/color/uv) + camera UBO viewProj + push constant model
│   └── sprite.frag         # sample sampler2D * vertex color
├── textures/
│   └── sprite.png          # sprite 512×512 RGBA (alpha)
├── tools/
│   └── generate_sprite.py  # script Pillow tạo lại sprite.png
├── third_party/
│   └── stb_image.h         # load PNG/JPG (public domain)
└── src/
    ├── main.cpp            # toàn bộ 10 bước + 5 phần mở rộng
    └── stb_image_impl.cpp  # STB_IMAGE_IMPLEMENTATION
```

## Build và chạy

```bat
build.bat
run.bat                 :: chạy tới khi đóng cửa sổ
run.bat --frames 60     :: chạy 60 frame rồi tự thoát (smoke test)
```

### Điều khiển

| Phím | Tác dụng |
|---|---|
| `W` / `↑` | Di chuyển lên |
| `S` / `↓` | Di chuyển xuống |
| `A` / `←` | Di chuyển sang trái |
| `D` / `→` | Di chuyển sang phải |
| `Esc` | Thoát chương trình |

Giữ `W` + `D` (hoặc hai phím bất kỳ vuông góc) sẽ đi chéo, tốc độ được chuẩn hóa để không
nhanh hơn đi thẳng. Sprite luôn nằm trọn trong khung màn hình (bị chặn ở mép, không trôi ra ngoài).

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

`shaders/sprite.vert` nhận vertex từ buffer: `inPosition` (location 0), `inColor` (1),
`inTexCoord` (2). Vị trí được nhân với `camera.viewProj` (set 0, binding 0 — UBO camera)
rồi với `pc.model` (push constant 64 byte — model của từng sprite):
`gl_Position = camera.viewProj * pc.model * vec4(inPosition, 0.0, 1.0)`.
`sprite.frag` sample `texSampler` (set 0, binding 1) rồi nhân với màu vertex.

CMake dùng `glslc`:

```cmake
glslc -fshader-stage=vert --target-env=vulkan1.3 sprite.vert -o sprite.vert.spv
glslc -fshader-stage=frag --target-env=vulkan1.3 sprite.frag -o sprite.frag.spv
```

`createGraphicsPipeline()`:

- 2 shader stage, `pName = "main"`.
- Vertex input: 1 binding, stride `sizeof(Vertex)` = 28 byte; 3 attribute
  (`R32G32_SFLOAT` pos, `R32G32B32_SFLOAT` color, `R32G32_SFLOAT` uv).
- Topology `TRIANGLE_LIST`.
- Dynamic state `VIEWPORT` + `SCISSOR` (set lúc record command buffer).
- Không depth/stencil, không cull; **alpha blend bật** (SRC_ALPHA / ONE_MINUS_SRC_ALPHA)
  để góc trong suốt của sprite hiển thị đúng.
- Pipeline layout có 1 descriptor set layout (UBO camera + sampler) và 1 push constant
  range: `VK_SHADER_STAGE_VERTEX_BIT`, offset 0, size `sizeof(PushConstants)` = 64 byte.

## Bước 9 — Command buffer + vòng lặp

`recordCommandBuffer()` ghi:

```
begin render pass (clear màu nền 0.03, 0.03, 0.05)
bind pipeline
set viewport + scissor theo extent
bind vertex buffer + index buffer (uint32)
bind descriptor set của frame (UBO camera + sampler)
for mỗi entity:
    vkCmdPushConstants(model 64 byte)
    vkCmdDrawIndexed(6 index)
end render pass
```

`render()` mỗi frame:

1. `vkWaitForFences` chờ frame slot trước xong.
2. Cập nhật UBO camera của frame (`view * projection`) — 1 lần/frame, dùng cho mọi sprite.
3. `vkAcquireNextImageKHR` lấy swapchain image.
4. Reset fence + command buffer, record lại (trong đó push model + draw từng entity).
5. `vkQueueSubmit` với wait `imageAvailable`, signal `renderFinished`.
6. `vkQueuePresentKHR`.

`mainLoop()` mỗi vòng: `glfwPollEvents` → tính `dt = glfwGetTime() - previousTime` →
`updateGame(dt)` → `render()`. `--frames N` để tự thoát sau N frame.
Chi tiết xem **Mở rộng 4**.

## Bước 10 — Đồng bộ + validation

- `imageAvailableSemaphores_`: 1 cho mỗi frame-in-flight.
- `renderFinishedSemaphores_`: **1 cho mỗi swapchain image** (tránh dùng lại semaphore khi
  present chưa xong — đây là pattern đúng chuẩn, không phải per-frame).
- `inFlightFences_`: 1 cho mỗi frame-in-flight, khởi tạo signaled.
- Chỉ reset fence **sau khi** acquire thành công; nếu `VK_ERROR_OUT_OF_DATE_KHR` thì recreate
  và return, không reset.
- `vkDeviceWaitIdle` trước khi recreate/cleanup.

Validation layer bật ở debug build (`VK_LAYER_KHRONOS_validation` + `VK_EXT_debug_utils`).
Lần chạy thử 120 frame, test resize và test phím đều không có message WARNING/ERROR nào.

---

## Mở rộng 1 — Vertex buffer + index buffer

Thay vì sinh 3 đỉnh trong shader, chương trình đưa dữ liệu lên GPU:

- `vertices_`: 4 đỉnh của một quad, mỗi đỉnh gồm `pos[2]`, `color[3]`, `texCoord[2]`.
  Góc trên-trái là `(-0.5, +0.5)` với UV `(0, 0)`; góc dưới-phải là `(+0.5, -0.5)` với UV `(1, 1)`.
- `indices_ = {0, 1, 2, 2, 3, 0}` — 2 tam giác = 6 index.

`createVertexBuffer()` / `createIndexBuffer()` dùng pattern staging buffer:

1. Tạo buffer `HOST_VISIBLE | HOST_COHERENT` (staging), `vkMapMemory`, memcpy dữ liệu.
2. Tạo buffer đích `DEVICE_LOCAL` với usage `TRANSFER_DST | VERTEX_BUFFER`
   (hoặc `INDEX_BUFFER`).
3. `copyBuffer()` ghi một command buffer one-time (`beginSingleTimeCommands` →
   `vkCmdCopyBuffer` → submit → `vkQueueWaitIdle`) để copy staging → device-local.
4. Hủy staging buffer + memory.

Output:

```
Vertex buffer created: 4 vertices, 112 bytes.
Index buffer created: 6 indices, 24 bytes.
```

Lúc vẽ: `vkCmdBindVertexBuffers` + `vkCmdBindIndexBuffer(UINT32)` +
`vkCmdDrawIndexed(6, 1, 0, 0, 0)`.

## Mở rộng 2 — Uniform buffer camera + descriptor set + push constant (model)

`CameraUBO` chứa một `mat4 viewProj = projection * view` (64 byte, column-major khớp GLSL).
Có `kMaxFramesInFlight = 2` buffer camera (mỗi frame-in-flight một buffer + một descriptor
set để CPU ghi buffer frame mới trong khi GPU còn đọc buffer frame cũ). Đây là **một UBO
camera dùng chung cho tất cả sprite**, không phải UBO riêng cho từng sprite.

- `createUniformBuffers()`: buffer `HOST_VISIBLE | HOST_COHERENT`, map sẵn một lần.
- `createDescriptorSetLayout()`:
  - binding 0: `VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER`, stage `VERTEX` (camera).
  - binding 1: `VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER`, stage `FRAGMENT` (texture).
- `createDescriptorPool()`: 2 UBO + 2 combined image sampler, `maxSets = 2`.
- `createDescriptorSets()`: cấp 2 set, ghi `VkDescriptorBufferInfo` và
  `VkDescriptorImageInfo` bằng `vkUpdateDescriptorSets`.

`updateCameraUBO(frameIndex)` chạy **đúng 1 lần mỗi frame** trong `render()`, sau
`vkWaitForFences` (lúc đó GPU đã dùng xong UBO của slot này):

```
view       = lookAt(eye = camera_.eye = (0,0,2.4), target = 0, up = (0,1,0))
projection = perspective(camera_.fovYDegrees = 45°, aspect, 0.1, 100)   // Y flip cho Vulkan
viewProj   = projection * view
```

Model của từng sprite là push constant 64 byte (`PushConstants { Mat4 model; }`), được
truyền bằng `vkCmdPushConstants(..., VK_SHADER_STAGE_VERTEX_BIT, 0, 64, &push)` ngay trước
`vkCmdDrawIndexed` của sprite đó:

```
model = T(entity.pos.x, entity.pos.y, 0) * Rz(entity.rot) * S(entity.scale)
```

Ma trận được tự cài đặt trong `src/main.cpp` (không cần GLM): `perspectiveMatrix`,
`lookAtMatrix`, `translationMatrix`, `rotationZMatrix`, `scaleMatrix`, `multiply`.
`aspect` lấy từ `swapchainExtent_` mỗi frame nên resize không làm méo hình.

## Mở rộng 3 — Texture + sampler

Ảnh `textures/sprite.png` (512×512 RGBA, có alpha) được tạo bởi `tools/generate_sprite.py`.
Nếu cần tạo lại: `python tools\generate_sprite.py` (cần Pillow + numpy).

`createTextureImage()`:

1. `stbi_load(..., STBI_rgb_alpha)` đọc file thành RGBA8.
2. Staging buffer chứa pixel → `createImage()` với format `VK_FORMAT_R8G8B8A8_SRGB`,
   tiling `OPTIMAL`, usage `TRANSFER_DST | SAMPLED`, memory `DEVICE_LOCAL`.
3. `transitionImageLayout(UNDEFINED → TRANSFER_DST_OPTIMAL)`.
4. `copyBufferToImage()` (`vkCmdCopyBufferToImage`).
5. `transitionImageLayout(TRANSFER_DST_OPTIMAL → SHADER_READ_ONLY_OPTIMAL)`.
6. Hủy staging buffer + pixel data (`stbi_image_free`).

`createTextureImageView()` tạo `VkImageView` 2D; `createTextureSampler()` tạo sampler
linear filtering, clamp-to-edge, không mipmap (`minLod = maxLod = 0`).

Sampler + image view + UBO được ghi vào descriptor set ở binding 0/1. Fragment shader
`texture(texSampler, fragTexCoord) * vec4(fragColor, 1.0)` cho ra sprite có nền trong suốt.

Output:

```
Texture loaded: sprite.png (512x512, 4 channels -> R8G8B8A8_SRGB)
Texture image view created.
Texture sampler created (linear, clamp-to-edge).
Uniform buffers created: 2 x 64 bytes (camera viewProj, 1 update/frame).
Descriptor pool created (2 sets).
Descriptor sets written (UBO + combined image sampler).
```

## Mở rộng 4 — Input + vòng lặp game có delta time

Vòng lặp chính tách rõ **cập nhật logic** và **vẽ**:

```cpp
double previousTime = glfwGetTime();
while (glfwWindowShouldClose(window_) == GLFW_FALSE) {
    glfwPollEvents();

    const double now = glfwGetTime();
    const float dt = std::clamp(static_cast<float>(now - previousTime),
                                0.0f, kMaxDeltaTime);   // kMaxDeltaTime = 0.1f
    previousTime = now;

    updateGame(dt);   // đọc phím, di chuyển player + cập nhật enemy/object
    render();         // cập nhật UBO camera + acquire/submit/present
}
```

- `updateGame(dt)`:
  - Đọc phím bằng `glfwGetKey()`: `W`/`↑`, `S`/`↓`, `A`/`←`, `D`/`→`; `Esc` đóng cửa sổ.
  - Chuẩn hóa vector hướng để đi chéo không nhanh hơn đi thẳng.
  - `entities_[0].pos += dir * kPlayerSpeed * dt` với `kPlayerSpeed = 1.25` đơn vị world/giây —
    quãng đường chỉ phụ thuộc thời gian giữ phím, không phụ thuộc FPS.
  - `dt` bị chặn tối đa `0.1 s` để sau khi kéo cửa sổ / treo máy sprite không nhảy vọt.
  - `keepInsideView()` giữ **toàn bộ** sprite trong vùng nhìn thấy: nửa chiều cao
    `kCameraDistance * tan(fovY/2)`, nửa chiều rộng nhân thêm `aspect`; trừ đi nửa kích thước
    sprite (`0.5 * scale`, sprite xoay dùng nửa đường chéo `scale * √2 / 2`) rồi kẹp vào biên.
- `render()`: chỉ vẽ trạng thái hiện tại, không đọc phím và không thay đổi gameplay.
  Bên trong: chờ fence → ghi UBO camera → acquire → record (push model + draw từng entity)
  → submit → present.
- `updateCameraUBO(frameIndex)` chỉ phụ thuộc camera + `aspect`, nên khi không bấm phím
  player đứng yên; resize cửa sổ vẫn giữ đúng tỉ lệ nhờ `aspect` lấy từ swapchain.

Kiểm chứng: giữ `D` 0.65 s sprite dịch phải ~295 px (đúng `1.25 × 0.65` đơn vị world quy đổi
theo 720 px / chiều cao thế giới nhìn thấy); giữ `D` lâu dừng ở mép phải; giữ `W` + `←` đi
chéo lên-trái và dừng ở mép trên, không bị cắt.

## Mở rộng 5 — Nhiều sprite + camera + push constant

- **`struct Entity`**: `pos` (`Vec2`), `vel` (`Vec2`), `rot`, `rotSpeed`, `scale` — mỗi
  sprite là một phần tử trong mảng CPU `std::array<Entity, 6> entities_`.
- **`entities_[0]` = player** (scale 0.9, điều khiển bằng WASD/mũi tên, không tự xoay).
  **`entities_[1..4]` = 4 enemy** ở 4 góc phần tư, mỗi enemy có `vel` và `rotSpeed` riêng,
  trôi + xoay theo `dt` và nảy lại khi chạm mép màn hình (`keepInsideView(..., bounce = true)`).
  **`entities_[5]` = object** đứng yên ở giữa phía trên, xoay chậm tại chỗ.
- **`struct Camera`**: `eye = (0, 0, 2.4)`, `target = 0`, `up = (0, 1, 0)`, `fovY = 45°`,
  `near = 0.1`, `far = 100`. `updateCameraUBO()` ghi `projection * view` vào UBO camera
  1 lần/frame; tất cả sprite dùng chung descriptor set của frame đó.
- **Push constant model**: `recordCommandBuffer()` bind vertex buffer, index buffer,
  descriptor set **một lần**, rồi lặp qua `entities_`:

  ```cpp
  for (const Entity& entity : entities_) {
      const PushConstants push{entityModelMatrix(entity)};  // T * Rz * S, 64 byte
      vkCmdPushConstants(commandBuffer, pipelineLayout_,
                         VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push), &push);
      vkCmdDrawIndexed(commandBuffer, 6, 1, 0, 0, 0);
  }
  ```

  Nhờ vậy chỉ tốn 1 descriptor set/frame và 1 UBO camera/frame; model của từng sprite
  không cần cấp buffer hay ghi descriptor riêng.
- **Chưa có** va chạm/AI/âm thanh/UI: các sprite có thể chồng lên nhau khi player đi vào,
  enemy không đuổi theo player mà chỉ tuần tra trong góc phần tư của nó.
- Validation sạch vì push constant range (64 byte, `VERTEX_BIT`) khớp chính xác với
  `layout(push_constant)` trong shader và `vkCmdPushConstants` được gọi sau khi đã bind
  pipeline + pipeline layout.

Kiểm chứng: `run.bat --frames 120` → `Game loop: 6 entities (1 player + 5 enemies/objects)`,
0 WARNING/ERROR; ảnh chụp xác nhận đủ 6 sprite (player to ở giữa, 4 enemy ở 4 góc, object
xoay phía trên), enemy tự di chuyển/xoay giữa 2 lần chụp, player dịch phải khi giữ `D` và
lên-trái khi giữ `W` + `←`; resize cửa sổ vẫn sạch validation.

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
| Cửa sổ mở rồi đóng ngay | Bạn đang dùng `--frames N`; bỏ tham số để chạy liên tục |
