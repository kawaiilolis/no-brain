# Vulkan Sprite — Windows 11 + AMD RX 7600

Project C++20/CMake vẽ nhiều sprite có texture bằng Vulkan: bắt đầu từ 10 bước dựng tam giác,
sau đó mở rộng thêm **vertex + index buffer**, **uniform buffer camera + descriptor set**,
**texture + sampler**, **input + vòng lặp game có delta time**, **nhiều sprite + camera +
push constant** và **va chạm AABB + AI kẻ địch bằng FSM** (1 player điều khiển bằng
WASD / mũi tên + 4 enemy có trạng thái Idle/Patrol/Chase/Attack + 1 object xoay).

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
| Chạy thử | 120 frame + resize cửa sổ + test phím/FSM, không có thông báo validation nào |
| Nội dung | 6 sprite (1 player + 4 enemy FSM + 1 object) dùng chung texture `textures/sprite.png` (512×512 RGBA), alpha blend |
| Camera | 1 `CameraUBO` (`view * projection`, 64 byte) cập nhật 1 lần/frame, dùng chung cho mọi sprite |
| Model + tint | Push constant 80 byte (`mat4 model` + `vec4 tint`) cho từng sprite, `vkCmdPushConstants` + `vkCmdDrawIndexed` mỗi entity |
| AI / va chạm | 4 enemy FSM Idle/Patrol/Chase/Attack (C++ thuần trong `src/game.cpp`), AABB player–enemy, log `Hit` khi chồng lấn |
| Điều khiển | `WASD` / phím mũi tên di chuyển player, `Esc` thoát; tốc độ tính theo `dt` (giây) |

## Cấu trúc

```
vulkan_and_game/
├── CMakeLists.txt          # link Vulkan + GLFW, compile GLSL bằng glslc, copy shader/texture
├── build.bat               # configure + build bằng MSYS2
├── run.bat                 # đặt PATH + VK_LAYER_PATH rồi chạy
├── shaders/
│   ├── sprite.vert         # vertex input (pos/color/uv) + camera UBO viewProj + push constant model
│   └── sprite.frag         # sample sampler2D, nhân tint theo trạng thái FSM (xám/xanh/vàng/đỏ)
├── textures/
│   └── sprite.png          # sprite 512×512 RGBA (alpha)
├── tools/
│   └── generate_sprite.py  # script Pillow tạo lại sprite.png
├── third_party/
│   └── stb_image.h         # load PNG/JPG (public domain)
└── src/
    ├── main.cpp            # toàn bộ 10 bước + 6 phần mở rộng (Vulkan + game loop)
    ├── game.h              # kiểu dữ liệu game, AABB, FSM (C++ thuần, không include Vulkan/GLFW)
    ├── game.cpp            # makeAABB/overlaps/distance, keepInsideView, updateEnemy (FSM)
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
nhanh hơn đi thẳng. Player luôn nằm trọn trong khung màn hình (bị chặn ở mép, không trôi ra ngoài).

4 enemy đổi màu theo trạng thái FSM để quan sát khi chưa có UI:

| Màu enemy | Trạng thái | Hành vi |
|---|---|---|
| Xám | `Idle` | Đứng yên tại `home`, sau `idleDuration` (0.9–1.8 s) chuyển sang Patrol |
| Xanh | `Patrol` | Đi tuần tra qua lại trên làn `y = home.y`, trong đoạn `home.x ± patrolRange` |
| Vàng | `Chase` | Player vào `detectRadius = 1.0` → đuổi theo player |
| Đỏ | `Attack` | Player vào `attackRadius = 0.55` → dừng lại, scale nhấp nháy |

Đi lại gần enemy để thấy `Patrol → Chase → Attack`, chạy ra xa quá `detectRadius` để thấy nó
quay về `Patrol`. Console in `[FSM] enemy[i]: Old -> New (dist=...)` mỗi lần đổi trạng thái và
`Hit: player-enemy[i]` khi AABB của player chồng lấn enemy (chỉ in lúc bắt đầu va chạm).
Bước này **chưa có phản ứng va chạm** (không đẩy nhau, không mất máu) — chỉ phát hiện và log.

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
rồi với `pc.model` (push constant 80 byte — model của từng sprite):
`gl_Position = camera.viewProj * pc.model * vec4(inPosition, 0.0, 1.0)`.
`sprite.frag` sample `texSampler` (set 0, binding 1), nhân với màu vertex rồi với
`pc.tint.rgb` — tint trắng cho player/object, tint trạng thái cho enemy. Enemy được khử màu
nền trước khi nhân tint để màu Idle/Patrol/Chase/Attack đọc rõ trên texture xanh-tím.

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
  range: `VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT`, offset 0,
  size `sizeof(PushConstants)` = 80 byte (`mat4 model` + `vec4 tint`).

## Bước 9 — Command buffer + vòng lặp

`recordCommandBuffer()` ghi:

```
begin render pass (clear màu nền 0.03, 0.03, 0.05)
bind pipeline
set viewport + scissor theo extent
bind vertex buffer + index buffer (uint32)
bind descriptor set của frame (UBO camera + sampler)
for mỗi entity:
    vkCmdPushConstants(model + tint, 80 byte, VERTEX|FRAGMENT)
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

Model của từng sprite là push constant 80 byte (`PushConstants { Mat4 model; Vec4 tint; }`,
`static_assert(sizeof == 80)` — vẫn dưới mức tối thiểu 128 byte mà Vulkan đảm bảo), được
truyền bằng `vkCmdPushConstants(..., VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
0, 80, &push)` ngay trước `vkCmdDrawIndexed` của sprite đó:

```
model = T(entity.pos.x, entity.pos.y, 0) * Rz(entity.rot) * S(entity.scale)
tint  = trắng cho player/object, màu trạng thái FSM cho enemy (xem Mở rộng 6)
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

Sampler + image view + UBO được ghi vào descriptor set ở binding 0/1. Fragment shader lấy
`vec4 texel = texture(texSampler, fragTexCoord)`, nhân với màu vertex rồi nhân với tint
trạng thái (`pc.tint`) cho ra sprite có nền trong suốt và đổi màu theo FSM.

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

    updateGame(dt);   // đọc phím, di chuyển player + FSM/AABB cho enemy + xoay object
    render();         // cập nhật UBO camera + acquire/submit/present
}
```

- `updateGame(dt)`:
  - Đọc phím bằng `glfwGetKey()`: `W`/`↑`, `S`/`↓`, `A`/`←`, `D`/`→`; `Esc` đóng cửa sổ.
  - Chuẩn hóa vector hướng để đi chéo không nhanh hơn đi thẳng.
  - `entities_[0].pos += dir * kPlayerSpeed * dt` với `kPlayerSpeed = 1.25` đơn vị world/giây —
    quãng đường chỉ phụ thuộc thời gian giữ phím, không phụ thuộc FPS.
  - `dt` bị chặn tối đa `0.1 s` để sau khi kéo cửa sổ / treo máy sprite không nhảy vọt.
  - `keepInsideView()` (trong `src/game.cpp`) giữ **toàn bộ** sprite trong vùng nhìn thấy: nửa
    chiều cao `kCameraDistance * tan(fovY/2)`, nửa chiều rộng nhân thêm `aspect`; trừ đi nửa
    kích thước sprite (`0.5 * baseScale`, sprite xoay dùng nửa đường chéo `scale * √2 / 2`)
    rồi kẹp vào biên; nếu `bounce = true` thì lật dấu vận tốc tại tường.
- `render()`: chỉ vẽ trạng thái hiện tại, không đọc phím và không thay đổi gameplay.
  Bên trong: chờ fence → ghi UBO camera → acquire → record (push model + draw từng entity)
  → submit → present.
- `updateCameraUBO(frameIndex)` chỉ phụ thuộc camera + `aspect`, nên khi không bấm phím
  player đứng yên; resize cửa sổ vẫn giữ đúng tỉ lệ nhờ `aspect` lấy từ swapchain.

Kiểm chứng: giữ `D` 0.65 s sprite dịch phải ~295 px (đúng `1.25 × 0.65` đơn vị world quy đổi
theo 720 px / chiều cao thế giới nhìn thấy); giữ `D` lâu dừng ở mép phải; giữ `W` + `←` đi
chéo lên-trái và dừng ở mép trên, không bị cắt.

## Mở rộng 5 — Nhiều sprite + camera + push constant

- **`struct Entity`** (định nghĩa trong `src/game.h`): `kind` (`Player`/`Enemy`/`Object`),
  `pos`, `vel` (`Vec2`), `rot`, `rotSpeed`, `baseScale`, `scale` (scale hiển thị, nhấp nháy
  khi Attack) và các trường FSM/AABB (`state`, `stateTime`, `home`, `patrolRange`,
  `patrolSpeed`, `chaseSpeed`, `detectRadius`, `attackRadius`, `idleDuration`,
  `collidingWithPlayer`). Mỗi sprite là một phần tử trong mảng CPU
  `std::array<Entity, 6> entities_` dựng bằng `makePlayerEntity()`,
  `makeEnemyEntity(...)`, `makeObjectEntity(...)`.
- **`entities_[0]` = player** (scale 0.9, điều khiển bằng WASD/mũi tên, không tự xoay).
  **`entities_[1..4]` = 4 enemy FSM** ở 4 góc phần tư (xem Mở rộng 6).
  **`entities_[5]` = object** đứng yên ở giữa phía trên, xoay chậm tại chỗ.
- **`struct Camera`**: `eye = (0, 0, 2.4)`, `target = 0`, `up = (0, 1, 0)`, `fovY = 45°`,
  `near = 0.1`, `far = 100`. `updateCameraUBO()` ghi `projection * view` vào UBO camera
  1 lần/frame; tất cả sprite dùng chung descriptor set của frame đó.
- **Push constant model + tint**: `recordCommandBuffer()` bind vertex buffer, index buffer,
  descriptor set **một lần**, rồi lặp qua `entities_`:

  ```cpp
  for (const Entity& entity : entities_) {
      PushConstants push{};
      push.model = entityModelMatrix(entity);  // T * Rz * S
      push.tint = entityTint(entity);          // trắng hoặc màu trạng thái FSM
      vkCmdPushConstants(commandBuffer, pipelineLayout_,
                         VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                         0, sizeof(push), &push);  // 80 byte
      vkCmdDrawIndexed(commandBuffer, 6, 1, 0, 0, 0);
  }
  ```

  Nhờ vậy chỉ tốn 1 descriptor set/frame và 1 UBO camera/frame; model + tint của từng sprite
  không cần cấp buffer hay ghi descriptor riêng.
- **Chưa có** âm thanh/UI/save-load và chưa có phản ứng va chạm (xem Mở rộng 6).
- Validation sạch vì push constant range (80 byte, `VERTEX_BIT | FRAGMENT_BIT`) khớp chính
  xác với `layout(push_constant)` trong cả 2 shader (cùng layout `mat4 model; vec4 tint;`)
  và `vkCmdPushConstants` được gọi sau khi đã bind pipeline + pipeline layout.

Kiểm chứng: `run.bat --frames 120` → `Game loop: 6 entities (1 player + 4 FSM enemies + 1 object)`,
0 WARNING/ERROR; ảnh chụp xác nhận đủ 6 sprite, player dịch phải khi giữ `D` và lên-trái khi
giữ `W` + `←`; resize cửa sổ vẫn sạch validation.

## Mở rộng 6 — Va chạm AABB + AI kẻ địch bằng FSM

Toàn bộ logic game nằm trong **`src/game.h` + `src/game.cpp`** — C++ thuần, không include
Vulkan/GLFW, không gọi API đồ hoạ. `main.cpp` chỉ đọc phím, gọi `updateEnemy()` cho từng
enemy, kiểm tra AABB và in log; `render()` chỉ đọc trạng thái để vẽ.

### AABB collision

```cpp
struct AABB { Vec2 min; Vec2 max; };
AABB makeAABB(Vec2 pos, float scale);   // min = pos - 0.5*scale, max = pos + 0.5*scale
bool overlaps(const AABB& a, const AABB& b);
```

- Mỗi entity có AABB suy từ `pos` + `baseScale` (bỏ qua `rot` ở bước này; `baseScale` thay vì
  `scale` để hộp va chạm không nhấp nhô theo hiệu ứng pulse lúc Attack).
- `overlaps()` là chồng lấn **nghiêm ngặt**: `a.min.x < b.max.x && a.max.x > b.min.x` (và
  tương tự trục y) — hai hộp chỉ chạm cạnh thì không tính.
- Trong `updateGame(dt)`, sau khi cập nhật player và từng enemy:

  ```cpp
  const AABB playerBox = makeAABB(player.pos, player.baseScale);
  const AABB enemyBox  = makeAABB(entity.pos, entity.baseScale);
  if (overlaps(playerBox, enemyBox)) {
      if (!entity.collidingWithPlayer) {
          std::cout << "Hit: player-enemy[" << i << "]\n";
          entity.collidingWithPlayer = true;
      }
  } else {
      entity.collidingWithPlayer = false;
  }
  ```

  Cờ `collidingWithPlayer` là edge-trigger: chỉ in `Hit: player-enemy[i]` **lúc bắt đầu**
  chồng lấn, không spam mỗi frame khi player đứng trong enemy. Bước này chưa đẩy nhau /
  trừ máu — chỉ phát hiện + log.

### Enemy FSM

`enum class EnemyState { Idle, Patrol, Chase, Attack };` — `updateEnemy(enemy, playerPos,
bounds, dt)` chạy trong `updateGame(dt)`, cập nhật `stateTime`, `rot`, chuyển trạng thái rồi
mới thực thi hành vi:

| Trạng thái | Điều kiện chuyển | Hành vi |
|---|---|---|
| `Idle` | `dist ≤ attackRadius` → Attack; `dist ≤ detectRadius` → Chase; `stateTime ≥ idleDuration` → Patrol | Đứng yên tại `home`, `vel = 0` |
| `Patrol` | `dist ≤ attackRadius` → Attack; `dist ≤ detectRadius` → Chase | Đi qua lại giữa `home.x - patrolRange` và `home.x + patrolRange` trên làn `y = home.y`; nếu vừa từ Chase/Attack trở về thì đi bộ về điểm gần nhất trên làn trước |
| `Chase` | `dist ≤ attackRadius` → Attack; `dist > detectRadius` → Patrol | Di chuyển về phía player với `chaseSpeed`, kẹp trong màn hình |
| `Attack` | `dist > detectRadius` → Patrol; `dist > attackRadius` → Chase | Dừng lại (`vel = 0`), `scale = baseScale * (1 + 0.10 * sin(stateTime * 18))` để nhấp nháy |

- Mỗi enemy có tham số riêng: `home` 4 góc, `patrolRange` 0.18–0.20, `patrolSpeed` 0.20–0.28,
  `chaseSpeed` 0.56–0.66, `detectRadius = 1.0`, `attackRadius = 0.55`, `idleDuration`
  0.9 / 1.2 / 1.5 / 1.8 s (lệch nhau để không vào Patrol cùng lúc).
- Ra khỏi `detectRadius` ở Attack/Chase đều quay về `Patrol` (trường hợp Attack → Patrol trực
  tiếp nếu player chạy ra ngoài đủ nhanh, hoặc Attack → Chase → Patrol).
- **Log** (in trong `main.cpp` khi `state` khác trạng thái trước, không in mỗi frame):

  ```
  [FSM] enemy[2]: Patrol -> Chase (dist=0.994211)
  Hit: player-enemy[2]
  [FSM] enemy[2]: Chase -> Attack (dist=0.540552)
  [FSM] enemy[2]: Attack -> Chase (dist=0.546446)
  [FSM] enemy[2]: Chase -> Patrol (dist=1.00513)
  ```

### Quan sát trạng thái bằng tint (push constant 80 byte)

`PushConstants` mở rộng từ 64 lên **80 byte** (`mat4 model` + `vec4 tint`), vẫn < 128 byte;
`CameraUBO` và `model` giữ nguyên:

| Entity / trạng thái | `tint` (r, g, b, a) | Màu hiển thị |
|---|---|---|
| Player, object | (1.00, 1.00, 1.00, 1) | Giữ nguyên màu gốc của texture |
| Enemy `Idle` | (0.50, 0.50, 0.55, 1) | Xám |
| Enemy `Patrol` | (0.35, 0.70, 1.00, 1) | Xanh dương |
| Enemy `Chase` | (1.00, 0.85, 0.20, 1) | Vàng |
| Enemy `Attack` | (1.00, 0.20, 0.15, 1) | Đỏ + scale nhấp nháy |

`sprite.frag` nhận cùng layout push constant với `sprite.vert`:

```glsl
vec3 base = texel.rgb * fragColor;
float grey = dot(base, vec3(0.299, 0.587, 0.114));
vec3 stateColor = clamp(mix(base, vec3(grey), 0.85) * 1.35, 0.0, 1.0) * pc.tint.rgb;
bool tinted = min(pc.tint.r, min(pc.tint.g, pc.tint.b)) < 0.99;  // player/object = trắng
vec3 rgb = tinted ? stateColor : base;
outColor = vec4(rgb, texel.a * pc.tint.a);
```

- Tint được **nhân** vào màu trong fragment shader; enemy được khử màu nền (85%) trước khi
  nhân để 4 màu trạng thái nổi rõ trên texture xanh-tím, còn player/object (`tint` trắng)
  giữ nguyên màu gốc.
- Pipeline layout đổi push constant range thành 80 byte với cả 2 stage
  (`VERTEX_BIT | FRAGMENT_BIT`); `vkCmdPushConstants` truyền `sizeof(PushConstants) = 80`.

### Kiểm chứng

- `run.bat --frames 120`: 0 WARNING/ERROR; log khởi động liệt kê 4 enemy (`state=Idle`,
  `detect=1`, `attack=0.55`, `idle=0.9/1.2/1.5/1.8s`) và các chuyển `Idle -> Patrol`.
- Test điều khiển (giữ phím gửi vào cửa sổ, chụp ảnh + đọc log):
  `Idle -> Patrol` cả 4 enemy; player tới gần góc trên-phải: `enemy[2]: Patrol -> Chase ->
  Attack` kèm `Hit: player-enemy[2]`; chạy xuống góc dưới-trái: `enemy[2]: ... -> Chase ->
  Patrol`, `enemy[3]: Patrol -> Chase -> Attack` kèm `Hit: player-enemy[3]`; chạy lại gần giữa:
  `enemy[3]: ... -> Patrol`, `enemy[2]: Patrol -> Chase` — ảnh chụp khớp màu xám → xanh → vàng
  → đỏ ở từng giai đoạn (Idle/Patrol/Chase/Attack).
- Resize cửa sổ khi đang chạy FSM: `Swapchain recreated for 884x561`, 0 WARNING/ERROR.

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
