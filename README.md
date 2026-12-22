# Vulkan Sprite — Windows 11 + AMD RX 7600

Project C++20/CMake vẽ nhiều sprite có texture bằng Vulkan: bắt đầu từ 10 bước dựng tam giác,
sau đó mở rộng thêm **vertex + index buffer**, **uniform buffer camera + descriptor set**,
**texture + sampler**, **input + vòng lặp game có delta time**, **nhiều sprite + camera +
push constant**, **va chạm AABB + AI kẻ địch bằng FSM**, **nhiều texture bindless
(descriptor indexing)**, **compute shader mô phỏng 16384 particle bằng GPU** và **ray tracing
bằng `VK_KHR_ray_query`** (bóng + ánh sáng 2D đổ từ một đèn quay quanh lên sàn và 6 sprite,
1 ray/pixel) — 1 player điều khiển bằng WASD / mũi tên + 4 enemy có trạng thái
Idle/Patrol/Chase/Attack + 1 object xoay, mỗi loại dùng texture riêng trong một mảng
`sampler2D[]`, cộng thêm đàn particle plasma/ember được compute pipeline độc lập cập nhật
mỗi frame rồi vẽ bằng một instanced draw, và một **BLAS/TLAS** cập nhật mỗi frame để đổ bóng
ray-traced.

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
| Chạy thử | 120 frame + resize cửa sổ + test phím/FSM + visual test 3000 frame, không có thông báo validation nào |
| Nội dung | 6 sprite (1 player + 4 enemy FSM + 1 object), 4 texture riêng 512×512 RGBA (`player.png`, `enemy_idle.png`, `enemy_chase.png`, `obstacle.png`), alpha blend; nền sàn ray-traced đổ bóng + ánh sáng 2D |
| Bindless | Descriptor indexing (`descriptorIndexing`, `runtimeDescriptorArray`, `shaderSampledImageArrayNonUniformIndexing`, `descriptorBindingPartiallyBound`), `sampler2D textures[]` 8 slot (bind 4), `VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT` |
| Camera | 1 `CameraUBO` (`view * projection` 64 byte + `vec4 light` 16 byte = **80 byte**) cập nhật 1 lần/frame, dùng chung cho mọi sprite + particle + background; đèn elip quay quanh trong mặt phẳng chơi |
| Ray tracing | `VK_KHR_ray_query` inline trong `sprite.frag` + `background.frag` (**1 ray/pixel**), bật `VK_KHR_acceleration_structure` + `VK_KHR_ray_query` + `VK_KHR_deferred_host_operations` + `VK_KHR_buffer_device_address` + feature `accelerationStructure`, `rayQuery`, `bufferDeviceAddress`; BLAS = hộp mỏng đơn vị (12 tam giác, 2364 byte), 2 TLAS slot (mỗi frame-in-flight 1 cái, 6 instance, 1816 byte + scratch 1176 byte), rebuild mỗi frame; binding 3 = `VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR` (fragment) |
| Model + tint + texture | Push constant 96 byte (`mat4 model` + `vec4 tint` + `int32_t textureIndex` + 12 byte padding) cho từng sprite, `vkCmdPushConstants` + `vkCmdDrawIndexed` mỗi entity |
| AI / va chạm | 4 enemy FSM Idle/Patrol/Chase/Attack (C++ thuần trong `src/game.cpp`), AABB player–enemy, log `Hit` khi chồng lấn |
| Compute particles | Compute pipeline riêng (`particle.comp`, 256 invocation/workgroup, 64 workgroup/frame), SSBO 16384 × 32 byte = 512 KiB (`HOST_VISIBLE \| DEVICE_LOCAL`), binding 2 (vertex + compute), barrier `COMPUTE → VERTEX`, push constant compute 96 byte |
| Vẽ particle | `particle.vert` + `particle.frag`, 1 instanced draw `vkCmdDraw(4, 16384)` (triangle-strip quad đọc SSBO qua `gl_InstanceIndex`), additive blend, không cần vertex buffer |
| Hiệu năng | Compute dispatch ~0.004 ms/frame (GPU timestamp), 1280×720 ~117–121 FPS kể cả ray query (120 frame: 0.989 s = 121.3 FPS; 3000 frame visual test: avg 0.004 ms, 119.8 FPS) |
| Điều khiển | `WASD` / phím mũi tên di chuyển player, `Esc` thoát; tốc độ tính theo `dt` (giây) |

## Cấu trúc

```
vulkan_and_game/
├── CMakeLists.txt          # link Vulkan + GLFW, compile GLSL bằng glslc (7 shader), copy shader/texture
├── build.bat               # configure + build bằng MSYS2
├── run.bat                 # đặt PATH + VK_LAYER_PATH rồi chạy
├── shaders/
│   ├── sprite.vert         # vertex input (pos/color/uv) + camera UBO (viewProj + light) + push constant; xuất world pos cho ray query
│   ├── sprite.frag         # sample textures[textureIndex] (bindless), tint FSM, ray query 1 tia/pixel tới đèn (bóng + chiếu sáng 2D)
│   ├── background.vert     # full-screen triangle, unproject NDC → world XY trên mặt phẳng z = 0
│   ├── background.frag     # sàn ray-traced: 1 shadow ray/pixel tới đèn qua TLAS, vẽ vùng sáng + bóng đổ
│   ├── particle.comp       # compute: cập nhật pos/vel cho 16384 particle trong SSBO (hút về player, nổ khi Attack, dội biên)
│   ├── particle.vert       # instanced quad: đọc particle SSBO qua gl_InstanceIndex, nhân camera.viewProj
│   └── particle.frag       # đĩa sáng mềm thủ tục (không cần texture), additive blend
├── textures/
│   ├── player.png          # badge "V VULKAN" 512×512 RGBA — player (bindless slot 0)
│   ├── enemy_idle.png      # badge "GUARD" vuông bo góc, xám trung tính — enemy Idle/Patrol (slot 1)
│   ├── enemy_chase.png     # badge "CHASE" tròn, xám trung tính — enemy Chase/Attack (slot 2)
│   ├── obstacle.png        # badge "OBSTACLE" bát giác cam — object xoay (slot 3)
│   └── sprite.png          # texture đơn của Mở rộng 3 (giữ lại trong repo, không còn được load)
├── tools/
│   ├── generate_textures.py # script Pillow tạo 4 texture bindless
│   └── generate_sprite.py   # script Pillow tạo sprite.png (Mở rộng 3)
├── third_party/
│   └── stb_image.h         # load PNG/JPG (public domain)
└── src/
    ├── main.cpp            # toàn bộ 10 bước + 9 phần mở rộng (Vulkan + game loop + compute particles + ray tracing)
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

| Màu enemy | Trạng thái | Texture | Hành vi |
|---|---|---|---|
| Xám | `Idle` | `enemy_idle.png` (GUARD) | Đứng yên tại `home`, sau `idleDuration` (0.9–1.8 s) chuyển sang Patrol |
| Xanh | `Patrol` | `enemy_idle.png` (GUARD) | Đi tuần tra qua lại trên làn `y = home.y`, trong đoạn `home.x ± patrolRange` |
| Vàng | `Chase` | `enemy_chase.png` (CHASE) | Player vào `detectRadius = 1.0` → đuổi theo player |
| Đỏ | `Attack` | `enemy_chase.png` (CHASE) | Player vào `attackRadius = 0.55` → dừng lại, scale nhấp nháy |

Player dùng `player.png` (badge "V VULKAN" nhiều màu), object xoay dùng `obstacle.png`
(bát giác cam có chữ X) — 4 texture khác nhau rõ rệt, chọn qua bindless index (Mở rộng 7).

Đi lại gần enemy để thấy `Patrol → Chase → Attack`, chạy ra xa quá `detectRadius` để thấy nó
quay về `Patrol`. Console in `[FSM] enemy[i]: Old -> New (dist=...)` mỗi lần đổi trạng thái và
`Hit: player-enemy[i]` khi AABB của player chồng lấn enemy (chỉ in lúc bắt đầu va chạm).
Bước này **chưa có phản ứng va chạm** (không đẩy nhau, không mất máu) — chỉ phát hiện và log.

Nền màn hình luôn có **16384 particle** (Mở rộng 8): 60% plasma xanh bị hút xoáy về phía
player rồi "bị hấp thụ" để hồi sinh ở chỗ khác, 40% ember cam trôi tự do; khi enemy ở trạng
thái `Attack`, sóng xung kích đẩy các particle gần đó bật ra ngoài. Particle không ảnh hưởng
va chạm/FSM. Mỗi frame console in `[Particles] frame N: 16384 particles, 64x256 workgroups,
compute dispatch = 0.004 ms (GPU)`; khi thoát in `Particle summary: ...` (avg/min/max dispatch
+ FPS).

Nền màn hình là một **sàn ray-traced** (Mở rộng 9): một đèn điểm màu cam chạy theo quỹ đạo
elip quanh vùng chơi, tạo vùng sáng ấm trên sàn; mỗi sprite (player, 4 enemy, object) là một
hộp mỏng trong **TLAS** nên đổ **bóng ray-traced** sắc nét kéo dài theo hướng ngược với đèn.
Bản thân mỗi sprite cũng được chiếu sáng 2D bằng ray query (mặt hướng về đèn sáng hơn, phần
bị vật khác che chỉ còn ánh sáng môi trường). Log khởi động in `[RT] active mode: ...` và
thông số BLAS/TLAS.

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
rồi với `pc.model` (push constant 96 byte — model của từng sprite, kèm `pc.tint` và
`pc.textureIndex`):
`gl_Position = camera.viewProj * pc.model * vec4(inPosition, 0.0, 1.0)`.
`sprite.frag` sample `textures[nonuniformEXT(pc.textureIndex)]` (set 0, binding 1 — mảng
runtime `sampler2D[]` bindless, xem Mở rộng 7), nhân với màu vertex rồi với `pc.tint.rgb` —
tint trắng cho player/object, tint trạng thái cho enemy. Texture enemy (`enemy_idle.png`,
`enemy_chase.png`) có nền xám trung tính và shader vẫn khử màu trước khi nhân tint để màu
Idle/Patrol/Chase/Attack đọc rõ (xám/xanh/vàng/đỏ).

CMake dùng `glslc`:

```cmake
glslc -fshader-stage=vert --target-env=vulkan1.3 sprite.vert -o sprite.vert.spv
glslc -fshader-stage=frag --target-env=vulkan1.3 sprite.frag -o sprite.frag.spv
# Mở rộng 8 (compute particles):
glslc -fshader-stage=comp --target-env=vulkan1.3 particle.comp -o particle.comp.spv
glslc -fshader-stage=vert --target-env=vulkan1.3 particle.vert -o particle.vert.spv
glslc -fshader-stage=frag --target-env=vulkan1.3 particle.frag -o particle.frag.spv
```

`createGraphicsPipeline()`:

- 2 shader stage, `pName = "main"`.
- Vertex input: 1 binding, stride `sizeof(Vertex)` = 28 byte; 3 attribute
  (`R32G32_SFLOAT` pos, `R32G32B32_SFLOAT` color, `R32G32_SFLOAT` uv).
- Topology `TRIANGLE_LIST`.
- Dynamic state `VIEWPORT` + `SCISSOR` (set lúc record command buffer).
- Không depth/stencil, không cull; **alpha blend bật** (SRC_ALPHA / ONE_MINUS_SRC_ALPHA)
  để góc trong suốt của sprite hiển thị đúng.
- Pipeline layout có 1 descriptor set layout (UBO camera + mảng bindless `sampler2D[8]` +
  SSBO particle ở binding 2) và 1 push constant range:
  `VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT`, offset 0, size
  `sizeof(PushConstants)` = 96 byte (`mat4 model` + `vec4 tint` + `int32_t textureIndex` +
  12 byte padding).

Ngoài ra còn 2 pipeline nữa: `particlePipeline_` (graphics, vẽ particle) và
`computePipeline_` (compute, mô phỏng particle) — xem **Mở rộng 8**.

## Bước 9 — Command buffer + vòng lặp

`recordCommandBuffer()` ghi:

```
barrier WAR (VERTEX -> COMPUTE) cho particle SSBO
bind compute pipeline + descriptor set của frame + push constant compute (96 byte)
vkCmdDispatch(64, 1, 1)            -- particle.comp cập nhật 16384 particle trong SSBO
barrier RAW (COMPUTE -> VERTEX) cho particle SSBO
begin render pass (clear màu nền 0.03, 0.03, 0.05)
bind pipeline sprite
set viewport + scissor theo extent
bind vertex buffer + index buffer (uint32)
bind descriptor set của frame (UBO camera + mảng bindless textures[8] + particle SSBO)
for mỗi entity:
    vkCmdPushConstants(model + tint + textureIndex, 96 byte, VERTEX|FRAGMENT)
    vkCmdDrawIndexed(6 index)
bind particle pipeline + descriptor set của frame
vkCmdDraw(4, 16384)                -- 1 instanced draw: quad 4 đỉnh × 16384 particle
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
  - binding 1: `VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER`, `descriptorCount = kMaxTextures = 8`,
    stage `FRAGMENT` (mảng texture bindless — ban đầu là 1 sampler, nay là runtime array;
    xem Mở rộng 7).
- `createDescriptorPool()`: 2 UBO + `2 × 8 = 16` combined image sampler, `maxSets = 2`.
- `createDescriptorSets()`: cấp 2 set, ghi `VkDescriptorBufferInfo` (binding 0) và mảng
  `VkDescriptorImageInfo` (binding 1) bằng `vkUpdateDescriptorSets`.

`updateCameraUBO(frameIndex)` chạy **đúng 1 lần mỗi frame** trong `render()`, sau
`vkWaitForFences` (lúc đó GPU đã dùng xong UBO của slot này):

```
view       = lookAt(eye = camera_.eye = (0,0,2.4), target = 0, up = (0,1,0))
projection = perspective(camera_.fovYDegrees = 45°, aspect, 0.1, 100)   // Y flip cho Vulkan
viewProj   = projection * view
```

Model của từng sprite nằm trong push constant 96 byte (`PushConstants { Mat4 model; Vec4 tint;
int32_t textureIndex; int32_t padding[3]; }` — `static_assert(sizeof == 96)` — vẫn dưới mức tối
thiểu 128 byte mà Vulkan đảm bảo), được truyền bằng
`vkCmdPushConstants(..., VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
0, 96, &push)` ngay trước `vkCmdDrawIndexed` của sprite đó:

```
model        = T(entity.pos.x, entity.pos.y, 0) * Rz(entity.rot) * S(entity.scale)
tint         = trắng cho player/object, màu trạng thái FSM cho enemy (xem Mở rộng 6)
textureIndex = slot bindless của texture (0..3, xem Mở rộng 7)
```

Ma trận được tự cài đặt trong `src/main.cpp` (không cần GLM): `perspectiveMatrix`,
`lookAtMatrix`, `translationMatrix`, `rotationZMatrix`, `scaleMatrix`, `multiply`.
`aspect` lấy từ `swapchainExtent_` mỗi frame nên resize không làm méo hình.

## Mở rộng 3 — Texture + sampler

Bước này bắt đầu với một ảnh `textures/sprite.png` (512×512 RGBA, có alpha) do
`tools/generate_sprite.py` tạo. Sang **Mở rộng 7**, pipeline nạp texture được tổng quát thành
`createTextures()` → `loadTexture(file)` cho 4 texture (mỗi texture một `VkImage` +
`VkDeviceMemory` + `VkImageView`, dùng chung một `VkSampler`); `sprite.png` vẫn còn trong
`textures/` nhưng không còn được load.

`loadTexture()` (tiền thân là `createTextureImage()` + `createTextureImageView()`):

1. `stbi_load(..., STBI_rgb_alpha)` đọc file thành RGBA8.
2. Staging buffer chứa pixel → `createImage()` với format `VK_FORMAT_R8G8B8A8_SRGB`,
   tiling `OPTIMAL`, usage `TRANSFER_DST | SAMPLED`, memory `DEVICE_LOCAL`.
3. `transitionImageLayout(UNDEFINED → TRANSFER_DST_OPTIMAL)`.
4. `copyBufferToImage()` (`vkCmdCopyBufferToImage`).
5. `transitionImageLayout(TRANSFER_DST_OPTIMAL → SHADER_READ_ONLY_OPTIMAL)`.
6. Tạo `VkImageView` 2D, rồi hủy staging buffer + pixel data (`stbi_image_free`).

`createTextureSampler()` tạo sampler linear filtering, clamp-to-edge, không mipmap
(`minLod = maxLod = 0`) dùng chung cho mọi slot texture.

Các texture + UBO được ghi vào descriptor set ở binding 0/1 (binding 1 là mảng
`VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER` 8 slot, chỉ 4 slot đầu được ghi). Fragment shader
lấy `vec4 texel = texture(textures[nonuniformEXT(pc.textureIndex)], fragTexCoord)`, nhân với
màu vertex rồi nhân với tint trạng thái (`pc.tint`) cho ra sprite có nền trong suốt, đúng
texture và đổi màu theo FSM.

Output (sau Mở rộng 7):

```
Texture sampler created (linear, clamp-to-edge, shared by all textures).
Loading 4 textures for 8 bindless descriptor slots:
  texture[0] player.png (512x512, 4 channels -> R8G8B8A8_SRGB)
  texture[1] enemy_idle.png (512x512, 4 channels -> R8G8B8A8_SRGB)
  texture[2] enemy_chase.png (512x512, 4 channels -> R8G8B8A8_SRGB)
  texture[3] obstacle.png (512x512, 4 channels -> R8G8B8A8_SRGB)
Bindless texture array ready: 4/8 slots bound, 4 slots unbound (PARTIALLY_BOUND_BIT).
Uniform buffers created: 2 x 64 bytes (camera viewProj, 1 update/frame).
Descriptor pool created (2 sets, 16 sampled-image slots).
Descriptor sets written (UBO + 4/8 bindless texture slots per set, 4 left unbound).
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
- **Push constant model + tint + textureIndex**: `recordCommandBuffer()` bind vertex buffer,
  index buffer, descriptor set **một lần**, rồi lặp qua `entities_`:

  ```cpp
  for (const Entity& entity : entities_) {
      PushConstants push{};
      push.model = entityModelMatrix(entity);  // T * Rz * S
      push.tint = entityTint(entity);          // trắng hoặc màu trạng thái FSM
      push.textureIndex = static_cast<int32_t>(entityTextureIndex(entity));  // slot bindless
      vkCmdPushConstants(commandBuffer, pipelineLayout_,
                         VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                         0, sizeof(push), &push);  // 96 byte
      vkCmdDrawIndexed(commandBuffer, 6, 1, 0, 0, 0);
  }
  ```

  Nhờ vậy chỉ tốn 1 descriptor set/frame và 1 UBO camera/frame; model + tint + textureIndex
  của từng sprite không cần cấp buffer hay ghi descriptor riêng.
- **Chưa có** âm thanh/UI/save-load và chưa có phản ứng va chạm (xem Mở rộng 6).
- Validation sạch vì push constant range (96 byte, `VERTEX_BIT | FRAGMENT_BIT`) khớp chính
  xác với `layout(push_constant)` trong cả 2 shader (cùng layout `mat4 model; vec4 tint;
  int textureIndex; int pad0; int pad1; int pad2;`) và `vkCmdPushConstants` được gọi sau khi
  đã bind pipeline + pipeline layout.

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

### Quan sát trạng thái bằng tint (trong push constant 96 byte)

`PushConstants` là **96 byte** (`mat4 model` + `vec4 tint` + `int32_t textureIndex` + 12 byte
padding — xem Mở rộng 7), vẫn < 128 byte; `CameraUBO` và `model` giữ nguyên:

| Entity / trạng thái | Texture (bindless slot) | `tint` (r, g, b, a) | Màu hiển thị |
|---|---|---|---|
| Player | `player.png` (0) | (1.00, 1.00, 1.00, 1) | Giữ nguyên màu gốc của texture |
| Object | `obstacle.png` (3) | (1.00, 1.00, 1.00, 1) | Giữ nguyên màu gốc của texture |
| Enemy `Idle` | `enemy_idle.png` (1) | (0.50, 0.50, 0.55, 1) | Xám |
| Enemy `Patrol` | `enemy_idle.png` (1) | (0.35, 0.70, 1.00, 1) | Xanh dương |
| Enemy `Chase` | `enemy_chase.png` (2) | (1.00, 0.85, 0.20, 1) | Vàng |
| Enemy `Attack` | `enemy_chase.png` (2) | (1.00, 0.20, 0.15, 1) | Đỏ + scale nhấp nháy |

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
  nhân và dùng texture nền xám trung tính (`enemy_idle.png` hình vuông bo góc "GUARD",
  `enemy_chase.png` hình tròn "CHASE") để 4 màu trạng thái nổi rõ, còn player/object
  (`tint` trắng) giữ nguyên màu gốc của `player.png` / `obstacle.png`.
- Pipeline layout dùng push constant range 96 byte với cả 2 stage
  (`VERTEX_BIT | FRAGMENT_BIT`); `vkCmdPushConstants` truyền `sizeof(PushConstants) = 96`.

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

## Mở rộng 7 — Nhiều texture bindless (descriptor indexing)

Thay vì bind cứng 1 `sampler2D` cho cả pipeline, binding 1 của descriptor set trở thành
**mảng runtime `sampler2D textures[]`** (bindless). Mỗi texture nằm ở một slot cố định; khi vẽ
từng entity, `textureIndex` trong push constant chọn slot cần sample. Không cần pipeline hay
descriptor set riêng cho từng texture, và mỗi frame chỉ bind descriptor set **một lần**.
Camera UBO, model matrix, FSM/tint, AABB, resize và input giữ nguyên hành vi.

### Feature cần bật (Vulkan 1.2 descriptor indexing)

`createLogicalDevice()` query `VkPhysicalDeviceVulkan12Features` qua
`vkGetPhysicalDeviceFeatures2()` rồi kiểm tra và bật bằng cách chain vào `pNext` của
`VkDeviceCreateInfo` (`VkPhysicalDeviceFeatures2` → `VkPhysicalDeviceVulkan12Features`,
`pEnabledFeatures = nullptr`):

| Feature | Vì sao cần |
|---|---|
| `descriptorIndexing` | feature gốc của nhóm descriptor indexing |
| `runtimeDescriptorArray` | cho phép `sampler2D textures[]` không khai báo kích thước trong GLSL |
| `shaderSampledImageArrayNonUniformIndexing` | cho phép index sampled image khác nhau giữa các draw/lane (`nonuniformEXT`) |
| `descriptorBindingPartiallyBound` | cho phép slot chưa ghi descriptor (4/8) mà không bị validation báo |

Thiếu bất kỳ feature nào chương trình ném lỗi ngay khi tạo device. Log trên RX 7600:

```
Descriptor indexing (bindless) support:
  descriptorIndexing                        = 1
  runtimeDescriptorArray                    = 1
  shaderSampledImageArrayNonUniformIndexing = 1
  descriptorBindingPartiallyBound           = 1
VkDevice created with VK_KHR_swapchain + descriptor indexing (bindless textures); queues retrieved.
```

### 4 texture + ánh xạ entity

`tools/generate_textures.py` (Pillow + numpy; chạy `python tools\generate_textures.py` để tạo
lại) sinh 4 PNG 512×512 RGBA đã commit sẵn trong `textures/`:

| Slot | File | Hình dáng | Dùng cho | Tint |
|---|---|---|---|---|
| `kTexturePlayer = 0` | `player.png` | badge "V VULKAN" gradient xanh-tím-hồng | player | trắng — giữ nguyên màu |
| `kTextureEnemyIdle = 1` | `enemy_idle.png` | vuông bo góc "GUARD", mặt robot xám trung tính | enemy `Idle`, `Patrol` | xám / xanh dương |
| `kTextureEnemyChase = 2` | `enemy_chase.png` | tròn "CHASE", mặt giận xám trung tính | enemy `Chase`, `Attack` | vàng / đỏ |
| `kTextureObstacle = 3` | `obstacle.png` | bát giác "OBSTACLE" cam, sọc cảnh báo, chữ X | object xoay | trắng — giữ nguyên màu |

Hai texture enemy cố tình gần như đơn sắc (trắng-xám) để khi nhân với tint trạng thái (xem
Mở rộng 6) màu Idle/Patrol/Chase/Attack vẫn đúng và dễ phân biệt; hình vuông vs hình tròn giúp
phân biệt nhóm Idle/Patrol với Chase/Attack ngay cả khi tint thay đổi.
`entityTextureIndex(entity)` trong `main.cpp` trả slot cố định:

```cpp
uint32_t entityTextureIndex(const Entity& entity) {
    switch (entity.kind) {
        case EntityKind::Player: return kTexturePlayer;
        case EntityKind::Enemy:
            return (entity.state == EnemyState::Chase || entity.state == EnemyState::Attack)
                ? kTextureEnemyChase : kTextureEnemyIdle;
        case EntityKind::Object: return kTextureObstacle;
    }
    return kTextureObstacle;
}
```

Khi enemy đổi trạng thái FSM (ví dụ `Patrol -> Chase`), frame sau `textureIndex` đổi từ 1 sang 2
— không cần ghi lại descriptor hay bind lại gì.

### Descriptor set layout + pool + ghi descriptor

- Binding 1: `VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER`, `descriptorCount = kMaxTextures = 8`
  (kích thước tối đa của `textures[]`), stage `FRAGMENT`.
- `VkDescriptorSetLayoutBindingFlagsCreateInfo` gắn cờ
  `VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT` cho binding 1 (`{0, PARTIALLY_BOUND}`) — nhờ vậy
  chỉ cần ghi 4 slot đầu (0..3); 4 slot 4..7 để trống, miễn là không draw nào index vào.
- `createTextures()` gọi `loadTexture(kTextureFiles[t])` cho 4 file; mỗi texture lưu trong
  `std::vector<Texture> textures_` (`VkImage`, `VkDeviceMemory`, `VkImageView`); sampler
  linear/clamp-to-edge tạo một lần trong `createTextureSampler()` và dùng chung.
- `createDescriptorPool()`: mỗi frame-in-flight cấp 1 UBO + 8 combined image sampler →
  `2 × 8 = 16` sampled-image slot.
- `createDescriptorSets()` ghi binding 1 bằng **một** `VkWriteDescriptorSet` với
  `descriptorCount = textures_.size()` (4) và mảng `VkDescriptorImageInfo[4]`, `dstArrayElement = 0`.

```cpp
std::vector<VkDescriptorImageInfo> imageInfos(textures_.size());
for (size_t t = 0; t < textures_.size(); ++t) {
    imageInfos[t].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    imageInfos[t].imageView = textures_[t].view;
    imageInfos[t].sampler = textureSampler_;
}
// ...
writes[1].dstBinding = 1;
writes[1].dstArrayElement = 0;
writes[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
writes[1].descriptorCount = static_cast<uint32_t>(imageInfos.size());  // 4/8 slot
writes[1].pImageInfo = imageInfos.data();
```

Log khởi động:

```
Descriptor set layout created (0: camera UBO, 1: bindless sampler2D[8] runtime array (PARTIALLY_BOUND_BIT), 2: particle SSBO (vertex+compute)).
Graphics pipeline created (push constants: 96-byte model + tint + textureIndex).
Descriptor pool created (2 sets, 16 sampled-image slots, 2 storage-buffer slots).
Descriptor sets written (UBO + 4/8 bindless texture slots + particle SSBO (524288 bytes) per set, 4 texture slots left unbound).
```

(Binding 2 `particle SSBO` và 2 storage-buffer slot được thêm ở Mở rộng 8; phần bindless
texture ở binding 1 không đổi.)

### Push constant 96 byte + shader

`PushConstants` mở rộng từ 80 → **96 byte** (bội số 16, vẫn < 128 byte):

| Offset | Kích thước | Trường |
|---|---|---|
| 0 | 64 | `Mat4 model` |
| 64 | 16 | `Vec4 tint` |
| 80 | 4 | `int32_t textureIndex` |
| 84 | 12 | `int32_t padding[3]` (căn 16 byte) |

`static_assert` kiểm tra `sizeof == 96`, `alignof == 16`, `offsetof(tint) == 64`,
`offsetof(textureIndex) == 80`. Cả 2 shader khai báo cùng block:

```glsl
layout(push_constant) uniform PushConstants {
    mat4 model;
    vec4 tint;
    int textureIndex;
    int pad0;
    int pad1;
    int pad2;
} pc;
```

`sprite.frag`:

```glsl
#version 450
#extension GL_EXT_nonuniform_qualifier : enable
// ...
layout(set = 0, binding = 1) uniform sampler2D textures[];  // runtime array, 8 slot
// ...
vec4 texel = texture(textures[nonuniformEXT(pc.textureIndex)], fragTexCoord);
```

`nonuniformEXT()` đánh dấu index là non-uniform (theo yêu cầu của
`shaderSampledImageArrayNonUniformIndexing`); glslc sinh `OpCapability RuntimeDescriptorArray`,
`OpCapability SampledImageArrayNonUniformIndexing` và `GL_EXT_nonuniform_qualifier`. Vertex
shader chỉ thêm `textureIndex` + padding vào block push constant, không đổi gì khác.

Trong `recordCommandBuffer()`, vẫn bind descriptor set 1 lần/frame rồi mỗi entity:

```cpp
PushConstants push{};
push.model = entityModelMatrix(entity);
push.tint = entityTint(entity);
push.textureIndex = static_cast<int32_t>(entityTextureIndex(entity));
vkCmdPushConstants(commandBuffer, pipelineLayout_,
                   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                   0, sizeof(push), &push);  // 96 byte
vkCmdDrawIndexed(commandBuffer, static_cast<uint32_t>(indices_.size()), 1, 0, 0, 0);
```

### Kiểm chứng

- `build.bat`: build sạch, 0 warning (GCC `-Wall -Wextra`).
- `run.bat --frames 120`: exit 0, **0** dòng `[Vulkan WARNING/ERROR]`; log in đủ 4 feature
  descriptor indexing = 1, `texture[0..3]` load đúng 512×512 RGBA, `4/8 slots bound`,
  `Descriptor sets written (UBO + 4/8 bindless texture slots per set, 4 left unbound)`.
- Resize cửa sổ (300 frame ẩn, đổi sang 900×600): `Swapchain recreated for 884x561` (2 lần),
  0 WARNING/ERROR — descriptor set bindless không cần tạo lại khi resize.
- Test phím + chụp ảnh (3000 frame, cùng kịch bản Mở rộng 6): log FSM/AABB giống bước 3
  (`Idle -> Patrol` ×4, enemy[2]/enemy[3] `Patrol -> Chase -> Attack -> Chase -> Patrol`,
  `Hit: player-enemy[2]`, `Hit: player-enemy[3]`); ảnh chụp xác nhận **4 texture khác nhau**:
  player badge "V VULKAN" nhiều màu, enemy `Idle` = GUARD vuông xám, `Patrol` = GUARD vuông
  xanh dương, `Chase` = CHASE tròn vàng, `Attack` = CHASE tròn đỏ (scale nhấp nháy), object =
  bát giác OBSTACLE cam xoay; 0 WARNING/ERROR.

### Ghi chú / giới hạn

- `kMaxTextures = 8` là kích thước mảng descriptor; muốn thêm texture chỉ cần thêm file vào
  `kTextureFiles`, tăng `kTextureCount` (và slot tương ứng) — không cần sửa shader hay pipeline.
- Chưa dùng `VK_EXT_descriptor_buffer`, chưa có mipmap/array texture/sampler riêng cho từng
  texture; tất cả dùng chung 1 sampler và 1 descriptor set/frame như trước.
- `textures/sprite.png` + `tools/generate_sprite.py` của Mở rộng 3 vẫn giữ trong repo làm lịch
  sử; runtime hiện chỉ load 4 texture bindless nêu trên.

---

## Mở rộng 8 — Compute Shader: mô phỏng particle bằng GPU

Thêm một **compute pipeline độc lập** (`computePipeline_`) mô phỏng **16384 particle** trên
GPU mỗi frame. Toàn bộ trạng thái particle nằm trong một **SSBO** (binding 2, 512 KiB):
compute shader `particle.comp` đọc/ghi SSBO để cập nhật vị trí + vận tốc theo `dt`, sau đó
một **graphics pipeline riêng** (`particlePipeline_`, `particle.vert` + `particle.frag`) đọc
cùng SSBO và vẽ tất cả particle bằng **một instanced draw duy nhất**
`vkCmdDraw(4, 16384)` — không cần vertex buffer, không cần upload lại gì từ CPU. 6 entity,
FSM, AABB, 4 texture bindless, camera UBO, push constant 96 byte của sprite và resize giữ
nguyên hành vi.

Luồng một frame (tất cả trong cùng command buffer, cùng queue graphics+compute):

```
recordCommandBuffer(frameIndex):
    barrier WAR  VERTEX  -> COMPUTE  (SSBO read -> SSBO write)
    timestamp start
    bind compute pipeline + descriptorSets_[frameIndex] + push constant compute (96 B)
    vkCmdDispatch(64, 1, 1)                  -- 64 workgroup × 256 invocation = 16384 particle
    timestamp end
    barrier RAW  COMPUTE -> VERTEX   (SSBO write -> SSBO read)
    render pass:
        vẽ 6 sprite như cũ (bindless)
        bind particlePipeline_ + descriptorSets_[frameIndex]
        vkCmdDraw(4, 16384)                  -- 16384 instance × quad 4 đỉnh (triangle strip)
    end render pass
```

### SSBO particle (16384 × 32 byte)

Chọn **16384** particle (mức cao nhất trong yêu cầu 8192 hoặc 16384); mỗi particle 32 byte
(`std430`, `vec4`-friendly):

```cpp
constexpr uint32_t kParticleCount = 16384;
constexpr uint32_t kParticleWorkgroupSize = 256;
constexpr uint32_t kParticleWorkgroups = (kParticleCount + kParticleWorkgroupSize - 1) / 256;  // 64
constexpr uint32_t kMaxAttackSources = 4;  // 4 enemy FSM (entities_[1..4])

struct Particle {
    Vec2 pos;    // offset 0:  world position trên mặt phẳng z = 0
    Vec2 vel;    // offset 8:  world velocity (units / second)
    float life;  // offset 16: số giây còn lại; <= 0 thì hồi sinh
    float seed;  // offset 20: random [0, 1) cố định cho từng particle
    float size;  // offset 24: nửa cạnh quad (world units)
    float type;  // offset 28: 0 = plasma (bị hút về player), 1 = ember (trôi tự do)
};
static_assert(sizeof(Particle) == 32, ...);
static_assert(offsetof(Particle, life) == 16, ...);
static_assert(offsetof(Particle, type) == 28, ...);
```

`createParticleBuffer()` (gọi trong `initVulkan()` trước `createDescriptorSets()`):

- `VkBuffer` usage `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT`, size `16384 × 32 = 524288` byte.
- Cấp phát memory ưu tiên `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` (trên RX 7600 có
  ReBAR nên tìm thấy ngay memory type này — particle nằm trong VRAM mà CPU vẫn map được để
  upload lần đầu); nếu GPU không có memory type đó thì fallback `HOST_VISIBLE | HOST_COHERENT`.
  `tryFindMemoryType()` trả `std::optional`, `findMemoryType()` gọi lại nó và ném lỗi nếu không có.
- Sinh dữ liệu ban đầu bằng `std::mt19937(0x5EED2026)` (cố định, chạy lại ra cùng ảnh):
  `type = (i % 5 < 3) ? plasma : ember` → **9831 plasma + 6553 ember**; `seed`, `size`
  (plasma 0.0055–0.0105, ember 0.0065–0.0130), `pos` rải trong 93% khung nhìn, `life` ngẫu
  nhiên (0.4 → 5.5 s plasma / 7.0 s ember), `vel` hướng ngẫu nhiên tốc độ nhỏ.
- Upload lần đầu: `vkMapMemory` → `std::memcpy` 524288 byte → `vkUnmapMemory`; sau đó GPU
  toàn quyền sở hữu buffer (CPU không ghi thêm).

Log khởi động:

```
Particle SSBO created: 16384 particles x 32 bytes = 524288 bytes (9831 plasma + 6553 embers), memory = HOST_VISIBLE | HOST_COHERENT | DEVICE_LOCAL; initial upload 524288 bytes via vkMapMemory.
```

### Compute shader `particle.comp`

- `layout(local_size_x = 256) in;` → mỗi invocation xử lý một particle: `index = gl_GlobalInvocationID.x`,
  `vkCmdDispatch(64, 1, 1)` phủ đủ 16384 particle.
- SSBO khai báo `layout(std430, set = 0, binding = 2) buffer ParticleBuffer { Particle particles[]; };`
  (mảng runtime, kích thước thật lấy từ descriptor buffer range 524288 byte).
- Push constant compute **96 byte** (`ComputePushConstants`), CPU điền mỗi frame từ trạng thái
  game thật trong `recordCommandBuffer()`:

| Offset | Kích thước | Trường | Ý nghĩa |
|---|---|---|---|
| 0 | 16 | `vec4 player` | `xy` = vị trí player, `z` = `dt` (giây), `w` = `simulationTime_` (thời gian tích lũy) |
| 16 | 16 | `vec4 bounds` | `xy` = nửa chiều rộng / nửa chiều cao khung nhìn (`viewBounds()`) |
| 32 | 64 | `vec4 attacks[4]` | mỗi enemy: `xy` = vị trí, `z` = 1 nếu `state == Attack`, `w` = `pulse = 0.55 + 0.45·sin(stateTime·18)` (cùng nhịp với scale nhấp nháy của enemy) |

  Enemy không ở `Attack` để `0` (zero-initialized). `static_assert` kiểm tra `sizeof == 96`,
  `alignof == 16`, `offsetof(bounds) == 16`, `offsetof(attacks) == 32`.

Vật lý mỗi particle (bán ngầm định, `dt = clamp(pc.player.z, 0, 0.1)`):

| Loại | Lực / hành vi |
|---|---|
| Plasma (`type < 0.5`) | Hút về player: `pull = 0.90 · d / (d² + 0.08)` (lõi mềm, không nổ tung khi tới sát) + lực tiếp tuyến `kSwirl = 0.75` tạo xoắn ốc; vào trong `kAbsorbRadius = 0.17` thì `life = 0` (bị player hấp thụ → hồi sinh) |
| Ember (`type >= 0.5`) | Trôi theo flow field `sin/cos` phụ thuộc thời gian + `seed` (biên độ `kDrift = 0.16`) và lực nâng nhẹ `+0.03` |
| Enemy `Attack` | Sóng xung kích hướng tâm từ enemy: trong bán kính `kBurstRadius = 0.78`, `acc += n · 17.0 · (1 − d/R)² · pulse` — particle gần enemy bị đẩy bật ra, falloff bậc hai, cường độ theo nhịp `pulse` |
| Chung | `vel += acc·dt`; giảm chấn `vel *= exp(−k·dt)` (`kDampPlasma = 1.10`, `kDampEmber = 0.35`); giới hạn tốc độ `kMaxSpeed = 2.6`; `pos += vel·dt` |
| Biên màn hình | Clamp `pos` vào `±(halfSize − 0.015)` và dội vận tốc `vel = ∓|vel|·0.68` (bounce) |
| Hết `life` | Hồi sinh: random PCG (`pcg()`) từ `seed ^ uint(t·997) ^ index`; vị trí mới trong 93% khung nhìn (tránh vùng bán kính 0.28 quanh player), vận tốc ban đầu hướng về player + tiếp tuyến (plasma) hoặc hướng ngẫu nhiên (ember), `life` mới 1.8 → 5.5/7.0 s |

Kết quả ghi lại `particles[index] = p;`. Logic hồi sinh nằm ngay trong shader nên không cần
CPU đọc/ghi SSBO sau lần upload đầu.

### Descriptor binding 2 + pipeline layout + pipeline

- **Descriptor set layout** (dùng chung cho cả 3 pipeline) thêm binding 2:
  `VK_DESCRIPTOR_TYPE_STORAGE_BUFFER`, `descriptorCount = 1`, stage
  `VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT` (vertex đọc, compute ghi).
  `bindingFlags = {0, PARTIALLY_BOUND, 0}`; `bindingCount = 3`.
- **Descriptor pool**: thêm `kMaxFramesInFlight = 2` slot `VK_DESCRIPTOR_TYPE_STORAGE_BUFFER`.
- **`createDescriptorSets()`**: mỗi set ghi thêm 1 `VkWriteDescriptorSet` cho binding 2 với
  `VkDescriptorBufferInfo{particleBuffer_, 0, 524288}` — cả 2 set cùng trỏ vào **một** SSBO
  duy nhất (an toàn vì mọi truy cập được barrier tuần tự hóa trên cùng một queue).
- **`createComputePipeline()`** (gọi 1 lần trong `initVulkan()`): nạp `shaders/particle.comp.spv`,
  tạo `computePipelineLayout_` = `descriptorSetLayout_` + 1 push constant range
  `VK_SHADER_STAGE_COMPUTE_BIT`, offset 0, size 96 byte; `vkCreateComputePipelines`.
- **`createParticlePipeline()`** (gọi trong `initVulkan()` và cả trong `recreateSwapchain()`
  vì gắn với `renderPass_`): nạp `particle.vert.spv` + `particle.frag.spv`; **không** có
  vertex binding/attribute; topology `TRIANGLE_STRIP`; dynamic state `VIEWPORT + SCISSOR`;
  cull none; **additive blending** (`ONE, ONE` cho cả color và alpha) để particle cộng sáng
  lên trên sprite đã vẽ; `particlePipelineLayout_` = `descriptorSetLayout_` (không push constant).

Queue: dùng chung **queue family 0** (flags `GRAPHICS|COMPUTE|TRANSFER|SPARSE`, present = yes)
và cùng `graphicsQueue_`; compute + graphics nằm chung 1 `vkQueueSubmit` mỗi frame nên không
cần semaphore phụ hay queue riêng.

### Đồng bộ: barrier + đo thời gian bằng GPU timestamp

Trong `recordCommandBuffer()` (trước `vkCmdBeginRenderPass`):

```cpp
// WAR: frame trước (vertex shader) đọc SSBO xong mới cho compute frame này ghi đè.
vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, ...);  // SHADER_READ -> SHADER_WRITE
// timestamp start (COMPUTE_SHADER) -> bind compute -> push constants -> vkCmdDispatch(64,1,1) -> timestamp end
// RAW: compute ghi SSBO xong thì vertex shader mới được đọc.
vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_PIPELINE_STAGE_VERTEX_SHADER_BIT, 0, ...);  // SHADER_WRITE -> SHADER_READ
```

- Cả 2 barrier là `VkMemoryBarrier` (`srcAccessMask`/`dstAccessMask` `SHADER_WRITE` ↔
  `SHADER_READ`); barrier WAR cần thiết vì frame N+1 dùng lại đúng SSBO đó. Trên thực tế
  fence/frame-in-flight đã chờ frame trước xong trước khi record, nhưng barrier vẫn được ghi
  để đúng chuẩn trong cùng command buffer.
- **Đo thời gian dispatch mỗi frame**: `createTimestampQueryPool()` tạo `VkQueryPool`
  `VK_QUERY_TYPE_TIMESTAMP` với `2 × kMaxFramesInFlight = 4` query (2 mốc/frame slot).
  Trước/sau `vkCmdDispatch` ghi `vkCmdWriteTimestamp` ở stage `COMPUTE_SHADER`; đầu mỗi frame
  `render()` gọi `collectParticleTiming(currentFrame_)` **sau** `vkWaitForFences` để đọc kết
  quả của frame trước dùng slot đó (`vkGetQueryPoolResults`, `VK_QUERY_RESULT_64_BIT`), đổi ra
  ms bằng `limits.timestampPeriod` (RX 7600: 10 ns/tick, 64 valid bits). Cuối chương trình,
  sau `vkDeviceWaitIdle`, đọc nốt 2 slot còn lại rồi in tổng kết. Nếu queue không hỗ trợ
  timestamp (`timestampValidBits == 0`) thì bỏ qua đo và vẫn chạy bình thường.

Log mỗi frame + tổng kết (chạy `run.bat --frames 120`):

```
[Particles] frame 1: 16384 particles, 64x256 workgroups, compute dispatch = 0.033 ms (GPU)
[Particles] frame 2: 16384 particles, 64x256 workgroups, compute dispatch = 0.004 ms (GPU)
...
[Particles] frame 120: 16384 particles, 64x256 workgroups, compute dispatch = 0.004 ms (GPU)
Particle summary: 16384 particles, 120 frames, 120 GPU timer samples, compute dispatch avg 0.004 ms (min 0.003 ms, max 0.033 ms); wall 0.990 s = 121.3 FPS.
```

(Frame 1 = 0.033 ms là outlier lúc pipeline vừa "nóng"; các frame sau ổn định 0.003–0.004 ms.)

### Vẽ particle: instanced draw + additive blend

`particle.vert`:

```glsl
layout(std430, set = 0, binding = 2) readonly buffer ParticleBuffer { Particle particles[]; } particleBuffer;
// ...
const Particle p = particleBuffer.particles[gl_InstanceIndex];
// gl_VertexIndex 0..3 -> góc (-1,-1) (1,-1) (-1,1) (1,1) của triangle strip
const vec2 corner = vec2(float(gl_VertexIndex & 1u), float((gl_VertexIndex >> 1u) & 1u)) * 2.0 - 1.0;
gl_Position = camera.viewProj * vec4(p.pos + corner * p.size, 0.0, 1.0);
```

- **Không có vertex buffer**: 4 đỉnh của quad sinh từ `gl_VertexIndex`, mỗi instance là 1
  particle lấy từ SSBO theo `gl_InstanceIndex`; 1 lệnh duy nhất `vkCmdDraw(cmd, 4, 16384, 0, 0)`
  (đặt sau vòng lặp 6 sprite, bind `particlePipeline_` + `descriptorSets_[frameIndex]`).
- Màu trong vertex shader: plasma **cyan → tím** (`mix` theo `seed`), ember **hổ phách → cam**;
  alpha mờ dần khi `life` gần hết (`smoothstep(0.0, 0.55, life)`) và sáng hơn khi tốc độ cao
  (lúc bị sóng Attack đẩy bật ra).
- `particle.frag`: đĩa sáng thủ tục không cần texture — `r2 = dot(fragUV, fragUV)`, `glow =
  (1−r2)²`, `core = smoothstep(0.30, 0.0, r2)`, nhân hệ số `inside = (r2 < 1) ? 1 : 0` thay vì
  `discard`. Lý do: `discard` làm `glslc --target-env=vulkan1.3` sinh capability
  `DemoteToHelperInvocation` (đòi bật `VkPhysicalDeviceVulkan13Features::shaderDemoteToHelperInvocation`,
  validation báo lỗi); với additive blend (`ONE, ONE`) thì fragment ngoài hình tròn xuất
  `vec4(0)` tương đương hoàn toàn mà không cần feature đó.
- Vẽ particle **sau** sprite + additive blend nên particle nào cũng cộng sáng lên sprite/thứ
  tự vẽ không quan trọng — không cần depth buffer hay sort.

### Kiểm chứng

- `build.bat`: build sạch, **0 warning** (GCC `-Wall -Wextra`); 5 shader SPIR-V được compile
  (`sprite.vert/frag`, `particle.comp/vert/frag`).
- `run.bat --frames 120`: exit 0, **0** dòng `[Vulkan WARNING/ERROR]`; log đủ
  `Particle graphics pipeline created ...`, `Compute pipeline created (particle.comp: 256
  invocations/workgroup, 64 workgroups/frame, 96-byte push constants, same graphics+compute queue family)`,
  `Particle SSBO created: 16384 particles x 32 bytes = 524288 bytes (9831 plasma + 6553 embers),
  memory = HOST_VISIBLE | HOST_COHERENT | DEVICE_LOCAL`, `Timestamp query pool created (4 queries,
  64 valid bits, timestampPeriod = 10 ns/tick)`; 120 dòng `[Particles] frame ...` với
  dispatch **trung bình 0.004 ms** (min 0.003, max 0.033 — frame đầu); tổng kết 120 samples,
  wall 0.990 s = **121.3 FPS**; log FSM/AABB bình thường.
- Resize cửa sổ (300 frame ẩn, đổi sang 900×600): `Swapchain recreated for 884x561` (2 lần),
  0 WARNING/ERROR, 300 samples, avg 0.004 ms, 2.519 s = 119.1 FPS — `particlePipeline_` được
  tạo lại cùng swapchain, compute pipeline/SSBO/query pool giữ nguyên.
- Visual test 3000 frame (cùng kịch bản WASD + chụp ảnh của Mở rộng 6/7): 0 WARNING/ERROR,
  log FSM/Hit giống hệt bước 4 (`Idle -> Patrol` ×4, enemy[2]/enemy[3] `Patrol -> Chase ->
  Attack -> Chase -> Patrol`, `Hit: player-enemy[2]`, `Hit: player-enemy[3]`), 3000 dòng
  `[Particles]`, tổng kết avg **0.004 ms** (min 0.003, max 0.027), 3000 frame / 25.055 s =
  **119.7 FPS**. Ảnh chụp xác nhận: lúc đầu particle rải đều khắp nền; sau ~2.5 s plasma hội
  tụ thành vòng xoáy quanh player trong khi ember trôi rải rác; khi player chạy lên góc phải
  thì dòng particle bám theo và vùng quanh enemy `Attack` (đỏ) bị sóng xung kích đẩy bật ra;
  sprite/4 texture bindless/FSM màu sắc không đổi.
- Hiệu năng: compute chỉ ~0.004 ms/frame trên RX 7600 nên không thấy tụt FPS (120→119.7 FPS
  giữa 120 frame và 3000 frame, không có frame nào tụt bất thường).

### Ghi chú / giới hạn

- Chọn 16384 particle (8192 cũng chạy tốt — chỉ cần đổi `kParticleCount`, `kParticleWorkgroups`
  tự tính lại; SSBO 256 KiB). Toàn bộ mô phỏng nằm trên GPU: sau lần upload đầu CPU không
  đọc/ghi SSBO, chỉ đẩy 96 byte push constant mỗi frame.
- Đây là particle trang trí (không va chạm với player/enemy/object, không ảnh hưởng FSM hay
  AABB); hồi sinh dùng random PCG ngay trong shader, không cần bảng particle chết trên CPU.
- Dùng chung queue family với graphics (đúng yêu cầu "nếu tiện"), chưa tách queue compute
  riêng hay dùng timeline semaphore; timestamp đo trên chính queue đó.
- Không có depth test/sort; additive blend + vẽ sau sprite đủ đẹp và đúng thứ tự hình ảnh.
- Muốn tăng/giảm mật độ hoặc lực: sửa `kParticleCount` (CPU + log) và các hằng số
  `kAttract`, `kSwirl`, `kBurstForce`, `kBurstRadius`, `kMaxSpeed`, `kDamp*` trong
  `particle.comp`; khẩu vị màu nằm trong `particle.vert`.

---

## Mở rộng 9 — Ray Tracing (`VK_KHR_ray_query`): bóng và ánh sáng 2D

Bước này thêm **ray tracing inline bằng `VK_KHR_ray_query`** (không cần ray tracing pipeline /
shader binding table) để đổ **bóng ray-traced** và **chiếu sáng 2D** cho đúng 6 entity hiện có
(1 player + 4 enemy + 1 object) trên nền sàn. Mỗi fragment của sàn và của sprite bắn **đúng 1
tia** tới một đèn điểm màu cam đang quay quanh vùng chơi; rasterization, bindless textures,
compute particle, FSM/AABB, input và resize giữ nguyên.

### Bước 0 — Kiểm tra khả năng RT trước khi sửa code

Đã chạy một probe độc lập (`vkGetPhysicalDeviceFeatures2` + `vkEnumerateDeviceExtensionProperties`
+ `vkGetDeviceProcAddr`, không đụng tới project) và log kết quả trên máy này:

| Hạng mục | Kết quả |
|---|---|
| Header (`vulkan_core.h`, `VK_HEADER_VERSION = 370`) | Có đủ macro + prototype cho `VK_KHR_acceleration_structure`, `VK_KHR_ray_query`, `VK_KHR_ray_tracing_pipeline`, `VK_KHR_deferred_host_operations` |
| Loader / device | Loader 1.4.363, AMD Radeon RX 7600 API 1.4.367, 226 device extension |
| Extension | `VK_KHR_acceleration_structure` ✓, `VK_KHR_ray_query` ✓, `VK_KHR_ray_tracing_pipeline` ✓, `VK_KHR_deferred_host_operations` ✓, `VK_KHR_buffer_device_address` ✓ |
| Feature | `accelerationStructure = 1`, `rayQuery = 1`, `rayTracingPipeline = 1`, `bufferDeviceAddress = 1`, `descriptorBindingAccelerationStructureUpdateAfterBind = 1`, `rayTraversalPrimitiveCulling = 1` |
| AS properties | `maxGeometryCount = 16777216`, `maxInstanceCount = 16777216`, `maxPrimitiveCount = 536870912`, `minAccelerationStructureScratchOffsetAlignment = 256`, queue family 0 (graphics+compute+transfer) có 8 queue |
| Hàm RT qua `vkGetDeviceProcAddr` | **0 hàm thiếu**: `vkCreateAccelerationStructureKHR`, `vkDestroyAccelerationStructureKHR`, `vkGetAccelerationStructureBuildSizesKHR`, `vkCmdBuildAccelerationStructuresKHR`, `vkGetAccelerationStructureDeviceAddressKHR`, `vkGetBufferDeviceAddress`, `vkCreateRayTracingPipelinesKHR`, `vkCmdTraceRaysKHR`, … |
| Logical device thử với 5 extension RT | `vkCreateDevice` → `VK_SUCCESS (0)` |
| Kết luận | `RAY_TRACING_AVAILABLE=YES` → đủ điều kiện triển khai |

Trong app (`createLogicalDevice()`), nếu thiếu bất kỳ extension/feature nào ở trên thì chương
trình ném lỗi rõ ràng (`Device does not support VK_KHR_ray_query ...`) thay vì chạy tiếp sai.

### Extension, feature và hàm RT trong `src/main.cpp`

- Bật 4 extension lúc tạo device: `VK_KHR_acceleration_structure`, `VK_KHR_ray_query`,
  `VK_KHR_deferred_host_operations`, `VK_KHR_buffer_device_address` (giữ `VK_KHR_swapchain`).
- Chuỗi feature qua `pNext`: `VkPhysicalDeviceFeatures2` → `VkPhysicalDeviceVulkan12Features`
  (`descriptorIndexing`, `runtimeDescriptorArray`, `shaderSampledImageArrayNonUniformIndexing`,
  `descriptorBindingPartiallyBound`, **`bufferDeviceAddress`**) → `VkPhysicalDeviceRayQueryFeaturesKHR`
  (`rayQuery = VK_TRUE`) → `VkPhysicalDeviceAccelerationStructureFeaturesKHR`
  (`accelerationStructure = VK_TRUE`). Feature `rayTracingPipeline` cũng có trên RX 7600
  nhưng **không bật** vì không dùng.
- Các hàm RT được resolve động qua `vkGetDeviceProcAddr` trong `loadRayTracingFunctions()`
  (`RayTracingFunctions rt_`), không link tĩnh vào import library của loader; app cũng log
  luôn `vkCreateRayTracingPipelinesKHR / vkCmdTraceRaysKHR = available (unused)`.
- Log khởi động:

```
Ray tracing support (VK_KHR_ray_query):
  VK_KHR_acceleration_structure        = 1
  VK_KHR_ray_query                     = 1
  VK_KHR_deferred_host_operations      = 1
  VK_KHR_buffer_device_address         = 1
  accelerationStructure (feature)      = 1
  rayQuery (feature)                   = 1
  bufferDeviceAddress (Vulkan 1.2)     = 1
  rayTracingPipeline (feature)         = 1 (not required: inline ray query path)
...
Ray tracing functions via vkGetDeviceProcAddr:
  vkCreateAccelerationStructureKHR        = 1
  vkCmdBuildAccelerationStructuresKHR     = 1
  vkGetAccelerationStructureBuildSizesKHR = 1
  vkGetAccelerationStructureDeviceAddressKHR = 1
  vkGetBufferDeviceAddress                = 1
```

### BLAS + TLAS: hộp mỏng cho sprite, 2 slot theo frame-in-flight

- **BLAS** (`blas_`, tạo 1 lần trong `createRayTracingAccelerationStructures()`):
  một **hộp đơn vị `[-0.5, 0.5]³`** gồm 6 mặt × 4 đỉnh = 24 đỉnh, 12 tam giác
  (`kRtBoxVertices` / `kRtBoxIndices`, winding CCW nhìn từ ngoài → pháp tuyến hướng ra ngoài).
  Dùng hộp mỏng thay vì quad phẳng vì quad nằm trong mặt phẳng `z = 0` sẽ không cắt được tia
  cũng nằm trong `z = 0`; hộp dày `kRtBoxThickness = 0.12` (bán kính ±0.06 quanh `z = 0`) vẫn
  giữ đúng footprint/xoay/scale của sprite. Vertex/index buffer là host-visible coherent
  (`ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | SHADER_DEVICE_ADDRESS_BIT`),
  upload 1 lần rồi build bằng `vkCmdBuildAccelerationStructuresKHR` trong một-time command
  buffer. Kích thước thực tế trên RX 7600: **2364 byte**, scratch **2176 byte**.
- **TLAS**: `tlasSlots_[kMaxFramesInFlight]` — mỗi frame-in-flight có **một TLAS riêng**
  (`1816 byte`, scratch `1176 byte`, scratch căn lên bội số `minAccelerationStructureScratchOffsetAlignment
  = 256 byte`), instance buffer host-visible coherent (`6 × sizeof(VkAccelerationStructureInstanceKHR)`),
  và TLAS storage device-local. Tổng VRAM cho toàn bộ RT chỉ vài KiB.
- **`updateTlasInstances(frameIndex)`**: mỗi frame ghi lại đủ **6 instance** (entities_[0..5])
  từ `entityModelMatrix(entity)` (T·Rz·S) — ma trận `Mat4` column-major được chuyển sang
  `VkTransformMatrixKHR` row-major 3×4 (`matrix[row][col] = model.m[col][row]`), hàng Z được
  thay bằng `(0, 0, kRtBoxThickness, 0)` để giữ độ dày cố định; `instanceCustomIndex = i`,
  `mask = 0xFF`, `flags = VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR`,
  `accelerationStructureReference = blasAddress_`.
- **Rebuild mỗi frame** (không refit): gọi trong `recordCommandBuffer()` sau khi fence của slot
  đã được chờ (an toàn ghi đè instance buffer + TLAS của slot đó), bằng
  `vkCmdBuildAccelerationStructuresKHR(commandBuffer, 1, &tlasBuild, tlasRanges)` với
  `VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR`, `VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR`,
  `primitiveCount = 6`. Ngay sau đó là barrier:

```cpp
VkMemoryBarrier asBarrier{};
asBarrier.srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
asBarrier.dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR;
vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &asBarrier, 0, nullptr, 0, nullptr);
```

- Log khởi động:

```
Ray tracing acceleration structures created:
  BLAS: unit thin box (sprite quad extruded, 12 triangles, 24 vertices), 2364 bytes, scratch 2176 bytes, deviceAddress = 0x205360000
  TLAS: 2 slots (1 per frame in flight), 6 instances each, 1816 bytes each, scratch 1176 bytes each, rebuilt every frame
  scratch offset alignment = 256 bytes
[RT] active mode: VK_KHR_ray_query (inline ray query in fragment shaders, 1 ray/pixel, no ray tracing pipeline):
     sprite.frag     -> per-pixel shadow ray + 2D direct lighting toward the orbiting light
     background.frag -> per-pixel shadow ray on the floor (6 sprite boxes in the TLAS)
```

### Descriptor binding 3 (TLAS) + `CameraUBO` có đèn quay quanh

- **Descriptor set layout** thêm binding 3: `VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR`,
  `descriptorCount = 1`, stage `VK_SHADER_STAGE_FRAGMENT_BIT` (chỉ fragment shader dùng ray
  query). `bindingCount = 4`, `bindingFlags = {0, PARTIALLY_BOUND_BIT, 0, 0}`. Binding 0
  (camera UBO) đổi stage thành `VERTEX | FRAGMENT` vì `sprite.frag`/`background.frag` đọc
  `camera.light`.
- **Descriptor pool**: thêm `kMaxFramesInFlight = 2` slot `VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR`.
- **`createDescriptorSets()`**: mỗi set ghi thêm `VkWriteDescriptorSet` cho binding 3 với
  `pNext = &VkWriteDescriptorSetAccelerationStructureKHR{1, &tlasSlots_[i].tlas}` — set của
  frame slot nào trỏ đúng TLAS của slot đó (cùng command buffer build TLAS rồi mới bind set).
- **`CameraUBO`** mở rộng từ 64 lên **80 byte**: `mat4 viewProj` (offset 0) + `vec4 light`
  (offset 64): `xy` = vị trí đèn trong mặt phẳng `z = 0`, `z` = intensity, `w` = `simulationTime_`.
  `static_assert(sizeof == 80)`, `offsetof(light) == 64`. `particle.vert`, `sprite.vert`,
  `sprite.frag`, `background.vert`, `background.frag` đều khai báo block GLSL 80 byte này.
- **Đèn quay quanh** trong `updateCameraUBO()` (1 lần/frame, mỗi frame-in-flight 1 UBO):
  `x = 1.38 · cos(t · 0.55)`, `y = 0.66 · sin(t · 0.55)` (`kLightOrbitSpeed = 0.55 rad/s`,
  `kLightOrbitRadiusX = 1.38`, `kLightOrbitRadiusY = 0.66`, `kLightIntensity = 1.0`) — đèn đi
  hết một vòng elip trong ~11.4 s, nên bóng trên sàn và hướng sáng trên sprite thay đổi liên tục.

### Shader: 1 ray query / pixel trong `background.frag` và `sprite.frag`

Cả 2 shader dùng `#version 460` + `#extension GL_EXT_ray_query : enable`, khai báo
`layout(set = 0, binding = 3) uniform accelerationStructureEXT tlas;`. Không có `discard`.

**`background.vert` + `background.frag` — sàn ray-traced:**

- `backgroundPipeline_` (tạo trong `createBackgroundPipeline()`, gọi trong `initVulkan()` và
  `recreateSwapchain()` vì gắn với `renderPass_`): full-screen triangle 3 đỉnh sinh từ
  `gl_VertexIndex` (`(-1,-1) (3,-1) (-1,3)`), **không vertex buffer**, không push constant,
  blend tắt (vẽ nền đục đầu tiên trong render pass).
- `background.vert`: lấy `ndc` → unproject `invViewProj * vec4(ndc, 0.0, 1.0)` (near) và
  `vec4(ndc, 1.0, 1.0)` (far), nội suy tia near→far rồi cắt mặt phẳng `z = 0`:
  `fragWorldPos = (nearPoint + t · ray).xy`. Nhờ vậy mỗi pixel biết đúng điểm sàn world-space
  bên dưới nó (không phụ thuộc độ sâu trung gian).
- `background.frag`: từ `fragWorldPos` bắn **1 shadow ray** tới `camera.light.xy`:

```glsl
rayQueryEXT rq;
rayQueryInitializeEXT(rq, tlas,
                      gl_RayFlagsOpaqueEXT | gl_RayFlagsCullBackFacingTrianglesEXT |
                          gl_RayFlagsTerminateOnFirstHitEXT,
                      0xFF, vec3(fragWorldPos, 0.0), 0.0, lightDir,
                      max(lightDist - 0.02, 0.0));
while (rayQueryProceedEXT(rq)) {}
const bool occluded = rayQueryGetIntersectionTypeEXT(rq, true) !=
                      gl_RayQueryCommittedIntersectionNoneEXT;
```

  `rtShadow = occluded ? 0.0 : 1.0`. Sàn có checker tối nhẹ (`floorColor` ~0.005–0.027 linear
  vì swapchain sRGB); vùng sáng ấm quanh đèn `lightColor · pool · mix(0.07, 1.0, rtShadow) ·
  intensity · 0.28` với `pool = 1 / (1 + 1.6·d²)`. Chỗ nào tia bị hộp sprite khác chặn thì chỉ
  còn 7% cường độ sáng → **bóng tối sắc nét kéo dài ngược hướng đèn**. Điểm sàn nằm ngay dưới
  sprite (bên trong hộp của chính nó) không tự đổ bóng vì tia đi ra qua mặt sau (bị
  `gl_RayFlagsCullBackFacingTrianglesEXT` bỏ qua).

**`sprite.vert` + `sprite.frag` — chiếu sáng 2D trên sprite:**

- `sprite.vert` xuất thêm `fragLocalPos` (toạ độ quad `[-0.5, 0.5]`) và `fragWorldPos`
  (`(pc.model * vec4(inPosition, 0, 1)).xy`), tính từ cùng model matrix với `gl_Position`.
- `sprite.frag`: sau khi sample bindless texture + tint FSM như cũ, bắn **1 ray** từ
  `(fragWorldPos, 0)` tới đèn với cùng bộ flag (gốc tia nằm trong hộp của chính sprite nên chỉ
  mặt thoát ra là back-face bị cull → không tự che chính mình, chỉ bị vật khác che). Kết quả
  `rtShadow` + hướng sáng trong local space (`transpose(mat3(pc.model)) * lightDir`) được dùng
  để chiếu sáng một **pseudo-normal dome** `normalize(vec3(localXY · 0.9, 0.55))`:
  `facing = 0.5 + 0.5·dot(normal, toLightLocal.xy)`, `falloff = 1 / (1 + 0.30·d²)`,
  `shade = ambient(0.38, 0.42, 0.56) + lightColor(1.00, 0.90, 0.72) · facing · 1.05 · falloff ·
  intensity · rtShadow`; màu cuối `rgb * shade`. Mặt sprite hướng về đèn sáng hơn, mặt xa tối
  hơn, và khi bị vật khác chặn tia thì chỉ còn ánh sáng môi trường xanh lạnh.

### Luồng 1 frame sau khi thêm RT

```
recordCommandBuffer(frameIndex):
    compute dispatch particles (như cũ) + barrier COMPUTE -> VERTEX
    updateTlasInstances(frameIndex)              -- CPU ghi 6 instance từ transform entity hiện tại
    vkCmdBuildAccelerationStructuresKHR          -- rebuild TLAS của slot frameIndex (6 instance)
    barrier ACCELERATION_STRUCTURE_BUILD write -> FRAGMENT read
    render pass:
        backgroundPipeline_  + descriptorSets_[frameIndex] -> vkCmdDraw(3, 1, 0, 0)   -- sàn + ray query
        graphicsPipeline_    + descriptorSets_[frameIndex] -> 6 × vkCmdDrawIndexed       -- sprite + ray query
        particlePipeline_    + descriptorSets_[frameIndex] -> vkCmdDraw(4, 16384)          -- particle (không RT)
    end render pass
```

### Kiểm chứng

- `build.bat`: build sạch, **0 warning** (GCC `-Wall -Wextra`); **7** shader SPIR-V được
  compile (`sprite.vert/frag`, `background.vert/frag`, `particle.comp/vert/frag`).
- `run.bat --frames 120`: exit 0, **0** dòng `[Vulkan WARNING/ERROR]`; log đủ phần
  `Ray tracing support`, `Ray tracing functions via vkGetDeviceProcAddr`,
  `Ray tracing acceleration structures created`, `[RT] active mode: VK_KHR_ray_query ...`;
  120 dòng `[Particles]` với dispatch avg **0.004 ms** (min 0.003, max 0.027); tổng kết 120
  samples, wall 0.989 s = **121.3 FPS** (bước 5: 121.3–121.9 FPS — chênh lệch trong nhiễu đo).
- Resize cửa sổ (300 frame ẩn, đổi sang 900×600): `Swapchain recreated for 884x561` (2 lần),
  0 WARNING/ERROR, 300 samples, avg 0.004 ms, 2.528 s = **118.7 FPS** — `backgroundPipeline_`
  được tạo lại cùng swapchain; BLAS/TLAS/descriptor set dùng TLAS giữ nguyên.
- Visual test 3000 frame (cùng kịch bản WASD + chụp ảnh của Mở rộng 6–8): 0 WARNING/ERROR,
  log FSM/Hit giống hệt bước 4–5 (`Idle -> Patrol` ×4, enemy[2]/enemy[3] `Patrol -> Chase ->
  Attack -> Chase -> Patrol`, `Hit: player-enemy[2]`, `Hit: player-enemy[3]`), 3000 dòng
  `[Particles]`, tổng kết avg **0.004 ms** (min 0.003, max 0.034), 3000 frame / 25.052 s =
  **119.8 FPS** (bước 5: 119.7 FPS — ray query gần như không tốn thêm thời gian đo được ở
  mức ~120 FPS). Ảnh chụp xác nhận: sàn tối với vùng sáng ấm ôm quanh đèn đang chạy theo elip;
  player, 4 enemy và object đều đổ **bóng tối sắc nét** kéo dài trên sàn (bóng đổi hướng liên
  tục khi đèn quay, ví dụ ảnh `patrol` đèn ở giữa trên → bóng đổ xuống, ảnh `attack` đèn lệch
  trái → bóng player/enemy đổ chéo sang phải); sprite hướng về đèn sáng hơn; đồng thời
  particle, 4 texture bindless và màu FSM (xám/xanh/vàng/đỏ) giữ nguyên.
- Lỗi đã gặp và sửa trong lúc làm (ghi lại để tham khảo):
  1. `glslc`/glslang 16.7 với `#version 450` báo `'rayQueryEXT' : undeclared identifier` →
     đổi 2 shader RT sang **`#version 460`** (vẫn `--target-env=vulkan1.3`).
  2. `gl_RayFlagsCullBackFaceEXT` là hằng của ray tracing pipeline, không có trong ray query →
     dùng **`gl_RayFlagsCullBackFacingTrianglesEXT`**.
  3. `background.vert` ban đầu unproject tại `ndc.z = 0.5` (mặt phẳng trung gian) → toạ độ sàn
     bị co theo độ sâu nên cả màn hình sáng đều, không thấy bóng; sửa bằng nội suy tia
     near→far rồi cắt `z = 0`.
  4. `static_assert(sizeof(CameraUBO) == 64)` cũ được thay bằng kiểm tra 80 byte + offset 64.

### Ghi chú / giới hạn

- Đúng **1 tia / pixel** cho mỗi fragment sàn và mỗi fragment sprite (không lấy mẫu nhiều tia),
  nên bóng là bóng cứng (hard shadow) và viền bóng hơi răng cưa nhẹ; không có denoise hay
  reflection phức tạp. Sprite được chiếu sáng bằng pseudo-normal dome 2D thay vì pháp tuyến hình
  học thật (quad phẳng).
- Không dùng ray tracing pipeline / SBT (`vkCreateRayTracingPipelinesKHR`, `vkCmdTraceRaysKHR`
  chỉ được resolve và log là `available (unused)`); toàn bộ RT nằm inline trong fragment shader.
- TLAS được **rebuild** mỗi frame (6 instance) vì yêu cầu là cập nhật theo transform entity;
  với 6 vật thể chi phí không đáng kể. Nếu số vật thể tăng nhiều có thể chuyển sang
  `MODE_UPDATE` (refit) hoặc chỉ rebuild khi transform đổi.
- Particle không nằm trong TLAS (không đổ bóng) để giữ TLAS nhỏ và tránh 16384 instance mỗi
  frame; đèn không đổ bóng cho chính nó.
- Hằng số tinh chỉnh: `kLightOrbitSpeed`, `kLightOrbitRadiusX/Y`, `kLightIntensity`,
  `kRtBoxThickness` trong `src/main.cpp`; màu sàn/bóng trong `background.frag`; công thức
  chiếu sáng sprite trong `sprite.frag`.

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
| Cửa sổ mở rồi đóng ngay | Bạn đang dùng `--frames N`; bỏ tham số để chạy liên tục |
