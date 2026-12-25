# Vulkan Sprite — Windows 11 + AMD RX 7600

Project C++20/CMake vẽ nhiều sprite có texture bằng Vulkan: bắt đầu từ 10 bước dựng tam giác,
sau đó mở rộng thêm **vertex + index buffer**, **uniform buffer camera + descriptor set**,
**texture + sampler**, **input + vòng lặp game có delta time**, **nhiều sprite + camera +
push constant**, **va chạm AABB + AI kẻ địch bằng FSM**, **nhiều texture bindless
(descriptor indexing)**, **compute shader mô phỏng 16384 particle bằng GPU**, **ray tracing
bằng `VK_KHR_ray_query`** (bóng + ánh sáng 2D đổ từ một đèn quay quanh lên sàn và 6 sprite,
1 ray/pixel), **MLP nhỏ `8 → 24 → 16 → 4` chạy bằng Vulkan compute shader** (~10 Hz) để
4 enemy quyết định Idle/Patrol/Chase/Attack (FSM C++ giữ làm tham chiếu + fallback; `--fsm`
chạy FSM thuần), **mesh shader `VK_EXT_mesh_shader`** (task + mesh shader mở rộng 16384
particle từ SSBO thành quad, thay cho instanced draw; `--legacy-particles` giữ đường cũ để
so sánh/fallback) và **ghi command buffer đa luồng** (2 worker thread, mỗi worker 1 command
pool riêng + secondary command buffer, primary gom bằng `vkCmdExecuteCommands`, 1 submit).
Game có 1 player điều khiển bằng WASD / mũi tên + 4 enemy + 1 object xoay, mỗi loại dùng
texture riêng trong một mảng `sampler2D[]`, cộng thêm đàn particle plasma/ember được compute
pipeline độc lập cập nhật mỗi frame rồi vẽ bằng task + mesh shader, và một **BLAS/TLAS**
cập nhật mỗi frame để đổ bóng ray-traced.

Sau đó project tiếp tục được nâng cấp qua nhiều bước nữa: **GPU-driven decorative entities + TLAS do
GPU ghi**, **TLAS incremental update + timeline semaphore + pipeline cache + memory tracker +
`--no-vsync`**, **RT soft shadows / reflections + cờ scale runtime + profiling CPU/GPU từng stage**,
**RT LOD / decimation cho mass entities**, **block sub-allocator + `VK_EXT_memory_budget` + phát
hiện lệch tải worker**, **dynamic rendering + synchronization2** (Vulkan 1.3), **reflection
decimation** cho phản chiếu sàn, **vòng chơi gameplay** (HP, đạn, thắng/thua), **HUD chữ bằng
bitmap font atlas** (Step 17) và **âm thanh SFX tổng hợp bằng miniaudio** (Step 18). Tài liệu chia
làm hai phần: **Hướng dẫn sử dụng** (môi trường, build/chạy, cờ dòng lệnh) và **Nhật ký phát triển**
(từng bước triển khai, phần mở rộng, chi tiết kỹ thuật và hiệu năng).

Trên máy này toolchain dùng **MSYS2 UCRT64** (không cần quyền admin) vì máy chưa cài
Visual Studio 2022 và Vulkan SDK; project vẫn là CMake chuẩn nên mở được bằng VS2022 sau này.

## Mục lục

- **Hướng dẫn sử dụng**
  - [Trạng thái đã kiểm chứng trên máy này](#trạng-thái-đã-kiểm-chứng-trên-máy-này)
  - [Cấu trúc](#cấu-trúc)
  - [Build và chạy](#build-và-chạy)
  - [Bảng tổng hợp cờ dòng lệnh](#bảng-tổng-hợp-cờ-dòng-lệnh)
- **Nhật ký phát triển**
  - [Bước 1 — Môi trường và `vulkaninfo`](#bước-1--môi-trường-và-vulkaninfo)
  - [Bước 2 — Instance trống + in instance layer](#bước-2--instance-trống--in-instance-layer)
  - [Bước 3 — Chọn physical device](#bước-3--chọn-physical-device)
  - [Bước 4 — Logical device + queue](#bước-4--logical-device--queue)
  - [Bước 5 — Cửa sổ GLFW + surface](#bước-5--cửa-sổ-glfw--surface)
  - [Bước 6 — Swapchain](#bước-6--swapchain)
  - [Bước 7 — Render pass + framebuffer](#bước-7--render-pass--framebuffer)
  - [Bước 8 — Shader + pipeline](#bước-8--shader--pipeline)
  - [Bước 9 — Command buffer + vòng lặp](#bước-9--command-buffer--vòng-lặp)
  - [Bước 10 — Đồng bộ + validation](#bước-10--đồng-bộ--validation)
  - [Mở rộng 1 — Vertex buffer + index buffer](#mở-rộng-1--vertex-buffer--index-buffer)
  - [Mở rộng 2 — Uniform buffer camera + descriptor set + push constant (model)](#mở-rộng-2--uniform-buffer-camera--descriptor-set--push-constant-model)
  - [Mở rộng 3 — Texture + sampler](#mở-rộng-3--texture--sampler)
  - [Mở rộng 4 — Input + vòng lặp game có delta time](#mở-rộng-4--input--vòng-lặp-game-có-delta-time)
  - [Mở rộng 5 — Nhiều sprite + camera + push constant](#mở-rộng-5--nhiều-sprite--camera--push-constant)
  - [Mở rộng 6 — Va chạm AABB + AI kẻ địch bằng FSM](#mở-rộng-6--va-chạm-aabb--ai-kẻ-địch-bằng-fsm)
  - [Mở rộng 7 — Nhiều texture bindless (descriptor indexing)](#mở-rộng-7--nhiều-texture-bindless-descriptor-indexing)
  - [Mở rộng 8 — Compute Shader: mô phỏng particle bằng GPU](#mở-rộng-8--compute-shader-mô-phỏng-particle-bằng-gpu)
  - [Mở rộng 9 — Ray Tracing (`VK_KHR_ray_query`): bóng và ánh sáng 2D](#mở-rộng-9--ray-tracing-vk_khr_ray_query-bóng-và-ánh-sáng-2d)
  - [Mở rộng 10 — MLP nhỏ trên Vulkan compute shader cho quyết định của enemy](#mở-rộng-10--mlp-nhỏ-trên-vulkan-compute-shader-cho-quyết-định-của-enemy)
  - [Mở rộng 11 — Mesh Shader (`VK_EXT_mesh_shader`) + ghi command buffer đa luồng](#mở-rộng-11--mesh-shader-vk_ext_mesh_shader--ghi-command-buffer-đa-luồng)
  - [Mở rộng 12 — Hướng B (GPU-driven entities + GPU-written TLAS instances)](#mở-rộng-12--hướng-b-gpu-driven-entities--gpu-written-tlas-instances)
  - [Mở rộng 13 — Step 10: TLAS incremental update + Timeline semaphore + Pipeline cache + Memory allocator + --no-vsync](#mở-rộng-13--step-10-tlas-incremental-update--timeline-semaphore--pipeline-cache--memory-allocator----no-vsync)
  - [Mở rộng 14 — Step 11: Probe-first + RT soft shadows/reflections + scale flag + profiling CPU/GPU](#mở-rộng-14--step-11-probe-first--rt-soft-shadowsreflections--scale-flag--profiling-cpugpu)
  - [Mở rộng 15 — Step 12: RT LOD / decimation cho mass entities (GPU-driven decorative)](#mở-rộng-15--step-12-rt-lod--decimation-cho-mass-entities-gpu-driven-decorative)
  - [Mở rộng 16 - Step 13a: Memory Budget + Sub-allocator](#mở-rộng-16---step-13a-memory-budget--sub-allocator)
  - [Mở rộng 17 - Step 13b (partial): Worker Balance Detection + Descriptor Buffer Extension Probe](#mở-rộng-17---step-13b-partial-worker-balance-detection--descriptor-buffer-extension-probe)
  - [Mở rộng 18 - Step 14: Dynamic Rendering + Synchronization2](#mở-rộng-18---step-14-dynamic-rendering--synchronization2)
  - [Mở rộng 19 - Step 15: Reflection Decimation (Floor RT Reflections)](#mở-rộng-19---step-15-reflection-decimation-floor-rt-reflections)
  - [Mở rộng 20 - Step 16: Gameplay loop + HP + win/lose + bullet system](#mở-rộng-20---step-16-gameplay-loop--hp--winlose--bullet-system)
  - [Mở rộng 21 — Step 17: UI text bằng bitmap font atlas](#mở-rộng-21--step-17-ui-text-bằng-bitmap-font-atlas)
  - [Mở rộng 22 — Step 18: âm thanh bằng miniaudio](#mở-rộng-22--step-18-âm-thanh-bằng-miniaudio)
- [Ghi chú khi chuyển sang Visual Studio 2022](#ghi-chú-khi-chuyển-sang-visual-studio-2022)
- [Lỗi thường gặp](#lỗi-thường-gặp)
- [Phụ lục A — Các mốc phát triển (commit & tag)](#phụ-lục-a--các-mốc-phát-triển-commit--tag)

## Hướng dẫn sử dụng

### Trạng thái đã kiểm chứng trên máy này

| Hạng mục | Kết quả |
|---|---|
| GPU | AMD Radeon RX 7600, `PHYSICAL_DEVICE_TYPE_DISCRETE_GPU` |
| Driver | AMD proprietary 26.12.1 (LLPC), `driverVersion = 2.0.424` |
| Vulkan runtime | loader 1.4.363, device API 1.4.367 |
| Validation layer | `VK_LAYER_KHRONOS_validation` 1.4.370 (MSYS2) |
| Build | CMake 4.5.2 + Ninja + GCC 16.2.0, không warning |
| Chạy thử | 120 frame + resize cửa sổ (mesh + legacy) + `--fsm` + `--legacy-particles` + `--no-vsync` + `--tlas-rebuild` + test phím/MLP + visual test 3000 frame + Step 9 GPU-driven entities/GPU-written TLAS + Step 10 TLAS update + timeline semaphore + pipeline cache + memory allocator + Step 11 RT soft shadows/reflections + scale flags + profiling + Step 12 RT LOD/decimation + Step 13a memory budget/sub-allocator + Step 13b worker imbalance detection/descriptor buffer extension + Step 14 dynamic rendering/synchronization2 + Step 15 reflection decimation + Step 16 gameplay/HP/bullets, không có thông báo validation nào |
| Nội dung | 6 sprite (1 player + 4 enemy do MLP quyết định + 1 object), 4 texture riêng 512×512 RGBA (`player.png`, `enemy_idle.png`, `enemy_chase.png`, `obstacle.png`), alpha blend; nền sàn ray-traced đổ bóng + ánh sáng 2D |
| Bindless | Descriptor indexing (`descriptorIndexing`, `runtimeDescriptorArray`, `shaderSampledImageArrayNonUniformIndexing`, `descriptorBindingPartiallyBound`), `sampler2D textures[]` 8 slot (bind 4), `VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT` |
| Camera | 1 `CameraUBO` (`view * projection` 64 byte + `vec4 light` 16 byte = **80 byte**) cập nhật 1 lần/frame, dùng chung cho mọi sprite + particle + background; đèn elip quay quanh trong mặt phẳng chơi |
| Ray tracing | `VK_KHR_ray_query` inline trong `sprite.frag` + `entity.frag` + `background.frag` (N ray/pixel, **Step 11**: `--rt-samples 1/2/4/8`, **Step 12**: RT LOD/decimation cho decorative entities), bật `VK_KHR_acceleration_structure` + `VK_KHR_ray_query` + `VK_KHR_deferred_host_operations` + `VK_KHR_buffer_device_address` + feature `accelerationStructure`, `rayQuery`, `bufferDeviceAddress`; BLAS = hộp mỏng đơn vị (12 tam giác, 2364 byte), 2 TLAS slot (mỗi frame-in-flight 1 cái, 6 + K instance), UPDATE mode; binding 3 = `VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR` (fragment) |
| Model + tint + texture | Push constant 96 byte (`mat4 model` + `vec4 tint` + `int32_t textureIndex` + 12 byte padding) cho từng sprite, `vkCmdPushConstants` + `vkCmdDrawIndexed` mỗi entity |
| AI / va chạm | 4 enemy Idle/Patrol/Chase/Attack; trạng thái do **MLP trên GPU** quyết định ở 10 Hz (fallback FSM C++), `--fsm` dùng FSM C++ thuần (`fsmNextState` trong `src/game.cpp`); AABB player–enemy, log `Hit` khi chồng lấn |
| Enemy MLP | `mlp.comp` (GLSL 450): **8 → 24 → 16 → 4**, ReLU + softmax, **684 trọng số cố định** (2736 byte) trong SSBO (binding 0) + IO SSBO 4 × 64 byte (binding 1), descriptor set + pipeline riêng; 1 workgroup × 4 invocation = 4 enemy/dispatch, chạy **~10 Hz** (không phải mỗi frame), fence async + staging readback; argmax → state, FSM C++ làm tham chiếu + fallback |
| Compute particles | Compute pipeline riêng (`particle.comp`, 256 invocation/workgroup, 64 workgroup/frame), SSBO 16384 × 32 byte = 512 KiB (`HOST_VISIBLE \| DEVICE_LOCAL`), binding 2 (vertex + compute + mesh), barrier `COMPUTE → MESH_SHADER_EXT` (legacy: `VERTEX`), push constant compute 96 byte |
| Vẽ particle | **`VK_EXT_mesh_shader`** (mặc định): `particle.task` (1 task workgroup, `EmitMeshTasksEXT(256,1,1)` + task payload) → `particle.mesh` (256 workgroup × 64 invocation, mỗi invocation 1 particle → 4 đỉnh + 2 tam giác, `SetMeshOutputsEXT`, đọc SSBO binding 2) → `particle.frag` (additive blend giữ nguyên), vẽ bằng `vkCmdDrawMeshTasksEXT(1, 1, 1)`, không vertex buffer; **legacy fallback** (`--legacy-particles` hoặc GPU thiếu extension): `particle.vert` + `particle.frag`, 1 instanced draw `vkCmdDraw(4, 16384)` |
| Mesh shader | Probe lúc khởi động: `VK_EXT_mesh_shader` có trên RX 7600 (API 1.4.367), `taskShader = 1`, `meshShader = 1`, `multiviewMeshShader = 1`, `primitiveFragmentShadingRateMeshShader = 1`, `meshShaderQueries = 0`; giới hạn: task 1024 invocation, payload 16384 B, task shared 32768 B, mesh 256 invocation, max output 256 đỉnh / 256 primitive / 8192 layer, output memory 32768 B; `vkCmdDrawMeshTasksEXT` load qua `vkGetDeviceProcAddr`; task/mesh SPIR-V compile `--target-env=vulkan1.2` (SPIR-V 1.5, `OpExecutionMode LocalSize`) |
| Ghi command buffer đa luồng | 2 worker thread persistent, mỗi worker 1 `VkCommandPool` riêng trên graphics family 0 + 2 secondary command buffer (1/frame-in-flight); worker 0 record RT background + entities[0..2], worker 1 record entities[3..5] + particle task/mesh draw; main thread record primary (compute particle + MLP + TLAS) song song; primary dùng `VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS` + `vkCmdExecuteCommands`, 1 `vkQueueSubmit`/frame; join worker trước khi destroy pool lúc cleanup, resize an toàn |
| Hiệu năng | Compute dispatch particle ~0.003–0.004 ms/frame (GPU timestamp), MLP inference ~0.010 ms/batch 4 enemy (10 batch/s), 1280×720 ~120–121 FPS kể cả ray query + mesh shader + ghi đa luồng (120 frame: 0.990 s = 121.2 FPS; A/B 600 frame: mesh 5.002 s = 120.0 FPS vs legacy 4.996 s = 120.1 FPS; 3000 frame visual test: particle avg 0.004 ms, MLP avg 0.0094 ms, 25.078 s = 119.6 FPS); cửa sổ ghi song song trung bình ~0.33 ms/frame (gồm cả phần main thread record compute + TLAS) |
| Điều khiển | `WASD` / phím mũi tên di chuyển player, `Space` bắn đạn, `Esc` thoát; tốc độ tính theo `dt` (giây) |
| UI text | Step 17 (Mở rộng 21): HUD bằng bitmap font atlas (`textures/font_atlas.png`, bindless slot 4, push constant 112 byte) — `HP`, `TIME`, `YOU WIN` / `YOU LOSE`, dòng gợi ý phím |
| Âm thanh | Step 18 (Mở rộng 22): miniaudio + SFX tổng hợp bằng code, `ma_device` 44100 Hz stereo, pool 8 voice one-shot; `audio_init()`/`audio_shutdown()` nối vào `initVulkan()`/`cleanup()`; các tiếng chỉ phát khi có sự kiện thật (đạn trúng, enemy chết/hồi sinh, player trúng đòn, thắng/thua); tắt bằng `--no-audio` |

### Cấu trúc

```
vulkan_and_game/
├── CMakeLists.txt          # link Vulkan + GLFW, compile GLSL bằng glslc (16 shader), copy shader/texture
├── build.bat               # tự tìm MSYS2 (MSYS2_ROOT, Program Files, C:\msys64, ...); không thấy thì dùng công cụ trên PATH
├── run.bat                 # tìm MSYS2 như build.bat để có glfw3.dll + Vulkan loader, rồi chạy exe
├── .gitignore              # build/, out/, .vs/, *.user, *.exe, vk_probe_*
├── .gitattributes          # bắt buộc CRLF cho *.bat (LF làm cmd.exe không tìm được label)
├── shaders/
│   ├── sprite.vert         # vertex input (pos/color/uv) + camera UBO (viewProj + light) + push constant; xuất world pos cho ray query
│   ├── sprite.frag         # sample textures[textureIndex] (bindless), tint FSM, ray query 1 tia/pixel tới đèn (bóng + chiếu sáng 2D)
│   ├── background.vert     # full-screen triangle, unproject NDC → world XY trên mặt phẳng z = 0
│   ├── background.frag     # sàn ray-traced: 1 shadow ray/pixel tới đèn qua TLAS, vẽ vùng sáng + bóng đổ
│   ├── particle.comp       # compute: cập nhật pos/vel cho 16384 particle trong SSBO (hút về player, nổ khi Attack, dội biên)
│   ├── particle.vert       # legacy fallback (--legacy-particles): instanced quad đọc particle SSBO qua gl_InstanceIndex, nhân camera.viewProj
│   ├── particle.task       # task shader (VK_EXT_mesh_shader): 1 task workgroup, EmitMeshTasksEXT(256,1,1), task payload = particleCount
│   ├── particle.mesh       # mesh shader: 64 invocation/workgroup, mỗi invocation 1 particle từ SSBO → 4 đỉnh + 2 tam giác (max_vertices=256, max_primitives=128)
│   ├── particle.frag       # đĩa sáng mềm thủ tục (không cần texture), additive blend
│   ├── mlp.comp            # compute: MLP 8 → 24 → 16 → 4 (ReLU + softmax), 1 invocation/enemy, đọc weights SSBO + IO SSBO, ~10 Hz
│   ├── entity_update.comp  # Step 9: simulate 4096 decorative entity (pos/vel/rot/rotSpeed/scale/textureIndex/flags)
│   ├── entity_cull.comp    # Step 9: cull visible + write indirect args {ceil(visible/64),1,1}
│   ├── write_tlas_instances.comp # Step 9: write 4102 VkAccelerationStructureInstanceKHR into TLAS instance buffer
│   ├── entity.task         # Step 9: 1 task workgroup/batch (64 entity), defensive EmitMeshTasksEXT(0/1)
│   ├── entity.mesh         # Step 9: 64 invocation/workgroup, 1 entity → 4 đỉnh + 2 tam giác, bindless texture + hue tint
│   └── entity.frag         # Step 9: clone sprite.frag (bindless + tint + 1 ray query/pixel)
├── textures/
│   ├── player.png          # badge "V VULKAN" 512×512 RGBA — player (bindless slot 0)
│   ├── enemy_idle.png      # badge "GUARD" vuông bo góc, xám trung tính — enemy Idle/Patrol (slot 1)
│   ├── enemy_chase.png     # badge "CHASE" tròn, xám trung tính — enemy Chase/Attack (slot 2)
│   ├── obstacle.png        # badge "OBSTACLE" bát giác cam — object xoay (slot 3)
│   ├── font_atlas.png      # Step 17: bitmap font 16×6 ô 32×32 px cho HUD (bindless slot 4)
│   └── sprite.png          # texture đơn của Mở rộng 3 (giữ lại trong repo, không còn được load)
├── tools/
│   ├── generate_textures.py # script Pillow tạo 4 texture bindless
│   ├── generate_sprite.py   # script Pillow tạo sprite.png (Mở rộng 3)
│   ├── generate_font.py     # Step 17: script Pillow tạo textures/font_atlas.png
│   └── train_enemy_mlp.py   # train offline MLP enemy bằng numpy (seed 0xC0FFEE) → 684 trọng số để nhúng vào C++
├── third_party/
│   ├── stb_image.h         # load PNG/JPG (public domain)
│   └── miniaudio.h         # Step 18: audio single-header (public domain / MIT0)
├── tests/
│   ├── game_logic_test.cpp # 82 check logic thuần C++ (bullet pool, va chạm, Dead, respawn, win/lose)
│   └── README.md           # cách build/run test độc lập bằng g++ hoặc qua CMake
└── src/
    ├── main.cpp            # toàn bộ 10 bước + 22 phần mở rộng (Vulkan + game loop + compute particles + ray tracing + MLP compute + mesh/task shader + ghi command buffer đa luồng)
    ├── game.h              # kiểu dữ liệu game, AABB, FSM (C++ thuần, không include Vulkan/GLFW)
    ├── game.cpp            # makeAABB/overlaps/distance, keepInsideView, fsmNextState/setEnemyState/updateEnemyBehavior/updateEnemy (FSM)
    ├── audio.h             # Step 18: API âm thanh (audio_init / audio_play / audio_shutdown) + pool voice
    ├── audio.cpp           # Step 18: MINIAUDIO_IMPLEMENTATION + tổng hợp SFX (sine/square/triangle, glide, envelope)
    ├── stb_image_impl.cpp  # STB_IMAGE_IMPLEMENTATION
    └── sub_allocator.h     # Step 13a: block sub-allocator device-local (256MB) + leak check
```

### Build và chạy

`build.bat` và `run.bat` tự tìm bộ công cụ theo thứ tự sau, nên cài MSYS2 ở đâu cũng chạy được:

1. biến môi trường `MSYS2_ROOT` (nếu trỏ đúng vào một bản MSYS2 có `ucrt64\bin`);
2. các vị trí MSYS2 thường gặp: `Program Files`, `%LOCALAPPDATA%`, `C:\msys64`, `C:\msys2`,
   `D:\msys64`, `E:\msys64`, `C:\tools\msys64`, cùng với việc dò `C:\msys*`, `D:\msys*`, `E:\msys*`;
3. nếu vẫn không thấy MSYS2, script dùng luôn CMake + compiler có sẵn trên PATH (Visual Studio,
   MinGW cài riêng...);
4. chỉ khi không có gì trong cả ba cách trên script mới dừng lại, kèm hướng dẫn cài MSYS2 và
   danh sách package cần thiết.

```bat
build.bat
run.bat                         :: chạy tới khi đóng cửa sổ (enemy do MLP compute quyết định)
run.bat --frames 60             :: chạy 60 frame rồi tự thoát (smoke test)
run.bat --frames 120            :: chạy 120 frame, in log mesh shader + ghi đa luồng + tổng kết
run.bat --fsm                   :: tắt MLP, dùng FSM C++ thuần (so sánh / fallback)
run.bat --legacy-particles      :: dùng pipeline particle.vert instanced cũ thay cho task+mesh (A/B, fallback)
run.bat --no-vsync              :: tắt vsync, dùng present mode IMMEDIATE/MAILBOX (FPS không bị khóa 60)
run.bat --tlas-rebuild           :: ép buộc TLAS full rebuild mỗi frame (so sánh UPDATE vs BUILD mode)
run.bat --rt-samples 4           :: số tia bóng mỗi pixel RT: 1 (baseline A/B), 2, 4 (mặc định), 8 (bóng mềm)
run.bat --reflections            :: bật phản chiếu RT trên sàn z = 0 (background.frag)
run.bat --entity-count 16384     :: số entity trang trí GPU-driven (bội số 64, mặc định 4096)
run.bat --particle-count 65536   :: số particle (bội số 64, mặc định 16384)
run.bat --rt-entity-lod 512      :: max entity decorative full RT (0 = all, mặc định 512)
run.bat --rt-lod-threshold 0     :: ngưỡng screen-area pixel^2 (0 = count-based)
run.bat --rt-decimation 1        :: pixel decimation decorative (1,2,4,8,16)
run.bat --descriptor-buffer     :: bật VK_EXT_descriptor_buffer (extension + feature; chưa dùng API - xem Mở rộng 17)
run.bat --reflection-decimation 2 :: giảm mật độ tia phản chiếu sàn: 1 (mặc định), 2 (checkerboard), 4 (2x2 block)
run.bat --survive-time 5         :: rút ngắn mốc thắng để test win nhanh (mặc định 60 s); các cờ gameplay xem bảng cờ
run.bat --help                   :: in các tuỳ chọn
```

#### Điều khiển

| Phím | Tác dụng |
|---|---|
| `W` / `↑` | Di chuyển lên |
| `S` / `↓` | Di chuyển xuống |
| `A` / `←` | Di chuyển sang trái |
| `D` / `→` | Di chuyển sang phải |
| `Space` | Bắn đạn theo hướng di chuyển gần nhất |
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
quay về `Patrol`. Mặc định (Mở rộng 10), quyết định trạng thái do **MLP trên compute shader**
đưa ra ~10 lần/giây: console in `[MLP] t=...s enemy[i]: MLP action=... p=[...] conf=... |
FSM ref=... (agree) dist=... stateTimeNorm=... | state Old -> New` cho từng enemy mỗi batch,
và tổng kết `MLP summary: ...` khi thoát. Chạy `--fsm` để dùng FSM C++ thuần (giống bước 4–6):
khi đó log là `[FSM] enemy[i]: Old -> New (dist=...)`. Từ Step 16 (Mở rộng 20), va chạm có
phản ứng thật thay cho log `Hit: player-enemy[i]` của bước 6: enemy đang `Attack` chạm player
→ mất HP (edge-trigger, mỗi lần chạm chỉ 1 HP) và bất tử `--invuln-time` giây (player nhấp nháy
8 Hz); `Space` bắn đạn trừ HP enemy; enemy hết HP thì chết (`Dead`, ẩn sprite) rồi hồi sinh
sau `--respawn-time`; player hết HP → thua, sống đủ thời gian → thắng.

Nền màn hình luôn có **16384 particle** (Mở rộng 8): 60% plasma xanh bị hút xoáy về phía
player rồi "bị hấp thụ" để hồi sinh ở chỗ khác, 40% ember cam trôi tự do; khi enemy ở trạng
thái `Attack`, sóng xung kích đẩy các particle gần đó bật ra ngoài. Particle không ảnh hưởng
va chạm/FSM. Mỗi frame console in `[Particles] frame N: 16384 particles, 64x256 workgroups,
compute dispatch = 0.004 ms (GPU)`; khi thoát in `Particle summary: ...` (avg/min/max dispatch
+ FPS).

Từ Mở rộng 11, particle được vẽ bằng **task + mesh shader** (`VK_EXT_mesh_shader`):
`particle.task` phát 256 mesh workgroup, `particle.mesh` mở rộng 64 particle/workgroup
thành quad (4 đỉnh + 2 tam giác mỗi particle) rồi `particle.frag` + additive blend như cũ;
`vkCmdDrawMeshTasksEXT(1, 1, 1)` thay cho `vkCmdDraw(4, 16384)`. Log khởi động in khả năng
`VK_EXT_mesh_shader` + giới hạn RX 7600, và khi thoát in `Mesh shader summary: ACTIVE ...`.
Chạy `run.bat --legacy-particles` để dùng lại pipeline `particle.vert` cũ (A/B FPS); nếu GPU
không có `taskShader` + `meshShader`, chương trình tự fallback legacy và in
`Mesh shader summary: INACTIVE ...` (không bật mesh giả).

Command buffer được ghi **đa luồng** (Mở rộng 11): 2 worker thread, mỗi worker có command
pool riêng + secondary command buffer riêng, ghi song song với primary (compute + TLAS) rồi
primary gom lại bằng `vkCmdExecuteCommands` trong cùng render pass; vẫn 1 `vkQueueSubmit`
trên graphics queue. Khi thoát in `Recording summary: ...` (2 worker, 2 pool, 4 secondary,
số lần record, cửa sổ ghi song song trung bình).

Nền màn hình là một **sàn ray-traced** (Mở rộng 9): một đèn điểm màu cam chạy theo quỹ đạo
elip quanh vùng chơi, tạo vùng sáng ấm trên sàn; mỗi sprite (player, 4 enemy, object) là một
hộp mỏng trong **TLAS** nên đổ **bóng ray-traced** sắc nét kéo dài theo hướng ngược với đèn.
Bản thân mỗi sprite cũng được chiếu sáng 2D bằng ray query (mặt hướng về đèn sáng hơn, phần
bị vật khác che chỉ còn ánh sáng môi trường). Log khởi động in `[RT] active mode: ...` và
thông số BLAS/TLAS.

4 enemy lấy trạng thái từ **MLP nhỏ chạy trên GPU** (Mở rộng 10): `mlp.comp` tính
`8 → 24 → 16 → 4` (ReLU + softmax) cho cả 4 enemy trong **1 workgroup** mỗi lần dispatch,
chỉ ~10 Hz (không phải mỗi frame); CPU đọc xác suất qua staging buffer, log lại và so sánh
với FSM C++ (`FSM ref`). Nếu kết quả không hợp lệ / độ tự tin < 0.34 / snapshot cũ thì FSM
C++ quyết định thay (`FSM-fallback`); `--fsm` tắt hẳn MLP để chạy FSM thuần.

Hoặc bằng PowerShell:

```powershell
$msys2 = $env:MSYS2_ROOT   # đặt MSYS2_ROOT tới thư mục cài MSYS2
$env:Path = "$msys2\ucrt64\bin;$msys2\usr\bin;" + $env:Path
$env:VK_LAYER_PATH = "$msys2\ucrt64\bin"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCMAKE_PREFIX_PATH="$msys2/ucrt64"
cmake --build build
.\build\vulkan_and_game.exe --frames 60
```

### Bảng tổng hợp cờ dòng lệnh

| Cờ | Tham số | Mặc định | Tác dụng |
|---|---|---|---|
| `--frames N` | số frame | 0 (chạy liên tục) | Chạy N frame rồi tự thoát (smoke test, đo đạc); 0 = chạy tới khi đóng cửa sổ |
| `--fsm` | — | MLP bật | Tắt MLP, dùng FSM C++ thuần cho quyết định của enemy |
| `--legacy-particles` | — | task + mesh | Vẽ particle bằng `particle.vert` instanced thay vì mesh shader (A/B, fallback) |
| `--no-vsync` | — | FIFO | Tắt vsync, dùng MAILBOX (ưu tiên) hoặc IMMEDIATE |
| `--tlas-rebuild` | — | UPDATE | Ép TLAS full rebuild mỗi frame để so sánh BUILD vs UPDATE |
| `--rt-samples N` | 1 / 2 / 4 / 8 | 4 | Số tia bóng mỗi pixel RT (1 = baseline A/B) |
| `--reflections` | — | tắt | Bật phản chiếu RT trên sàn `z = 0` |
| `--entity-count K` | bội số 64, ≤ 262144 | 4096 | Số decorative entity GPU-driven |
| `--particle-count P` | bội số 64, ≤ 1048576 | 16384 | Số particle mô phỏng bằng compute |
| `--rt-entity-lod K` | 0..262144 | 512 | Số decorative entity tối đa được full RT (0 = tất cả) |
| `--rt-lod-threshold F` | float ≥ 0 (px²) | 0 | Ngưỡng screen-area để full RT (0 = theo số lượng) |
| `--rt-decimation N` | lũy thừa 2, 1..16 | 1 | Pixel decimation cho RT của decorative entity |
| `--descriptor-buffer` | — | tắt | (experimental) Bật `VK_EXT_descriptor_buffer` (extension + feature; usage deferred) |
| `--reflection-decimation N` | 1 / 2 / 4 | 1 | Giảm mật độ tia phản chiếu sàn: 1 = full, 2 = checkerboard (50%), 4 = 2×2 block (25%) |
| `--player-hp N` | 1..10 | 3 | HP của player |
| `--enemy-hp N` | 1..10 | 3 | HP mỗi enemy |
| `--invuln-time S` | 0..5 s | 1 | Bất tử sau khi trúng đòn |
| `--respawn-time S` | 0..10 s | 3 | Thời gian enemy chết chờ hồi sinh |
| `--fire-cooldown S` | 0.05..2 s | 0.25 | Cooldown giữa 2 viên đạn |
| `--bullet-speed V` | 0.5..20 unit/s | 4 | Tốc độ đạn |
| `--bullet-life S` | 0.1..10 s | 2 | Tuổi thọ đạn |
| `--survive-time S` | 1..300 s | 60 | Sống sót đủ lâu để thắng |
| `--no-audio` | — | tắt | (Step 18) Tắt hoàn toàn âm thanh: không mở thiết bị audio, `audio_play()` trở thành no-op |
| `--help`, `-h` | — | — | In các tuỳ chọn |

---

## Nhật ký phát triển

Nhật ký dưới đây ghi lại từng bước phát triển theo đúng thứ tự thực hiện: 10 bước dựng nền, sau đó là
các phần mở rộng (Mở rộng 1–20). Mỗi mục ghi lại thay đổi chính, mã nguồn/shader liên quan, bảng kiểm
chứng và số đo hiệu năng tại thời điểm làm.

### Bước 1 — Môi trường và `vulkaninfo`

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
  thư mục `ucrt64\bin` nên phải đặt `VK_LAYER_PATH` trước khi chạy (xem `run.bat`).

> Cảnh báo `VK_LAYER_ASUS_GTIII_OSD uses API version 1.3 ...` là của ASUS GPU Tweak III,
> không ảnh hưởng chương trình.

### Bước 2 — Instance trống + in instance layer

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

### Bước 3 — Chọn physical device

`pickPhysicalDevice()`:

- `vkEnumeratePhysicalDevices` → in tên, loại, API version, vendor/device ID, driver version.
- Với từng device, in các queue family: số queue, flags, có hỗ trợ present không.
- Kiểm tra extension `VK_KHR_swapchain`.
- Chấm điểm: discrete +100, API ≥ 1.3 +10, có graphics+present +100. Chọn điểm cao nhất
  (không có thưởng riêng cho hãng/dòng card nào).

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

### Bước 4 — Logical device + queue

`createLogicalDevice()`:

- Gom graphics/present family vào `std::set` để không tạo trùng queue create info.
- Mỗi family tạo 1 queue, priority 1.0.
- Bật `VK_KHR_swapchain`.
- `vkCreateDevice`, sau đó `vkGetDeviceQueue` cho graphics và present.

Output: `VkDevice created with VK_KHR_swapchain; queues retrieved.`

### Bước 5 — Cửa sổ GLFW + surface

`initWindow()` tạo cửa sổ 1280×720 với `GLFW_CLIENT_API = GLFW_NO_API` (GLFW không tạo
context OpenGL), có callback resize.

`createSurface()` gọi `glfwCreateWindowSurface` để lấy `VkSurfaceKHR`.

CMake link `glfw` và `Vulkan::Vulkan`; runtime cần `glfw3.dll` + `vulkan-1.dll` trong PATH
(`run.bat` lo việc này).

### Bước 6 — Swapchain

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

### Bước 7 — Render pass + framebuffer

`createRenderPass()`:

- 1 color attachment, `loadOp = CLEAR`, `storeOp = STORE`.
- `initialLayout = UNDEFINED`, `finalLayout = PRESENT_SRC_KHR`.
- Subpass dependency chuyển từ `COLOR_ATTACHMENT_OUTPUT` (external) sang
  `COLOR_ATTACHMENT_WRITE` của subpass 0.

`createFramebuffers()` tạo 1 framebuffer cho mỗi image view, kích thước bằng swapchain extent.

### Bước 8 — Shader + pipeline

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
# Mở rộng 10 (MLP enemy policy):
glslc -fshader-stage=comp --target-env=vulkan1.3 mlp.comp -o mlp.comp.spv
# Mở rộng 11 (VK_EXT_mesh_shader — particle task + mesh):
glslc -fshader-stage=task --target-env=vulkan1.2 particle.task -o particle.task.spv
glslc -fshader-stage=mesh --target-env=vulkan1.2 particle.mesh -o particle.mesh.spv
# Mở rộng 12 (Step 9 — GPU-driven entities + GPU-written TLAS):
glslc -fshader-stage=comp --target-env=vulkan1.3 entity_update.comp -o entity_update.comp.spv
glslc -fshader-stage=comp --target-env=vulkan1.3 entity_cull.comp -o entity_cull.comp.spv
glslc -fshader-stage=comp --target-env=vulkan1.3 write_tlas_instances.comp -o write_tlas_instances.comp.spv
glslc -fshader-stage=task --target-env=vulkan1.2 entity.task -o entity.task.spv
glslc -fshader-stage=mesh --target-env=vulkan1.2 entity.mesh -o entity.mesh.spv
glslc -fshader-stage=frag --target-env=vulkan1.2 entity.frag -o entity.frag.spv
```

(Task/mesh compile bằng `--target-env=vulkan1.2` để glslc phát SPIR-V 1.5 với
`OpExecutionMode LocalSize`; `vulkan1.3` sinh `LocalSizeId` đòi feature `maintenance4` — xem
Mở rộng 11.)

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

Ngoài ra còn các pipeline khác: `backgroundPipeline_` (graphics, sàn ray-traced — Mở rộng 9),
`entityPipeline_` (graphics, task + mesh + fragment cho 4096 decorative entity — Mở rộng 12),
`particlePipeline_` (graphics, vẽ particle: task + mesh + fragment từ Mở rộng 11, hoặc
vertex + fragment legacy) + `computePipeline_` (compute, mô phỏng particle — Mở rộng 8),
`entityUpdatePipeline_` / `entityCullPipeline_` / `writeTlasPipeline_` (compute, Step 9 GPU-driven
entities + GPU-written TLAS) và `mlpPipeline_` (compute, MLP quyết định enemy — Mở rộng 10).

### Bước 9 — Command buffer + vòng lặp

`recordCommandBuffer()` (primary, main thread) phối hợp với `recordSecondaryCommandBuffer()`
(2 worker thread — Mở rộng 11):

```
worker 0 (secondary[0]): viewport + scissor -> background RT (3 đỉnh) -> 4096 decorative entity
     (vkCmdDrawMeshTasksIndirectEXT 1 call) -> 3 sprite entities[0..2]
worker 1 (secondary[1]): viewport + scissor -> 3 sprite entities[3..5] -> particle task+mesh draw
primary (main thread, song song với 2 worker):
    barrier WAR (all consumers → COMPUTE) cho entity SSBO/args/visible
    vkCmdFillBuffer(argsBuffer, 0)       -- clear indirect args mỗi frame
    barrier TRANSFER_WRITE → COMPUTE_READ
    bind particle compute + descriptor + push (96 B) → vkCmdDispatch(64,1,1)      -- particle.comp
    timestamp particle_compute start/end
    barrier COMPUTE_WRITE → MESH_SHADER_READ (particle SSBO)
    bind entity_update + descriptor + push (16 B) → vkCmdDispatch(64,1,1)         -- 4096 entity sim
    timestamp entity_update start/end
    barrier COMPUTE_WRITE → COMPUTE_READ (entity SSBO)
    bind entity_cull + descriptor + push (16 B) → vkCmdDispatch(1,1,1)            -- cull + args
    timestamp entity_cull start/end
    barrier COMPUTE_WRITE → TASK/MESH/DRAW_INDIRECT/TRANSFER_READ
    vkCmdCopyBuffer(args → staging)      -- visibleCount readback
    bind write_tlas_instances + descriptor + push (16 B) → vkCmdDispatch(65,1,1)  -- 4102 instance
    timestamp write_tlas_instances start/end
    barrier COMPUTE_WRITE → AS_BUILD_READ
    build TLAS (4102 instance, GPU-written instance buffer)
    timestamp tlas_build start/end
    barrier AS_BUILD_WRITE → FRAGMENT_READ
    wait 2 worker thread ghi xong secondary
    begin render pass (clear màu nền 0.03, 0.03, 0.05, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS)
    vkCmdExecuteCommands(secondary[0], secondary[1])
    end render pass
    -- thứ tự vẽ: background -> 4096 decorative entity -> 6 gameplay entity -> particles (additive)
```

Trong secondary[0]: bind `backgroundPipeline_` + draw 3 đỉnh sàn RT → bind `entityPipeline_` +
descriptor set → **`vkCmdDrawMeshTasksIndirectEXT(entityArgsBuffer, 0, 1, 12)`** (4096 decorative
entity, 1 call) → bind `graphicsPipeline_` + vertex/index/descriptor + push 96 byte cho
`entities_[0..2]`. Secondary[1] như cũ: push 96 byte cho `entities_[3..5]` + particle task/mesh
draw. Task/mesh decorative entity dùng **không vertex buffer, không push constant**, per-entity
data qua SSBO + task payload (bindless texture `textureIndex`, tint hue ngẫu nhiên `flags`, 1 ray
query/pixel trong `entity.frag` traverse TLAS 4102 instance).

`render()` mỗi frame:

1. `vkWaitForFences` chờ frame slot trước xong.
2. Cập nhật UBO camera của frame (`view * projection`) — 1 lần/frame, dùng cho mọi sprite.
3. `vkAcquireNextImageKHR` lấy swapchain image.
4. Reset fence + primary command buffer; dispatch 2 worker thread ghi secondary; main thread
   ghi primary (compute + TLAS) rồi chờ worker và `vkCmdExecuteCommands` 2 secondary.
5. `vkQueueSubmit` với wait `imageAvailable`, signal `renderFinished` (1 lần/frame).
6. `vkQueuePresentKHR`.

`mainLoop()` mỗi vòng: `glfwPollEvents` → tính `dt = glfwGetTime() - previousTime` →
`updateGame(dt)` → `render()`. `--frames N` để tự thoát sau N frame.
Chi tiết xem **Mở rộng 4**.

### Bước 10 — Đồng bộ + validation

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

### Mở rộng 1 — Vertex buffer + index buffer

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

### Mở rộng 2 — Uniform buffer camera + descriptor set + push constant (model)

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

### Mở rộng 3 — Texture + sampler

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

### Mở rộng 4 — Input + vòng lặp game có delta time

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

### Mở rộng 5 — Nhiều sprite + camera + push constant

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

### Mở rộng 6 — Va chạm AABB + AI kẻ địch bằng FSM

Toàn bộ logic game nằm trong **`src/game.h` + `src/game.cpp`** — C++ thuần, không include
Vulkan/GLFW, không gọi API đồ hoạ. `main.cpp` chỉ đọc phím, gọi `updateEnemy()` cho từng
enemy, kiểm tra AABB và in log; `render()` chỉ đọc trạng thái để vẽ.

#### AABB collision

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

#### Enemy FSM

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

- Từ **Mở rộng 10**, `updateEnemy()` được tách thành `fsmNextState()` (bảng chuyển trạng thái
  thuần), `setEnemyState()` (đặt state + reset `stateTime` + tắt pulse Attack) và
  `updateEnemyBehavior()` (chỉ chạy hành vi của state hiện tại). Mặc định `main.cpp` để MLP
  quyết định trạng thái rồi gọi `updateEnemyBehavior()`; `fsmNextState()` vẫn là tham chiếu +
  fallback, còn `updateEnemy()` (dùng khi chạy `--fsm`) giữ nguyên hành vi bước 4–6.

#### Quan sát trạng thái bằng tint (trong push constant 96 byte)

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

#### Kiểm chứng

- `run.bat --frames 120`: 0 WARNING/ERROR; log khởi động liệt kê 4 enemy (`state=Idle`,
  `detect=1`, `attack=0.55`, `idle=0.9/1.2/1.5/1.8s`) và các chuyển `Idle -> Patrol`.
- Test điều khiển (giữ phím gửi vào cửa sổ, chụp ảnh + đọc log):
  `Idle -> Patrol` cả 4 enemy; player tới gần góc trên-phải: `enemy[2]: Patrol -> Chase ->
  Attack` kèm `Hit: player-enemy[2]`; chạy xuống góc dưới-trái: `enemy[2]: ... -> Chase ->
  Patrol`, `enemy[3]: Patrol -> Chase -> Attack` kèm `Hit: player-enemy[3]`; chạy lại gần giữa:
  `enemy[3]: ... -> Patrol`, `enemy[2]: Patrol -> Chase` — ảnh chụp khớp màu xám → xanh → vàng
  → đỏ ở từng giai đoạn (Idle/Patrol/Chase/Attack).
- Resize cửa sổ khi đang chạy FSM: `Swapchain recreated for 884x561`, 0 WARNING/ERROR.

### Mở rộng 7 — Nhiều texture bindless (descriptor indexing)

Thay vì bind cứng 1 `sampler2D` cho cả pipeline, binding 1 của descriptor set trở thành
**mảng runtime `sampler2D textures[]`** (bindless). Mỗi texture nằm ở một slot cố định; khi vẽ
từng entity, `textureIndex` trong push constant chọn slot cần sample. Không cần pipeline hay
descriptor set riêng cho từng texture, và mỗi frame chỉ bind descriptor set **một lần**.
Camera UBO, model matrix, FSM/tint, AABB, resize và input giữ nguyên hành vi.

#### Feature cần bật (Vulkan 1.2 descriptor indexing)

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

#### 4 texture + ánh xạ entity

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

#### Descriptor set layout + pool + ghi descriptor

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

#### Push constant 96 byte + shader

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

#### Kiểm chứng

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

#### Ghi chú / giới hạn

- `kMaxTextures = 8` là kích thước mảng descriptor; muốn thêm texture chỉ cần thêm file vào
  `kTextureFiles`, tăng `kTextureCount` (và slot tương ứng) — không cần sửa shader hay pipeline.
- Chưa dùng `VK_EXT_descriptor_buffer`, chưa có mipmap/array texture/sampler riêng cho từng
  texture; tất cả dùng chung 1 sampler và 1 descriptor set/frame như trước.
- `textures/sprite.png` + `tools/generate_sprite.py` của Mở rộng 3 vẫn giữ trong repo làm lịch
  sử; runtime hiện chỉ load 4 texture bindless nêu trên.

---

### Mở rộng 8 — Compute Shader: mô phỏng particle bằng GPU

Thêm một **compute pipeline độc lập** (`computePipeline_`) mô phỏng **16384 particle** trên
GPU mỗi frame. Toàn bộ trạng thái particle nằm trong một **SSBO** (binding 2, 512 KiB):
compute shader `particle.comp` đọc/ghi SSBO để cập nhật vị trí + vận tốc theo `dt`, sau đó
một **graphics pipeline riêng** (`particlePipeline_`, `particle.vert` + `particle.frag`) đọc
cùng SSBO và vẽ tất cả particle bằng **một instanced draw duy nhất**
`vkCmdDraw(4, 16384)` — không cần vertex buffer, không cần upload lại gì từ CPU. 6 entity,
FSM, AABB, 4 texture bindless, camera UBO, push constant 96 byte của sprite và resize giữ
nguyên hành vi.

> **Cập nhật từ Mở rộng 11:** đường vẽ mặc định của particle bây giờ là task + mesh shader
> (`particle.task` → `particle.mesh` → `particle.frag`, `vkCmdDrawMeshTasksEXT(1,1,1)`).
> Pipeline instanced `particle.vert` + `vkCmdDraw(4, 16384)` dưới đây được giữ làm fallback
> (`--legacy-particles` hoặc GPU không hỗ trợ `VK_EXT_mesh_shader`); barrier dùng
> `VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT` cho mesh path và `VK_PIPELINE_STAGE_VERTEX_SHADER_BIT`
> cho legacy.

Luồng một frame (tất cả trong cùng lần submit, cùng queue graphics+compute; từ Mở rộng 11
các lệnh trong render pass nằm ở secondary command buffer của 2 worker thread):

```
recordCommandBuffer(frameIndex) [primary] + recordSecondaryCommandBuffer() [2 worker]:
    barrier WAR  MESH_SHADER_EXT -> COMPUTE  (SSBO read -> SSBO write; legacy: VERTEX -> COMPUTE)
    timestamp start
    bind compute pipeline + descriptorSets_[frameIndex] + push constant compute (96 B)
    vkCmdDispatch(64, 1, 1)                  -- 64 workgroup × 256 invocation = 16384 particle
    timestamp end
    barrier RAW  COMPUTE -> MESH_SHADER_EXT  (SSBO write -> SSBO read; legacy: COMPUTE -> VERTEX)
    render pass (secondary command buffers):
        vẽ 6 sprite như cũ (bindless)
        bind particlePipeline_ + descriptorSets_[frameIndex]
        vkCmdDrawMeshTasksEXT(1, 1, 1)       -- 256 mesh workgroup × 64 invocation × 1 quad (4 đỉnh + 2 tam giác)
        [--legacy-particles: vkCmdDraw(4, 16384)]
    end render pass
```

#### SSBO particle (16384 × 32 byte)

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

#### Compute shader `particle.comp`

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

#### Descriptor binding 2 + pipeline layout + pipeline

- **Descriptor set layout** (dùng chung cho cả 3 pipeline) thêm binding 2:
  `VK_DESCRIPTOR_TYPE_STORAGE_BUFFER`, `descriptorCount = 1`, stage
  `VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT` (vertex đọc, compute ghi); từ
  Mở rộng 11 thêm `VK_SHADER_STAGE_MESH_BIT_EXT` cho binding 2 (và binding 0 camera UBO) khi
  pipeline task+mesh active → `VERTEX | COMPUTE | MESH` / `VERTEX | FRAGMENT | MESH`.
  `bindingFlags = {0, PARTIALLY_BOUND, 0}`; `bindingCount = 3`.
- **Descriptor pool**: thêm `kMaxFramesInFlight = 2` slot `VK_DESCRIPTOR_TYPE_STORAGE_BUFFER`.
- **`createDescriptorSets()`**: mỗi set ghi thêm 1 `VkWriteDescriptorSet` cho binding 2 với
  `VkDescriptorBufferInfo{particleBuffer_, 0, 524288}` — cả 2 set cùng trỏ vào **một** SSBO
  duy nhất (an toàn vì mọi truy cập được barrier tuần tự hóa trên cùng một queue).
- **`createComputePipeline()`** (gọi 1 lần trong `initVulkan()`): nạp `shaders/particle.comp.spv`,
  tạo `computePipelineLayout_` = `descriptorSetLayout_` + 1 push constant range
  `VK_SHADER_STAGE_COMPUTE_BIT`, offset 0, size 96 byte; `vkCreateComputePipelines`.
- **`createParticlePipeline()`** (gọi trong `initVulkan()` và cả trong `recreateSwapchain()`
  vì gắn với `renderPass_`): từ Mở rộng 11, nếu `useMeshParticles_` thì nạp
  `particle.task.spv` + `particle.mesh.spv` + `particle.frag.spv` (3 stage task/mesh/fragment,
  `TRIANGLE_LIST`, push constant 8 byte ở stage task); nếu không (fallback legacy) thì nạp
  `particle.vert.spv` + `particle.frag.spv` (`TRIANGLE_STRIP`, không push constant). Cả hai
  đều: **không** vertex binding/attribute; dynamic state `VIEWPORT + SCISSOR`; cull none;
  **additive blending** (`ONE, ONE` cho cả color và alpha); layout = `descriptorSetLayout_`.

Queue: dùng chung **queue family 0** (flags `GRAPHICS|COMPUTE|TRANSFER|SPARSE`, present = yes)
và cùng `graphicsQueue_`; compute + graphics nằm chung 1 `vkQueueSubmit` mỗi frame nên không
cần semaphore phụ hay queue riêng.

#### Đồng bộ: barrier + đo thời gian bằng GPU timestamp

Trong `recordCommandBuffer()` (trước `vkCmdBeginRenderPass`):

```cpp
// Stage đọc SSBO của particle: MESH_SHADER_EXT (task+mesh, Mở rộng 11) hoặc VERTEX (legacy).
const VkPipelineStageFlags particleConsumerStage =
    useMeshParticles_ ? VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT
                      : VK_PIPELINE_STAGE_VERTEX_SHADER_BIT;
// WAR: frame trước (mesh/vertex shader) đọc SSBO xong mới cho compute frame này ghi đè.
vkCmdPipelineBarrier(cmd, particleConsumerStage,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, ...);  // SHADER_READ -> SHADER_WRITE
// timestamp start (COMPUTE_SHADER) -> bind compute -> push constants -> vkCmdDispatch(64,1,1) -> timestamp end
// RAW: compute ghi SSBO xong thì mesh/vertex shader mới được đọc.
vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     particleConsumerStage, 0, ...);  // SHADER_WRITE -> SHADER_READ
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

#### Vẽ particle (legacy fallback): instanced draw + additive blend

(Đường vẽ mặc định từ Mở rộng 11 là task + mesh shader; phần này giữ pipeline `particle.vert`
làm fallback `--legacy-particles` / GPU thiếu `VK_EXT_mesh_shader`.)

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

#### Kiểm chứng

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

#### Ghi chú / giới hạn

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
  `particle.comp`; khẩu vị màu nằm trong `particle.mesh` (và `particle.vert` cho legacy).

---

### Mở rộng 9 — Ray Tracing (`VK_KHR_ray_query`): bóng và ánh sáng 2D

Bước này thêm **ray tracing inline bằng `VK_KHR_ray_query`** (không cần ray tracing pipeline /
shader binding table) để đổ **bóng ray-traced** và **chiếu sáng 2D** cho đúng 6 entity hiện có
(1 player + 4 enemy + 1 object) trên nền sàn. Mỗi fragment của sàn và của sprite bắn **đúng 1
tia** tới một đèn điểm màu cam đang quay quanh vùng chơi; rasterization, bindless textures,
compute particle, FSM/AABB, input và resize giữ nguyên.

#### Bước 0 — Kiểm tra khả năng RT trước khi sửa code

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

#### Extension, feature và hàm RT trong `src/main.cpp`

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

#### BLAS + TLAS: hộp mỏng cho sprite, 2 slot theo frame-in-flight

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

#### Descriptor binding 3 (TLAS) + `CameraUBO` có đèn quay quanh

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

#### Shader: 1 ray query / pixel trong `background.frag` và `sprite.frag`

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

#### Luồng 1 frame sau khi thêm RT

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

(Từ Mở rộng 11: compute + TLAS vẫn ở primary/main thread; phần render pass nằm trong 2
secondary command buffer của worker thread; particle dùng `vkCmdDrawMeshTasksEXT(1, 1, 1)`
với barrier `COMPUTE -> MESH_SHADER_EXT`.)

#### Kiểm chứng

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

#### Ghi chú / giới hạn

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

### Mở rộng 10 — MLP nhỏ trên Vulkan compute shader cho quyết định của enemy

Bước này thay **một phần quyết định trạng thái** của 4 enemy (Idle/Patrol/Chase/Attack) bằng
một **MLP nhỏ chạy hoàn toàn trên GPU bằng Vulkan compute shader** (`shaders/mlp.comp`), không
dùng DirectML/ONNX/PyTorch. Mỗi ~0.1 s (10 Hz, không phải mỗi frame) GPU tính forward pass cho
**cả 4 enemy trong một workgroup**, CPU đọc 4 vector xác suất qua staging buffer, log ra kèm
giá trị tham chiếu của FSM C++ rồi áp dụng `argmax` làm trạng thái mới. FSM C++ (`src/game.cpp`)
vẫn giữ nguyên làm **tham chiếu để so sánh** và **fallback** khi kết quả GPU không hợp lệ; cờ
`--fsm` tắt hẳn MLP để chạy lại đúng hành vi bước 4–6. AABB/`Hit`, input, resize, bindless
textures, particle compute và ray-query shadows không đổi.

#### Kiến trúc mạng và trọng số

```
input 8 ──► Dense 24 + ReLU ──► Dense 16 + ReLU ──► Dense 4 + softmax ──► argmax
```

| Lớp | Kích thước | Tham số | Offset trong mảng float phẳng |
|---|---|---|---|
| Input | 8 | — | — |
| Hidden 1 (`W1`, `b1`) | 8 → 24, ReLU | `24×8 + 24 = 216` | `W1 @ 0` (`[24][8]`, neuron-major), `b1 @ 192` |
| Hidden 2 (`W2`, `b2`) | 24 → 16, ReLU | `16×24 + 16 = 400` | `W2 @ 216` (`[16][24]`), `b2 @ 600` |
| Output (`W3`, `b3`) | 16 → 4, softmax | `4×16 + 4 = 68` | `W3 @ 616` (`[4][16]`), `b3 @ 680` |
| **Tổng** | | **684 float = 2736 byte** | `kMlpWeightCount = 684` |

- Thứ tự 4 output trùng `enum class EnemyState { Idle, Patrol, Chase, Attack }` (0..3).
- Softmax ổn định số học: trừ `max(logit)` trước khi `exp`; `action = argmax(prob)`.
- Trọng số **cố định** (không học online), nhúng thẳng trong `src/main.cpp` dưới dạng
  `constexpr std::array<float, kMlpWeightCount> kMlpWeights` (684 số, min −5.56, max 5.18,
  tất cả khác 0), upload **1 lần** lúc khởi tạo vào SSBO 2736 byte.
- Được **train offline** bằng numpy thuần (`tools/train_enemy_mlp.py`, không cần PyTorch/ONNX):
  seed `0xC0FFEE`, 120 000 mẫu train + 30 000 mẫu validation, Adam `lr = 3e-3` cosine decay,
  12 000 step, batch 256. Target là **bảng chuyển trạng thái của FSM** (`attackRadius = 0.55`,
  `detectRadius = 1.0`, Idle timeout tại `stateTimeNorm = 1.0`) → MLP học cách bắt chước FSM,
  validation accuracy **99.44 %** (168/30 000 sai, chủ yếu sát ngưỡng). Chạy lại script cho ra
  đúng 684 số như đã nhúng (`max_abs_diff = 0.0`).

#### Input (8 float) — CPU tính trong `submitMlpDecision()`

| # | Tên | Công thức | Ý nghĩa |
|---|---|---|---|
| 0 | `distNorm` | `clamp(dist / detectRadius, 0, 3)` | Khoảng cách player–enemy chuẩn hoá theo `detectRadius = 1.0` (ngưỡng `attack = 0.55`, `detect = 1.0`) |
| 1 | `angleNorm` | `clamp(atan2(dy, dx) / π, −1, 1)` | Hướng từ enemy tới player |
| 2 | `stateTimeNorm` | `clamp(stateTime / idleDuration, 0, 2)` | Thời gian ở trạng thái hiện tại, chuẩn hoá theo `idleDuration` (timeout Idle tại 1.0) |
| 3 | `playerMoving` | `0/1` | Player có đang giữ phím di chuyển không |
| 4–7 | one-hot state | `Idle, Patrol, Chase, Attack` | Trạng thái hiện tại của enemy |

`angleNorm` và `playerMoving` được đưa vào theo yêu cầu thiết kế (đủ 6–8 feature, sẵn sàng cho
policy học được sau này); vì target hiện tại là bảng FSM chỉ phụ thuộc khoảng cách + thời gian
+ trạng thái nên MLP gần như bỏ qua 2 input này.

#### Shader `shaders/mlp.comp` + descriptor set / pipeline riêng

- `#version 450`, `layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;` — **1
  invocation / enemy**, 4 invocation = 4 enemy, nên mỗi lần chỉ `vkCmdDispatch(1, 1, 1)`.
- Binding 0: `readonly buffer MlpWeights { float weights[]; }` — SSBO 2736 byte.
- Binding 1: `buffer MlpIo { MlpEnemyIo enemies[4]; }` — SSBO 256 byte; mỗi phần tử **64 byte**
  (std430, khớp `MlpEnemyIo` trong C++ với `static_assert`):
  `vec4 inputA` (offset 0), `vec4 inputB` (16), `vec4 prob` (32), `int action` (48), `int pad[3]`
  (52). CPU ghi `inputA/inputB`, shader ghi `prob/action`.
- Descriptor set layout **riêng** (`mlpDescriptorSetLayout_`: 2 storage buffer, stage `COMPUTE`),
  pipeline layout + compute pipeline **riêng** (`mlpPipeline_`, tạo trong `createMlpPipeline()`),
  descriptor set riêng (`mlpDescriptorSet_`, cấp từ pool chung). Pool `createDescriptorPool()`
  tăng lên **3 set** (`kMaxFramesInFlight + 1`) và **4 storage-buffer slot**
  (`kMaxFramesInFlight` particle + 2 MLP).
- 3 buffer nhỏ, đều ưu tiên `DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` (ReBAR trên RX 7600),
  fallback `HOST_VISIBLE | HOST_COHERENT`:
  - `mlpWeightsBuffer_`: 2736 byte, `STORAGE_BUFFER`, upload 1 lần bằng `vkMapMemory` rồi unmap.
  - `mlpIoBuffer_`: 256 byte, `STORAGE_BUFFER | TRANSFER_SRC`, map thường trực để CPU ghi input.
  - `mlpStagingBuffer_`: 256 byte, `TRANSFER_DST`, map thường trực để CPU đọc kết quả.
- Timestamp query pool tăng từ 4 lên **6 query**: 4 query particle (2/frame-in-flight) +
  `kMlpTimestampBase = 4` và `+1` ghi quanh `vkCmdDispatch` của MLP (chỉ trên các tick 10 Hz).
- `MlpDecision` (CPU) giữ snapshot lúc submit: `stateBefore`, `fsmSuggestion`, `dist`,
  `stateTimeNorm`, `simTime` để log/kiểm tra sau khi GPU trả kết quả.

#### Chạy bất đồng bộ ~10 Hz (không chặn frame)

```
mainLoop mỗi frame:
    glfwPollEvents(); tính dt; simulationTime_ += dt
    pollMlpResult()               -- vkGetFenceStatus: nếu fence signaled thì đọc staging + timestamps (không chờ)
    updateGame(dt)                -- input/player, applyMlpDecisions(), updateEnemyBehavior() cho 4 enemy, AABB/Hit
    submitMlpDecisionIfDue(dt)    -- cộng dồn dt, đủ 0.1 s thì submit batch mới (fence async)
    render()                      -- particle compute + TLAS + render pass + present như cũ
```

- `mlpDecisionAccumulator_` khởi tạo bằng `kMlpDecisionPeriod = 0.1f` → batch đầu tiên được gửi
  ngay cuối frame 1; sau đó cứ đủ 100 ms (độc lập FPS) gửi tiếp. Trong ~120 frame (≈1 s) có
  đúng 10 batch.
- `submitMlpDecision()` ghi feature vectors từ trạng thái game hiện tại, ghi command buffer
  `mlpCommandBuffer_` (one-time): timestamp → barrier `HOST_WRITE → SHADER_READ` → bind
  pipeline/descriptor → `vkCmdDispatch(1,1,1)` → timestamp → barrier `SHADER_WRITE → TRANSFER_READ`
  → `vkCmdCopyBuffer(mlpIoBuffer_ → mlpStagingBuffer_, 256 byte)` → submit lên `graphicsQueue_`
  với `mlpFence_`. Hàm **không chờ** GPU.
- Mỗi lúc chỉ có 1 job MLP in-flight. Nếu tick 0.1 s sau mà job cũ chưa xong (GPU quá tải),
  `submitMlpDecision()` mới `vkWaitForFences` + thu kết quả cũ trước khi ghi đè IO buffer.
  `vkDeviceWaitIdle` lúc thoát cũng retire job cuối (nếu có) để fence sạch.
- `collectMlpResult()` (gọi khi fence signaled) đọc 2 timestamp MLP, copy 256 byte từ staging
  (memory coherent), rồi **kiểm tra hợp lệ** từng enemy: 4 xác suất hữu hạn trong `[−0.001, 1.001]`,
  tổng ≈ 1 (`|sum − 1| ≤ 0.01`), `action` ∈ 0..3 và đúng bằng `argmax(prob)`, độ tự tin
  `prob[action] ≥ kMlpFallbackConfidence = 0.34`. Không đạt → `valid = false`.
- `applyMlpDecisions(playerPos)` (trong `updateGame()`, trước khi enemy hành động): nếu kết quả
  hợp lệ **và** trạng thái enemy chưa đổi kể từ lúc submit (`stateBefore` khớp) thì gọi
  `setEnemyState(enemy, mlpAction)`; ngược lại gọi `fsmNextState(enemy, playerPos)` làm
  **FSM fallback** (và log `FSM-fallback`). Giữa các tick 10 Hz, enemy chỉ chạy
  `updateEnemyBehavior()` theo trạng thái hiện tại (Patrol/Chase/Attack vẫn mượt mỗi frame).
- `--fsm`: `mlpEnabled_ = false` → không gọi `pollMlpResult`/`submitMlpDecision`/`applyMlpDecisions`,
  `updateGame()` gọi `updateEnemy()` mỗi frame như bước 4–6; log `[FSM]` và
  `MLP summary: disabled (--fsm pure C++ FSM fallback mode).`

#### Refactor FSM trong `src/game.h` / `src/game.cpp`

| Hàm | Vai trò |
|---|---|
| `fsmNextState(enemy, playerPos)` | Bảng chuyển trạng thái thuần (distance trước, rồi `stateTime` cho Idle), không sửa enemy; dùng làm tham chiếu + fallback |
| `setEnemyState(enemy, next)` | Đặt state, reset `stateTime = 0`, tắt pulse scale khi rời Attack |
| `updateEnemyBehavior(enemy, playerPos, bounds, dt)` | Tăng `stateTime`/`rot` rồi chạy hành vi của state hiện tại (không tự chuyển state) — dùng khi MLP quyết định |
| `updateEnemy(...)` | Ghép 3 bước trên, giữ nguyên hành vi FSM bước 4–6 — dùng cho `--fsm` |

#### Log và so sánh với FSM

Mỗi batch (10 Hz) in 4 dòng `[MLP]`; mỗi lần đổi trạng thái thấy rõ `| state Old -> New`:

```
[MLP] t=0.91s enemy[1]: MLP action=Patrol p=[Idle=0.375 Patrol=0.625 Chase=0.000 Attack=0.000] conf=0.625 | FSM ref=Patrol (agree) dist=1.25 stateTimeNorm=1.01 | state Idle -> Patrol
[MLP] t=3.00s enemy[2]: MLP action=Chase p=[Idle=0.000 Patrol=0.000 Chase=1.000 Attack=0.000] conf=1.000 | FSM ref=Chase (agree) dist=0.97 stateTimeNorm=1.50 | state Patrol -> Chase
[MLP] t=3.50s enemy[2]: MLP action=Attack p=[Idle=0.000 Patrol=0.000 Chase=0.000 Attack=1.000] conf=1.000 | FSM ref=Attack (agree) dist=0.40 stateTimeNorm=0.42 | state Chase -> Attack
```

- `t=` là `simulationTime_` lúc submit snapshot; `p=[...]` là 4 xác suất softmax; `conf` là
  xác suất của action được chọn; `FSM ref=...` là `fsmNextState()` tại cùng thời điểm
  (`(agree)` / `(differ)` so `argmax` với FSM); `dist` (world unit) và `stateTimeNorm` là 2
  feature chính.
- Fallback in `FSM-fallback action=<FSM chọn> (mlp argmax=<...>) p=[...]`, thêm `(stale snapshot)`
  nếu state đã đổi trong lúc chờ GPU.
- Log khởi động:

```
MLP compute pipeline created (mlp.comp: 8 -> 24 -> 16 -> 4, ReLU + softmax, 4 invocations in 1 workgroup = 4 enemies/dispatch, 684 weights = 2736 bytes in SSBO).
MLP GPU resources created: weights 2736 bytes (684/684 non-zero, uploaded once via vkMapMemory), IO 256 bytes (4 enemies x 64 bytes), staging 256 bytes, async decision command buffer + fence.
MLP descriptor set written (binding 0: weights SSBO 2736 bytes, binding 1: enemy IO SSBO 256 bytes).
Timestamp query pool created (6 queries = 2 particle pairs + 2 MLP inference, 64 valid bits, timestampPeriod = 10 ns/tick).
  enemy policy: MLP compute shader (mlp.comp): 8 -> 24 -> 16 -> 4 ReLU/softmax, 684 fixed weights (2736 bytes) in SSBO, 4 enemies per dispatch every 100 ms (10.0 Hz), async staging readback; FSM kept as reference + fallback.
  MLP inputs/enemy: [dist/detectRadius, atan2(dy,dx)/pi, stateTime/idleDuration, playerMoving | one-hot Idle/Patrol/Chase/Attack]; weights W1[24][8] b1[24] W2[16][24] b2[16] W3[4][16] b3[4].
```

- Tổng kết khi thoát:

```
MLP summary: 10 GPU dispatches (100.0 ms period), 40 enemy decisions (4 per batch), inference avg 0.0099 ms (min 0.0083 ms, max 0.0212 ms); MLP state changes 1, FSM fallbacks 0, agreement with FSM reference 40/40 (100.0%).
```

#### Kiểm chứng

- `build.bat`: build sạch, **0 warning** (GCC `-Wall -Wextra`); **8** shader SPIR-V được compile
  (thêm `mlp.comp`). Chạy lại `python tools/train_enemy_mlp.py` cho đúng 684 trọng số đã nhúng.
- `run.bat --frames 120`: exit 0, **0** dòng `[Vulkan WARNING/ERROR]`, stderr rỗng; 10 GPU
  dispatches, 40 enemy decisions, inference avg **0.0099 ms** (min 0.0083, max 0.0212); MLP đổi
  trạng thái `enemy[1] Idle -> Patrol` tại `t=0.91s`, FSM fallbacks **0**, agreement
  **40/40 (100 %)**; particle avg 0.004 ms; wall 0.990 s = **121.2 FPS** (các lần chạy khác:
  inference avg 0.010–0.016 ms, `t=0.90–0.91 s`, 0.990–0.999 s ≈ 120–121 FPS — chênh lệch
  trong nhiễu đo).
- `run.bat --frames 120 --fsm`: exit 0, 0 validation; `[FSM] enemy[1]: Idle -> Patrol
  (dist=1.25214)` đúng baseline bước 4–6; `MLP summary: disabled ...`; 0.997 s = 120.4 FPS.
- Resize cửa sổ (ẩn, 300 frame, đổi sang 900×600): `Swapchain recreated for 884x561` 2 lần,
  0 validation, 25 dispatches, 100 decisions, inference avg 0.0091 ms, state changes 4,
  fallbacks 0, agreement 100/100; wall 2.514 s = 119.3 FPS — fence/staging/command buffer MLP
  không phụ thuộc swapchain nên không cần tạo lại khi resize.
- Visual test 3000 frame (kịch bản WASD + chụp 7 ảnh như bước 6–8): 0 validation, 250
  dispatches, 1000 decisions, inference avg 0.0099 ms (min 0.0095, max 0.0108); **14 lần đổi
  trạng thái** đúng chuỗi FSM (4 × `Idle -> Patrol`; enemy[2] `Patrol -> Chase -> Attack ->
  Chase -> Patrol`; enemy[3] `Patrol -> Chase -> Attack -> Chase -> Patrol`; enemy[2]
  `Patrol -> Chase -> Attack`), **3 `Hit:`** giống bản FSM (enemy[2], enemy[3], enemy[2]),
  fallbacks **0**, agreement **1000/1000 (100 %)**; particle avg 0.004 ms, wall 24.998 s =
  **120.0 FPS** (không giảm so với bước 6: 25.052 s). Ảnh chụp xác nhận hình ảnh không đổi:
  sàn/đèn/bóng ray-traced, particle, 4 texture bindless, enemy đổi màu xám → xanh → vàng → đỏ
  theo trạng thái do MLP chọn (ví dụ `attack`: enemy[2] đỏ nhấp nháy áp sát player;
  `back_patrol_and_chase`: enemy[2] vàng đuổi theo player).
- Ghi chú: các ngưỡng thời gian trong visual test lệch ±0.1 s giữa các lần chạy do lịch 10 Hz
  và thời điểm gửi phím, nhưng chuỗi trạng thái + Hit giữ nguyên.

#### Ghi chú / giới hạn

- MLP ở đây **bắt chước FSM** (học từ chính bảng chuyển trạng thái) chứ chưa phải policy thông
  minh hơn: mục tiêu của bước là chứng minh pipeline inference MLP trên Vulkan compute chạy ổn
  định, không phá các tính năng cũ, và so sánh trực tiếp với FSM. Muốn "khôn" hơn cần đổi
  target/hàm thưởng và train lại (script numpy có thể sửa trực tiếp).
- Trọng số **cố định** sau khi build (không online learning); đổi trọng số = train lại bằng
  `tools/train_enemy_mlp.py`, copy 684 số vào `kMlpWeights` rồi build lại (các `static_assert`
  kiểm tra kích thước/offset layout).
- Quyết định chỉ cập nhật **10 lần/giây** → trạng thái có thể trễ tối đa ~0.1 s so với FSM
  per-frame (thấy rõ ở `t=0.90–0.91 s` khi `Idle -> Patrol`). Với game hiện tại tốc độ enemy
  0.2–0.66 unit/s nên không ảnh hưởng va chạm; có thể giảm `kMlpDecisionPeriod` xuống 0.05 s
  nếu muốn mượt hơn.
- Mỗi batch chỉ 1 workgroup × 4 invocation nên inference rất nhỏ (~0.01 ms GPU); chi phí chính
  là 1 lần submit + fence mỗi 0.1 s. Chưa tách compute queue/timeline semaphore (dùng chung
  `graphicsQueue_` như particle). Nếu nhiều enemy hơn 4 phải tăng `local_size_x`/`kMlpEnemyCount`
  hoặc dispatch nhiều workgroup.
- Thanh ghi/SSBO của MLP nằm ngoài descriptor set chính (set 0) nên không ảnh hưởng pipeline
  sprite/background/particle/TLAS.

---

### Mở rộng 11 — Mesh Shader (`VK_EXT_mesh_shader`) + ghi command buffer đa luồng

Bước này thay pipeline vẽ particle instanced (`particle.vert` + `vkCmdDraw(4, 16384)`) bằng
**task shader + mesh shader** (`VK_EXT_mesh_shader`) và chuyển việc ghi lệnh vẽ của render
pass sang **2 worker thread** ghi secondary command buffer song song, trong khi vẫn giữ
nguyên compute particle, bindless textures, ray query, MLP compute, FSM/AABB, resize, input,
timestamp profiling và additive blend.

#### Bước 0 — Probe trước khi sửa code

Probe độc lập (biên dịch bằng `g++` + `-lvulkan-1`, chạy trên RX 7600, validation bật) xác
nhận:

- GPU: **AMD Radeon RX 7600**, device API **1.4.367**, driver `0x8001a8`.
- Device extension: **`VK_EXT_mesh_shader` có mặt** (`specVersion = 1`); `VK_NV_mesh_shader`
  không có.
- `VkPhysicalDeviceMeshShaderFeaturesEXT`: **`taskShader = 1`**, **`meshShader = 1`**,
  `multiviewMeshShader = 1`, `primitiveFragmentShadingRateMeshShader = 1`,
  `meshShaderQueries = 0`.
- `VkPhysicalDeviceMeshShaderPropertiesEXT`: task invocations **1024**, task payload
  **16384 B**, task shared memory **32768 B**, max task workgroup count
  `[4294967295, 65535, 65535]`; mesh invocations **256**, max mesh workgroup count
  `[65535, 65535, 65535]`, max output **256 đỉnh / 256 primitive / 8192 layer**, output
  memory **32768 B**, output components **128**.
- Queue family: family 0 có `queueCount = 8`, flags `0xf` (graphics + compute + transfer +
  sparse), present hỗ trợ — đủ chỗ cho 2 worker command pool riêng.
- Tạo `VkDevice` với `VK_EXT_mesh_shader` + `taskShader = 1` + `meshShader = 1`; load
  `vkCmdDrawMeshTasksEXT` qua `vkGetDeviceProcAddr` thành công.
- Tạo primary pool + **2 worker pool** trên graphics family 0, 2 worker thread ghi 4
  secondary command buffer (2/worker) song song × 3 vòng, primary `vkCmdExecuteCommands`
  trong render pass rồi submit lên family 0 + fence: **OK**, validation **0** message.

Vì probe kết luận extension + feature + command pool đa luồng đều đủ, bước này triển khai
đầy đủ task + mesh shader (không cần phương án "mesh tĩnh tối giản"); pipeline
`particle.vert` cũ vẫn được giữ làm fallback (`--legacy-particles` hoặc GPU thiếu extension).

#### Task shader + mesh shader cho particle

Hằng số CPU (`src/main.cpp`):

```cpp
constexpr uint32_t kParticleCount = 16384;
constexpr uint32_t kParticleMeshInvocations = 64;   // 1 invocation = 1 particle = 4 đỉnh + 2 tam giác
constexpr uint32_t kParticleMeshWorkgroups = kParticleCount / kParticleMeshInvocations;  // 256
// 64 × 4 = 256 đỉnh, 64 × 2 = 128 tam giác / workgroup (RX 7600: max 256 / 256)
```

`shaders/particle.task` (1 task workgroup, 1 invocation):

```glsl
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
taskPayloadSharedEXT uint payloadParticleCount;
layout(push_constant) uniform ParticleMeshPushConstants {
    uint particleCount;
    uint workgroupCount;
} pc;
void main() {
    payloadParticleCount = pc.particleCount;
    EmitMeshTasksEXT(pc.workgroupCount, 1u, 1u);   // 256 mesh workgroup
}
```

`shaders/particle.mesh` (64 invocation/workgroup, mỗi invocation đọc 1 particle từ SSBO):

```glsl
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
layout(triangles, max_vertices = 256, max_primitives = 128) out;   // tổng của CẢ workgroup
taskPayloadSharedEXT uint payloadParticleCount;
layout(location = 0) out vec4 fragColor[];
layout(location = 1) out vec2 fragUV[];
void main() {
    const uint base = gl_WorkGroupID.x * 64u;
    const uint valid = min(64u, payloadParticleCount > base ? payloadParticleCount - base : 0u);
    SetMeshOutputsEXT(valid * 4u, valid * 2u);     // uniform trong workgroup
    const uint local = gl_LocalInvocationID.x;
    if (local >= valid) return;
    const Particle p = particleBuffer.particles[base + local];   // set 0, binding 2
    // fade/boost/màu plasma-cyan→tím, ember-hổ phách→cam giống hệt particle.vert
    const uint v = local * 4u;   // 4 đỉnh: (-1,-1) (1,-1) (1,1) (-1,1)
    // gl_MeshVerticesEXT[v+i].gl_Position = camera.viewProj * vec4(p.pos + corner * p.size, 0, 1)
    // fragUV[v+i] = corner; fragColor[v+i] = color;
    gl_PrimitiveTriangleIndicesEXT[local * 2u + 0u] = uvec3(v, v + 1u, v + 2u);
    gl_PrimitiveTriangleIndicesEXT[local * 2u + 1u] = uvec3(v, v + 2u, v + 3u);
}
```

- `particle.frag` giữ nguyên (đĩa sáng thủ tục từ `fragUV`, additive blend `ONE, ONE`),
  không cần sửa vì mesh shader xuất đúng `location 0` (`fragColor`) và `location 1` (`fragUV`).
- **Không vertex buffer, không instancing**: mỗi invocation tự sinh 4 đỉnh + 2 tam giác từ
  particle trong SSBO; workgroup cuối xử lý `valid` (chống đọc quá `particleCount` nếu số
  particle không chia hết cho 64 — hiện `static_assert` bắt buộc chia hết).
- **Pipeline** (`createParticlePipeline()`):
  - 3 stage: `VK_SHADER_STAGE_TASK_BIT_EXT` (`particle.task.spv`),
    `VK_SHADER_STAGE_MESH_BIT_EXT` (`particle.mesh.spv`), `VK_SHADER_STAGE_FRAGMENT_BIT`
    (`particle.frag.spv`).
  - Pipeline layout giữ `descriptorSetLayout_`, thêm push constant range
    `VK_SHADER_STAGE_TASK_BIT_EXT`, offset 0, size `sizeof(ParticleMeshPushConstants)` = **8 byte**
    (`particleCount`, `workgroupCount`); legacy layout không có range này.
  - `TRIANGLE_LIST`, không vertex input, cull none, dynamic `VIEWPORT + SCISSOR`, additive
    blend y như cũ, `renderPass_` + subpass 0.
  - Descriptor set layout: binding 0 (camera UBO) thêm `VK_SHADER_STAGE_MESH_BIT_EXT`
    (`VERTEX | FRAGMENT | MESH`), binding 2 (particle SSBO) thêm `MESH_BIT_EXT`
    (`VERTEX | COMPUTE | MESH`).
- **Vẽ** (trong secondary của worker 1):
  ```cpp
  const ParticleMeshPushConstants particlePush{kParticleCount, kParticleMeshWorkgroups};
  vkCmdPushConstants(cmd, particlePipelineLayout_, VK_SHADER_STAGE_TASK_BIT_EXT, 0,
                     sizeof(particlePush), &particlePush);
  cmdDrawMeshTasks_(cmd, 1, 1, 1);   // 1 task workgroup -> 256 mesh workgroup
  ```
  `cmdDrawMeshTasks_` là `PFN_vkCmdDrawMeshTasksEXT` load một lần sau `vkCreateDevice`.
- **Đồng bộ**: `particleConsumerStage = useMeshParticles_ ? VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT
  : VK_PIPELINE_STAGE_VERTEX_SHADER_BIT` dùng cho cả barrier WAR (`consumer → COMPUTE`) và
  RAW (`COMPUTE → consumer`) quanh `vkCmdDispatch` của `particle.comp`; timestamp queries
  không đổi.
- **Fallback**: `--legacy-particles` (hoặc GPU thiếu extension / `taskShader` / `meshShader`)
  dùng lại pipeline `particle.vert` + `vkCmdDraw(4, kParticleCount)`; log nói rõ
  `Mesh shader summary: INACTIVE ...`, không bao giờ báo ACTIVE khi chưa tạo được pipeline mesh.

#### Ghi command buffer đa luồng (2 worker thread + secondary command buffer)

- **Tài nguyên worker** (`struct RecordingWorker`): 1 `VkCommandPool` riêng (cờ
  `RESET_COMMAND_BUFFER_BIT`, queue family = graphics family 0), `kMaxFramesInFlight = 2`
  secondary command buffer (`VK_COMMAND_BUFFER_LEVEL_SECONDARY`), 1 `std::thread` persistent,
  `std::mutex` + `std::condition_variable`, generation counter, `done`, `std::exception_ptr`.
  Tổng cộng **2 worker thread, 2 pool, 4 secondary** (2 worker × 2 frame slot).
- **Chia việc**:
  - Worker 0 (`secondary[0]`): set viewport + scissor → bind `backgroundPipeline_` + draw 3
    đỉnh sàn RT → bind `graphicsPipeline_` + vertex/index/descriptor + push 96 byte cho
    `entities_[0..2]` (player + enemy[1] + enemy[2]).
  - Worker 1 (`secondary[1]`): set viewport + scissor → bind `graphicsPipeline_` + push cho
    `entities_[3..5]` (enemy[3] + enemy[4] + object) → bind `particlePipeline_` + push task
    constant + `vkCmdDrawMeshTasksEXT(1, 1, 1)` (legacy: `vkCmdDraw(4, 16384)`).
  - Main thread (primary): barrier + compute particle + timestamp + barrier + MLP fence poll
    + TLAS instance update/build + barrier, **song song** với 2 worker.
- **Đồng bộ CPU**: mỗi frame `render()` gọi `dispatchRecordingWorkers(imageIndex, frameIndex)`
  (bump generation + notify 2 worker) ngay trước khi record primary; primary gọi
  `waitForRecordingWorkers()` trước `vkCmdBeginRenderPass`, gom lỗi worker (nếu có) bằng
  `std::rethrow_exception`, rồi:
  ```cpp
  vkCmdBeginRenderPass(cmd, &renderPassInfo, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
  vkCmdExecuteCommands(cmd, 2, secondaries.data());   // worker 0 rồi worker 1
  vkCmdEndRenderPass(cmd);
  ```
  Thứ tự thực thi vẫn là background → sprites → particles; không dùng
  `VK_SUBPASS_CONTENTS_INLINE` trong subpass này.
- **Secondary inheritance**: `renderPass_`, `subpass = 0`, `framebuffer =
  swapchainFramebuffers_[imageIndex]`, cờ `ONE_TIME_SUBMIT | RENDER_PASS_CONTINUE`; viewport
  + scissor nhận qua dynamic state **trong từng secondary** (không kế thừa từ primary).
- **An toàn đa luồng / resize / cleanup**:
  - Mỗi pool chỉ được worker thread của nó reset/ghi; `vkWaitForFences` trên slot
    `frameIndex` (đầu `render()`) bảo đảm primary cũ (execute secondary đó) đã xong trước khi
    worker reset lại secondary cho slot mới.
  - `entities_`, `swapchainExtent_`, `descriptorSets_`, pipeline... chỉ đọc trong lúc worker
    ghi; main thread chỉ sửa `entities_` (trong `updateGame`) khi worker đang rảnh (đã chờ
    bằng `waitForRecordingWorkers` ở frame trước).
  - `recreateSwapchain()` chạy sau `vkQueuePresentKHR` khi worker đã xong nên không có race;
    `cleanupSwapchain()` + `createParticlePipeline()` tạo lại pipeline mesh/legacy gắn với
    `renderPass_` mới; pool/secondary/thread giữ nguyên.
  - `cleanup()` gọi `shutdownRecordingWorkers()` (set `stop`, notify, `join`) **trước khi**
    `vkDestroyCommandPool` và trước khi hủy pipeline/render pass.
  - Chỉ main thread gọi `vkQueueSubmit` (1 lần/frame trên `graphicsQueue_`); worker không
    chạm queue hay swapchain.
- **Log khởi động** (ví dụ):
  ```
  Mesh shader support (VK_EXT_mesh_shader):
    VK_EXT_mesh_shader                   = 1
    taskShader (feature)                 = 1
    meshShader (feature)                 = 1
    ...
    -> taskShader + meshShader available: particle.task + particle.mesh pipeline ENABLED.
  Mesh shader function via vkGetDeviceProcAddr:
    vkCmdDrawMeshTasksEXT = loaded
  Particle TASK+MESH graphics pipeline created (VK_EXT_mesh_shader: particle.task -> 256 mesh workgroups x 64 invocations, 4 vertices + 2 triangles per particle from SSBO, vkCmdDrawMeshTasksEXT(1,1,1), additive blend).
  Multi-thread command buffer recording (secondary command buffers):
    worker 0: own command pool (graphics family 0) + 2 secondary command buffer(s) (one per frame in flight)
    worker 1: own command pool (graphics family 0) + 2 secondary command buffer(s) (one per frame in flight)
    2 worker threads started: worker 0 records the ray-traced background + entities[0..2], worker 1 records entities[3..5] + the particle task/mesh draw; ...
  ```
- **Log tổng kết** (ví dụ `run.bat --frames 120`):
  ```
  Particle summary: 16384 particles, 120 frames, 120 GPU timer samples, compute dispatch avg 0.003 ms (min 0.003 ms, max 0.008 ms); wall 0.990 s = 121.2 FPS.
  Mesh shader summary: ACTIVE (VK_EXT_mesh_shader task + mesh): 256 mesh workgroups x 64 invocations, 65536 mesh vertices + 32768 triangles per frame; no instanced particle.vert draw.
  Recording summary: 2 worker threads, 2 dedicated command pools (graphics family 0), 4 secondary command buffers; 240 secondary recordings in 120 frames (2/frame in parallel), avg parallel window 0.332 ms (includes main-thread compute/TLAS + worker recording); secondaries executed by the primary and submitted once per frame on the graphics queue.
  MLP summary: 10 GPU dispatches (100.0 ms period), 40 enemy decisions (4 per batch), inference avg 0.0103 ms (min 0.0081 ms, max 0.0222 ms); MLP state changes 1, FSM fallbacks 0, agreement with FSM reference 40/40 (100.0%).
  ```

#### Lỗi gặp phải khi tích hợp (và cách sửa)

1. **`OpExecutionMode LocalSizeId is used but maintenance4 feature was not enabled`**
   (validation ERROR ở `vkCreateShaderModule` cho cả task + mesh): glslc `--target-env=vulkan1.3`
   phát SPIR-V 1.6 với `OpExecutionModeId LocalSizeId`; pipeline không bật `maintenance4`.
   → compile `particle.task` / `particle.mesh` bằng `--target-env=vulkan1.2` (SPIR-V 1.5,
   `OpExecutionMode LocalSize 64 1 1` / `1 1 1`, vẫn có `OpCapability MeshShadingEXT` +
   `OpExtension "SPV_EXT_mesh_shader"`).
2. **`descriptor [Set 0, Binding 2/0] ... stageFlags was VERTEX|COMPUTE (or VERTEX|FRAGMENT)`**:
   `particle.mesh` đọc UBO camera (binding 0) và particle SSBO (binding 2) nên
   `createDescriptorSetLayout()` phải thêm `VK_SHADER_STAGE_MESH_BIT_EXT` vào stageFlags
   của binding 0 và 2 khi `useMeshParticles_` (binding 1 texture + binding 3 TLAS vẫn
   fragment-only).
3. **`FATAL: vkQueueSubmit failed (VkResult = -4)` (VK_ERROR_DEVICE_LOST)** ở lần chạy đầu:
   shader khai báo `layout(triangles, max_vertices = 4, max_primitives = 2)` (tưởng là
   per-invocation) nhưng đây là **tổng output của cả workgroup**; 64 invocation ghi 256 đỉnh /
   128 tam giác vượt giới hạn khai báo → device lost (validation không bắt được vì là lỗi
   runtime của shader). → sửa thành `max_vertices = 256, max_primitives = 128`; từ đó
   0 validation, không còn device lost.

#### Kiểm chứng

- `build.bat` (clean, xoá `build/`): configure + build **14/14** target, **0 warning**, **0
  error** (GCC 16.2 `-Wall -Wextra`); **10** shader SPIR-V được compile + copy cạnh exe
  (`sprite.vert/frag`, `background.vert/frag`, `particle.comp/vert/frag/task/mesh`,
  `mlp.comp`).
- `run.bat --frames 120`: exit 0, **0** dòng `[Vulkan WARNING/ERROR]`, stderr rỗng; log có
  `Mesh shader support` (`VK_EXT_mesh_shader = 1`, `taskShader = 1`, `meshShader = 1`,
  `maxMeshWorkGroupInvocations = 256`, `maxMeshOutputVertices = 256`,
  `maxMeshOutputPrimitives = 256`), `vkCmdDrawMeshTasksEXT = loaded`,
  `Particle TASK+MESH graphics pipeline created ...`, `2 worker threads started ...`;
  120 dòng `[Particles]` với dispatch **avg 0.003 ms** (min 0.003, max 0.008); tổng kết
  **121.2 FPS** (0.990 s — không tụt so với baseline bước 7: 120.7–121.2 FPS); `Mesh shader
  summary: ACTIVE ...` (256 mesh workgroup × 64 invocation, 65536 đỉnh + 32768 tam giác);
  `Recording summary`: 2 worker, 2 pool, 4 secondary, 240 lần record trong 120 frame, avg
  parallel window **0.332 ms**; MLP 10 dispatch / 40 decision, inference avg 0.0103 ms,
  fallback 0, agreement 40/40 (100 %).
- **A/B FPS 600 frame** (cùng cửa sổ, không chụp ảnh):
  - Mesh (mặc định): 600 frame / 5.002 s = **120.0 FPS**, 0 validation, 1200 secondary
    recordings, avg window 0.352 ms, MLP 200 decision / fallback 0 / agreement 198/200.
  - Legacy (`--legacy-particles`): 600 frame / 4.996 s = **120.1 FPS**, 0 validation,
    `Mesh shader summary: INACTIVE (legacy particle.vert instanced draw, 16384 quads/frame;
    --legacy-particles)`, avg window 0.327 ms, MLP agreement 200/200.
  → FPS không đổi (cả hai cùng bị khóa vsync); chi phí mesh shader không làm giảm hiệu năng
  so với instanced draw.
- **Resize live** (`--frames 700`, mesh): đổi kích thước cửa sổ 2 lần khi đang chạy
  (`1000×640` → `1400×860`), log `Swapchain recreated for 984x601`, `Swapchain recreated for
  1384x821` (2 lần), **0** validation, 700 frame / 6.004 s = 116.6 FPS (thấp hơn nhẹ vì
  script chụp ảnh màn hình trong lúc chạy), 1400 secondary recordings, 4 MLP state changes,
  fallback 0, agreement 240/240; ảnh chụp sau resize xác nhận viewport/scissor mới được ghi
  đúng trong secondary (particle + sprite + sàn RT phủ kín cửa sổ mới, không lệch vị trí).
  Legacy resize (`--frames 400 --legacy-particles`): 0 validation, `Swapchain recreated`
  2 lần, 112.7 FPS (cùng overhead chụp ảnh), `Mesh shader summary: INACTIVE ...`.
- **So sánh ảnh mesh vs legacy** (1440×810, cùng kịch bản): ảnh chụp `mesh` và `legacy`
  giống nhau về bố cục/màu/particle (plasma cyan→tím, ember cam, additive sáng cộng lên
  sprite + sàn RT, 4 texture bindless, nhãn GUARD/CHASE/OBSTACLE) — mesh shader thay thế
  đúng hình ảnh của instanced draw.
- **Visual test 3000 frame** (kịch bản WASD + chụp 7 ảnh như bước 7, đường mesh): **0**
  validation, stderr rỗng; 3000 frame / 25.078 s = **119.6 FPS**; MLP 251 dispatch / 1004
  decision, inference avg 0.0094 ms, fallback **0**, agreement **1004/1004 (100 %)**;
  **14** lần đổi trạng thái đúng chuỗi FSM cũ, **3 `Hit:`** (`player-enemy[2]`,
  `player-enemy[3]`, `player-enemy[2]`); particle avg 0.004 ms; 6000 secondary recordings.
  Ảnh `attack` xác nhận enemy[2] đỏ áp sát player, particle + bóng RT + nền vẫn vẽ đúng.
- `run.bat --frames 120 --fsm`: 0 validation, 0.999 s = **120.1 FPS**, log
  `[FSM] enemy[1]: Idle -> Patrol (dist=1.2523)`; mesh vẫn ACTIVE (task + mesh chạy độc lập với
  MLP/FSM).
- `run.bat --help`: in thêm `--legacy-particles`.

#### Ghi chú / giới hạn

- `max_vertices` / `max_primitives` trong `layout(triangles, ...)` là **tổng output của cả
  mesh workgroup**; 64 invocation × (4 đỉnh, 2 tam giác) = 256 / 128, nằm dưới giới hạn RX 7600
  (256 / 256). Nếu tăng `kParticleMeshInvocations` phải kiểm tra lại 2 giới hạn này
  (`static_assert` trong `main.cpp` đã chặn sẵn ở 256/256).
- `kParticleCount` phải chia hết cho `kParticleMeshInvocations` (hiện 16384 / 64 = 256 mesh
  workgroup); mesh shader vẫn có nhánh `valid` cho workgroup cuối nếu cần đổi sang số không
  chia hết (khi đó bỏ `static_assert` tương ứng và tăng `kParticleMeshWorkgroups` lên phép
  chia trần).
- Mesh shader ở đây chỉ dùng cho particle (đàn 16384 quad); 6 sprite vẫn dùng pipeline
  vertex/index cổ điển vì cần vertex buffer + push constant model/tint/textureIndex + ray
  query trong fragment.
- Ghi đa luồng: 2 worker chỉ record secondary command buffer; `vkQueueSubmit` vẫn ở main
  thread, 1 submit/frame trên graphics family 0 (đúng yêu cầu external synchronization của
  Vulkan). Cửa sổ ghi song song trung bình ~0.33 ms chủ yếu do phần main thread (compute +
  TLAS), nên lợi ích CPU của đa luồng ở đây là cấu trúc đúng chuẩn + trải việc record lệnh
  vẽ, không phải tăng FPS (FPS bị khóa bởi vsync/GPU).
- Chưa bật `maintenance4`: task/mesh compile bằng `--target-env=vulkan1.2` (SPIR-V 1.5);
  các shader khác vẫn `--target-env=vulkan1.3` như cũ.
- Trên GPU không có `VK_EXT_mesh_shader` (hoặc thiếu `taskShader`/`meshShader`), app không
  ném lỗi mà tự fallback legacy và log `Mesh shader summary: INACTIVE ...` — đúng tinh thần
  "không giả vờ hỗ trợ".

---

### Mở rộng 12 — Hướng B (GPU-driven entities + GPU-written TLAS instances)

Bước này đưa toàn bộ **4096 decorative entity** lên GPU (simulate + cull + draw) và làm cho
**TLAS instance buffer được viết hoàn toàn bởi GPU** (`write_tlas_instances.comp`), thay cho
cách cũ CPU map + ghi 6 instance mỗi frame. Ray query trong `sprite.frag` / `entity.frag` /
`background.frag` vẫn traverse cùng 1 TLAS 4102 instance (6 gameplay + 4096 decorative), đổ bóng
ray-traced cho cả 2 nhóm.

#### Probe Step 9 (bắt buộc trước khi sửa code)

Chạy chương trình probe độc lập (`vk_probe_step9.cpp` trong thư mục temp,
compile `g++ -std=c++20 -lvulkan-1`) trên RX 7600 (validation bật) xác nhận:

- **Extension** cần thiết hiện diện:
  - `VK_KHR_acceleration_structure` (spec 13)
  - `VK_KHR_ray_query` (spec 1)
  - `VK_KHR_deferred_host_operations` (spec 4)
  - `VK_KHR_buffer_device_address` (spec 1)
  - `VK_EXT_mesh_shader` (spec 1)
- **Feature** enabled: `accelerationStructure = 1`, `rayQuery = 1`, `bufferDeviceAddress = 1`,
  `taskShader = 1`, `meshShader = 1`.
- **Queue family 0**: `timestampValidBits = 64`, `timestampPeriod = 10.0 ns/tick`,
  `timestampComputeAndGraphics = 1` (graphics + compute dùng chung pool timestamp).
- `vkCmdDrawMeshTasksEXT`, `vkCmdDrawMeshTasksIndirectEXT`, `vkCmdDrawMeshTasksIndirectCountEXT`,
  `vkGetBufferDeviceAddress` đều load được qua `vkGetDeviceProcAddr`.
- Tạo buffer `STORAGE_BUFFER | TRANSFER_DST | INDIRECT` (32 byte) DEVICE_LOCAL thành công.
- Tạo buffer `ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY | STORAGE_BUFFER | SHADER_DEVICE_ADDRESS`
  (4102 × 64 byte = 262 KiB) DEVICE_LOCAL, bind + lấy device address **OK** (`0x202500000`).
- `vkCmdWriteTimestamp` tại stage `VK_PIPELINE_STAGE_MESH_SHADER_BIT_EXT` và
  `VK_PIPELINE_STAGE_ACCELERATION_STRUCTURE_BUILD_BIT_KHR` (cùng compute) đọc lại **non-zero**,
  validation **0 error / 0 warning** (12 tick delta = 120 ns).
- Layout `VkAccelerationStructureInstanceKHR` xác nhận **64 byte**, đúng thứ tự byte:
  12 `float` transform row-major [0..47], `customIndex` 24-bit | `mask` 8-bit ở [48],
  `sbtOffset` 24-bit | `flags` 8-bit ở [52], `accelerationStructureReference` `uint64` little-endian
  ở [56..63] (truyền bằng push constant `blasAddressLo / blasAddressHi`).

Kết quả: **PROBE RESULT: ALL PREREQUISITES PRESENT** → triển khai không bị chặn.

#### 4096 decorative entity GPU-driven (không FSM/MLP, không CPU transform)

| Giai đoạn | Shader / Pipeline | Mô tả |
|---|---|---|
| **Simulate** | `entity_update.comp` | 64 invocation × 64 workgroup = 4096 entity. `pos += vel*dt`, `rot += rotSpeed*dt`, bounce biên màn hình (safe radius `0.5*scale*sqrt(2)` giống `keepInsideView(..., rotating=true)`). SSBO 4096 × 64 byte (`EntityGPU { pos, vel, rot, rotSpeed, scale, textureIndex, flags }`), `HOST_VISIBLE | DEVICE_LOCAL` (ReBAR) fallback như particle SSBO. Push constant 16 byte (`dt`, `time`, `halfW`, `halfH`). |
| **Cull + indirect args** | `entity_cull.comp` | 1 workgroup × 256 invocation, loop toàn bộ 4096 entity, test bounding circle `r = 0.5*scale*1.414` vs `halfW/halfH`, append index visible vào `visibleIndices[]` (SSBO binding 5) bằng shared atomic, ghi `VkDrawMeshTasksIndirectCommandEXT { ceil(visible/64), 1, 1 }` vào offset 0 của args buffer (binding 6, DEVICE_LOCAL, `STORAGE | TRANSFER_DST | TRANSFER_SRC | INDIRECT`). `vkCmdFillBuffer` clear args mỗi frame trước compute. Readback 32 byte vào staging buffer host-coherent để log `visibleCount`. |
| **Draw** | `entity.task` + `entity.mesh` + `entity.frag` | `vkCmdDrawMeshTasksIndirectEXT(argsBuffer, 0, 1, sizeof(VkDrawMeshTasksIndirectCommandEXT))` trong secondary[0] (sau background, trước 6 gameplay sprite). **Task**: 1 invocation/workgroup, đọc `args[0..11]`, batch = 64 entity, defensive empty emit `EmitMeshTasksEXT(0,0,0)` hoặc `EmitMeshTasksEXT(1,1,1)`. **Mesh**: 64 invocation, mỗi invocation đọc 1 entity qua visible list, `SetMeshOutputsEXT(256, 128)` (4 đỉnh + 2 tam giác × 64), bindless texture `textureIndex`, tint hue ngẫu nhiên (flags bit 0). **Frag**: clone `sprite.frag` (sample bindless, tint, **1 ray query/pixel** tới đèn elip, shadow ray traverse TLAS 4102 instance). |

#### GPU-written TLAS instance buffer (4102 instance = 6 gameplay + 4096 decorative)

| Giai đoạn | Shader / Pipeline | Mô tả |
|---|---|---|
| **Upload gameplay** | CPU → SSBO | 6 gameplay entity (player + 4 enemy MLP/FSM + object) vẫn simulate trên CPU, mỗi frame upload vào `gameplayEntityBuffers_[frameIndex]` (binding 7, 6 × 64 byte, `HOST_VISIBLE | DEVICE_LOCAL` fallback). |
| **Write instances** | `write_tlas_instances.comp` | 65 workgroup × 64 = 4102 invocation. Đọc SSBO decorative (binding 4) + SSBO gameplay (binding 7), ghi **4102 `VkAccelerationStructureInstanceKHR`** (64 byte) vào TLAS instance buffer slot `frameIndex` (binding 8, DEVICE_LOCAL, usage `AS_BUILD_INPUT_READ_ONLY | STORAGE_BUFFER | SHADER_DEVICE_ADDRESS`). Transform row-major 3×4: `Rz(rot) * S(scale)` + dịch `pos`, row 2 = `{0, 0, 0.12, 0}` (kRtBoxThickness), `customIndex = instanceId`, `mask = 0xFF`, `flags = FORCE_OPAQUE`, `accelerationStructureReference = blasAddress`. Push constant 16 byte (`blasAddressLo/Hi`, `gameplayCount=6`, `totalCount=4102`). |
| **Build TLAS** | `vkCmdBuildAccelerationStructuresKHR` | Mỗi frame, TLAS rebuild từ instance buffer GPU-ghi (4102 primitive). Barrier: `COMPUTE_SHADER_WRITE → ACCELERATION_STRUCTURE_BUILD_READ` sau `write_tlas_instances`, `ACCELERATION_STRUCTURE_BUILD_WRITE → FRAGMENT_READ` sau build. Log `TLAS=4102 instances (6 gameplay + 4096 decorative)`. |
| **Ray query** | `sprite.frag` / `entity.frag` / `background.frag` | Cùng code ray query 1 tia/pixel, traverse **cả 4102 instance** (bóng đổ từ 6 gameplay + 4096 decorative). |

#### Pipeline / resource mới

- **Graphics pipeline** `entityPipeline_` (`entity.task` + `entity.mesh` + `entity.frag`), layout dùng shared `descriptorSetLayout_` (binding 0 UBO, 1 bindless, 3 TLAS, 4 entity SSBO, 5 visible list, 6 args, 7 gameplay SSBO, 8 TLAS instances), push constant **không có** (per-entity data qua SSBO + task payload).
- **3 compute pipeline** share 1 layout (`entityComputePipelineLayout_`: `descriptorSetLayout_` + push constant 16 byte): `entityUpdatePipeline_` (`entity_update.comp`), `entityCullPipeline_` (`entity_cull.comp`), `writeTlasPipeline_` (`write_tlas_instances.comp`).
- **Buffer**: entity SSBO (256 KiB), visible list (16 KiB), indirect args (32 B, DEVICE_LOCAL, `INDIRECT`), per-slot gameplay SSBO (384 B), per-slot staging args readback (32 B), TLAS instance buffer (256 KiB × 2 slot, DEVICE_LOCAL, AS build input + storage + device address).

#### Timestamp / log

- **5 stage × 2 timestamp / frame-slot** (particle_compute, entity_update, entity_cull, write_tlas, tlas_build) + 2 MLP = `kTimestampQueryCount = kMaxFramesInFlight × 10 + 2`.
- Log mỗi 30 frame: `[Step 9] frame N: particle_compute=X ms, entity_update=X ms, entity_cull=X ms, write_tlas_instances=X ms, tlas_build=X ms (GPU) | visible=4096/4096 post=4096 postGX=64, TLAS=4102 instances (6 gameplay + 4096 decorative), FPS=XXX`.
- Summary cuối: trung bình/min/max mỗi stage + FPS.

#### Kiểm chứng

| Test | Kết quả |
|---|---|
| `build.bat` | 0 warning, 0 error |
| `run.bat --frames 240` | **exit 0**, **0 validation WARNING/ERROR**, FPS **119.8** (particle 0.003 ms, entity_update 0.001 ms, entity_cull 0.008 ms, write_tlas 0.002 ms, tlas_build 0.494 ms), visible 4096/4096, TLAS 4102 instances |
| `run.bat --frames 120 --fsm` | exit 0, 0 validation, **119.3 FPS**, MLP disabled, entity GPU-driven + TLAS GPU-written vẫn chạy |
| `run.bat --frames 120 --legacy-particles` | exit 0, 0 validation, **119.5 FPS**, particle legacy instanced draw, entity GPU-driven + TLAS GPU-written chạy |
| Resize (1000×660 → 984×621) | `Swapchain recreated` 2 lần, **0 validation**, FPS 113–118, viewport/scissor đúng |
| Visual 3000 frame | **0 validation**, particle avg 0.004 ms, tlas_build avg 0.49 ms, 119.6 FPS; 4096 decorative sprite nhìn thấy di chuyển + xoay + đổ bóng RT, 6 gameplay + 16384 particle vẫn đúng |

---

### Mở rộng 13 — Step 10: TLAS incremental update + Timeline semaphore + Pipeline cache + Memory allocator + --no-vsync

Bước này tối ưu bottleneck TLAS build (0.495 ms → 0.006 ms), hiện đại hóa đồng bộ frame bằng timeline semaphore, thêm pipeline cache để build lần 2 nhanh hơn, gom cấp phát bộ nhớ, và thêm cờ `--no-vsync` để chạy FPS tối đa.

#### Probe Step 10 (bắt buộc trước khi sửa code)

Chạy chương trình probe độc lập (`vk_probe_step10.cpp` trong thư mục temp) trên RX 7600 xác nhận:

- **Extension** cần thiết hiện diện:
  - `VK_KHR_timeline_semaphore` (spec 1)
  - `VK_KHR_maintenance4` (spec 2)
- **Feature** enabled: `timelineSemaphore = 1`, `bufferDeviceAddress = 1`, `descriptorIndexing = 1`
- **Queue family 0**: `timestampValidBits = 64`, hỗ trợ graphics + compute + transfer
- `VkPhysicalDeviceAccelerationStructurePropertiesKHR`:
  - `minAccelerationStructureScratchOffsetAlignment = 256`
  - `maxInstanceCount = 16777216` (đủ cho 4102 instance)
- `descriptorBindingAccelerationStructureUpdateAfterBind = 1` (hỗ trợ UPDATE mode)

Kết quả: **PROBE RESULT: ALL PREREQUISITES PRESENT** → triển khai không bị chặn.

#### 1. TLAS Incremental Update (UPDATE mode)

Thay vì rebuild toàn bộ TLAS mỗi frame (`VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR`), dùng **UPDATE mode** (`VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR`) khi:
- Số instance không đổi (luôn 4102 = 6 gameplay + 4096 decorative)
- BLAS reference không đổi (luôn cùng 1 BLAS hộp mỏng)
- Chỉ transform instance thay đổi (giống `write_tlas_instances.comp` ghi tiếp)

| Tham số | BUILD mode | UPDATE mode |
|---|---|---|
| `mode` | `VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR` | `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` |
| `flags` | `PREFER_FAST_TRACE` | `PREFER_FAST_BUILD` |
| `srcAccelerationStructure` | `VK_NULL_HANDLE` | `dstAccelerationStructure` (in-place update) |
| `dstAccelerationStructure` | TLAS mới | Cùng TLAS (in-place) |

**Barrier đồng bộ**:
- Sau `write_tlas_instances.comp`: `COMPUTE_SHADER_WRITE → ACCELERATION_STRUCTURE_BUILD_READ`
- Sau build TLAS: `ACCELERATION_STRUCTURE_BUILD_WRITE → FRAGMENT_READ`

**Kết quả RX 7600**:
- BUILD mode (`--tlas-rebuild`): **0.492 ms** avg
- UPDATE mode (mặc định): **0.006 ms** avg (**~80× nhanh hơn**)

Cờ `--tlas-rebuild` ép buộc full rebuild mỗi frame để so sánh/A/B test.

#### 2. Timeline Semaphore (VK_KHR_timeline_semaphore)

Thay thế mảng `VkFence` per-frame bằng **1 timeline semaphore** (`VK_SEMAPHORE_TYPE_TIMELINE`):
- Tạo 1 lần lúc init (`vkCreateSemaphore` với `VkSemaphoreTypeCreateInfo`)
- Mỗi frame `vkQueueSubmit` signal với giá trị tăng dần (`framesSubmitted_`: 1, 2, 3...)
- **Không wait** trên timeline semaphore (fence-based double-buffering vẫn đảm bảo đúng pacing frame)
- Timeline semaphore dùng để **theo dõi tiến độ GPU** (debug/profiling), không block CPU
- Cleanup: `vkDestroySemaphore(timelineSemaphore_)`

Log khởi động: `Synchronization objects created (2 frames in flight, 3 swapchain images, timeline semaphore).`

#### 3. Pipeline Cache (VkPipelineCache)

- Tạo `VkPipelineCache` lúc init, load file `pipeline.cache` nếu tồn tại
- Truyền `pipelineCache_` vào mọi `vkCreateGraphicsPipelines` / `vkCreateComputePipelines`
- Lần 1: tạo pipeline bình thường, cache rỗng
- Lần 2+: Vulkan tìm binary có sẵn trong cache → **tạo pipeline nhanh hơn**
- Lúc exit: serialize cache ra file `pipeline.cache` cạnh exe (`vkGetPipelineCacheData`)

Log:
```
Pipeline cache created (first run, no cache file found)
Pipeline cache loaded from .../pipeline.cache (52 bytes)
Pipeline cache saved to .../pipeline.cache (39108 bytes)
```

#### 4. Memory Sub-allocator Tối Giản

Gom tracking cấp phát `VkBuffer`/`VkImage`:
- `createBuffer()` / `createAddressableBuffer()` cộng dồn `totalDeviceAllocated_` (VRAM) và `totalHostAllocated_` (RAM)
- Log summary lúc exit:

```
Memory allocation summary:
  Device-local (VRAM): X.XX MB
  Host-visible (RAM):  Y.YY MB
  Total:               Z.ZZ MB
```

Không phá vỡ SSBO particle/entity/TLAS instance hiện có.

#### 5. Cờ `--no-vsync`

- Thêm cờ dòng lệnh `--no-vsync`
- `chooseSwapPresentMode()` ưu tiên: `MAILBOX` → `IMMEDIATE` → fallback `FIFO`
- Log present mode đang dùng: `Present mode: IMMEDIATE (--no-vsync)`
- Mặc định (không cờ): `FIFO` (vsync, khóa 60-120 FPS tuỳ monitor)

**Kết quả RX 7600**:
- Mặc định (FIFO): **120 FPS** (khóa vsync)
- `--no-vsync` (IMMEDIATE): **773 FPS** (FPS thực của GPU)

#### 6. Kiểm chứng

| Test | Kết quả |
|---|---|
| `build.bat` | 0 warning, 0 error |
| `run.bat --frames 240` | exit 0, 0 validation, **119.8 FPS** (UPDATE mode, tlas_build 0.006 ms) |
| `run.bat --frames 120 --fsm` | exit 0, 0 validation, **119.6 FPS** |
| `run.bat --frames 120 --legacy-particles` | exit 0, 0 validation, **119.6 FPS** |
| `run.bat --frames 120 --no-vsync` | exit 0, 0 validation, **773 FPS** (IMMEDIATE) |
| `run.bat --frames 60 --tlas-rebuild` | exit 0, 0 validation, **121.2 FPS** (BUILD mode, tlas_build 0.492 ms) |
| Resize (1280×720 → 984×621) | `Swapchain recreated` 2 lần, 0 validation, FPS 113–118 |
| Pipeline cache lần 2 | `Pipeline cache loaded ... (39108 bytes)` |

#### Pipeline / Resource mới (Step 10)

- **Timeline semaphore**: `timelineSemaphore_` (1 per app, signaled mỗi frame)
- **Pipeline cache**: `pipelineCache_`, file `pipeline.cache` cạnh exe
- **Memory tracker**: `totalDeviceAllocated_`, `totalHostAllocated_` (log lúc exit)

---

### Mở rộng 14 — Step 11: Probe-first + RT soft shadows/reflections + scale flag + profiling CPU/GPU

Bước này nâng ray tracing từ 1 tia bóng/pixel cố định thành **bóng mềm N tia/pixel** (`--rt-samples`), thêm **phản chiếu trên sàn** (`--reflections`), đưa số entity/particle về **runtime** (`--entity-count`, `--particle-count`), sửa timeline semaphore thành **signal-only**, làm rõ điều kiện **BUILD/UPDATE** của TLAS, và bổ sung **profiling GPU từng stage + CPU từng phase** để giải thích headroom của `--no-vsync`.

#### Probe Step 11 (bắt buộc trước khi sửa code)

1. **Đo baseline Step 10** (`HEAD = 8b1e4ba`, `--no-vsync --frames 180/240`, binary có gắn timestamp CPU tạm ngoài repo `%TEMP%\opencode\step11_probe_proj`):
   - 1106–1219 FPS (1 tia bóng/pixel, không reflection), GPU render pass chỉ **~0.41–0.42 ms**.
   - CPU frame ~0.82–0.85 ms, trong đó `vkQueuePresentKHR` **~0.54–0.70 ms**, record ~0.10–0.14 ms, acquire ~0.04–0.05 ms, submit ~0.05–0.13 ms → bottleneck nằm ở **đường CPU submit/present + back-pressure swapchain**, GPU còn dư địa lớn. Đây là lý do phải profiling CPU/GPU trước khi thêm chi phí RT.
2. **Thuộc tính TLAS/RT** trên RX 7600 (`vk_probe_step11.cpp`):
   - `maxInstanceCount = 16,777,216`, `minAccelerationStructureScratchOffsetAlignment = 256` (khớp scratch alignment đang dùng) → đủ chỗ cho `6 + K` instance tới `K = 262,144`.
   - `timestampValidBits = 64`, `timestampPeriod = 10 ns/tick`.
3. **`VK_EXT_descriptor_buffer`**: **có sẵn** trên driver (`extension available = 1`, `descriptorBuffer = 1`, `combinedImageSamplerDescriptorSingleArray = 1`, `maxSamplerDescriptorBufferRange = maxResourceDescriptorBufferRange = 4294967295`). Bước này **chỉ probe + log lúc khởi động** (`VK_EXT_descriptor_buffer (log only) = available (feature=1, not enabled/used)`), không chuyển descriptor set/pool sang descriptor buffer.
4. **Kết quả**: đủ điều kiện triển khai; baseline xác nhận phải giữ `--rt-samples 1` làm A/B 1 tia/pixel và phải đo cả CPU lẫn GPU để không kết luận sai bottleneck.

#### 1. RT soft shadows (`--rt-samples N`)

- `CameraUBO` tăng **80 → 96 byte**: thêm `vec4 rtParams` (x = số tia bóng, y = reflections 0/1, z = bán kính đĩa đèn `0.16`, w = simulation time). Cả 8 shader dùng `CameraUBO` được cập nhật layout 96 byte (`background.vert/frag`, `sprite.vert/frag`, `entity.mesh/frag`, `particle.vert/mesh`).
- Cờ `--rt-samples N` nhận **1 / 2 / 4 / 8** (mặc định **4**); giá trị khác báo lỗi và thoát.
- `shadowVisibility()` (giống nhau trong `background.frag`, `sprite.frag`, `entity.frag`):
  - Mỗi pixel bắn N tia trong mặt phẳng `z = 0` tới N mẫu trên **đĩa đèn** bán kính `kLightDiskRadius = 0.16` quanh tâm đèn quay quanh.
  - Mẫu kiểu golden-angle: `theta = i * 2.399963 + pixelHash * 2π`, bán kính `sqrt((i + 0.5) / N)`; `pixelHash = hash12(gl_FragCoord.xy)` cố định theo pixel (không noise theo thời gian → không nhấp nháy).
  - Mỗi tia vẫn dùng `gl_RayFlagsOpaqueEXT | gl_RayFlagsCullBackFacingTrianglesEXT | gl_RayFlagsTerminateOnFirstHitEXT`, `tMax = max(dist - 0.02, 0)`; mặt thoát của hộp chính entity bị back-face cull nên chỉ entity khác chắn tia.
  - `rtShadow = số tia không bị chặn / N` → bóng có penumbra mềm; vật liệu sprite/sàn trộn giữa vùng sáng và ambient theo `rtShadow`.
- **`--rt-samples 1` giữ đúng baseline 1 tia/pixel**: chỉ 1 tia tới tâm đèn (không jitter), cùng `tMax`, cùng cờ ray flag → dùng để A/B với Step 10. Đo được **858.6 FPS** no-vsync, render pass **0.689 ms**.
- Chi phí tăng gần tuyến tính theo N: render pass 0.689 ms (N=1) → 1.435 ms (N=2) → 2.775 ms (N=4) → 5.212 ms (N=8) ở 1280×720, 4096 entity trang trí.

#### 2. Hình học hộp RT + phản chiếu sàn (`--reflections`)

- **Hộp RT có chiều cao tỉ lệ với sprite** (`write_tlas_instances.comp`): mỗi entity vẫn là hộp đơn vị 12 tam giác nhưng trục Z không còn cố định `[-0.06, +0.60]`:
  - `zBottom = -0.5 * kRtBoxThickness = -0.06` (`kRtBoxThickness = 0.12`) → `z = 0` luôn nằm trong hộp, tia bóng trong mặt phẳng sàn không đổi hành vi.
  - `zTop = max(e.scale * kRtBoxReflectionScale, 0.06)` với `kRtBoxReflectionScale = 1.0` → phần nhô lên trên sàn cao bằng `scale` của sprite (sprite nhỏ phản chiếu ngắn, sprite lớn dài hơn).
  - Row 2 ma trận instance: `(0, 0, zExtent, zCenter)` với `zCenter = 0.5 * (zTop + zBottom)`. Hằng số `kRtBoxThickness` / `kRtBoxReflectionScale` phải khớp giữa `src/main.cpp`, `write_tlas_instances.comp` và `background.frag`.
- **Trong `background.frag`** khi `rtParams.y > 0.5`:
  - `viewDir = normalize(fragViewDir)` (do `background.vert` xuất ra), `mirrorDir = reflect(viewDir, +Z)`; tia bắt đầu tại `(fragWorldPos, 0)` và đi lên, chạm thành hộp hoặc mặt trên của hộp phía trên sàn.
  - Từ hit: `instanceCustomIndex` + `primitiveIndex` + barycentric → dựng lại vị trí local trong hộp đơn vị → UV theo mặt:
    - Mặt trên/dưới (`|z| ≈ 0.5`): UV billboard `(x + 0.5, 0.5 - y)`.
    - Thành bên: `u` theo phương tangent của thành, `v = 1 - worldZ / wallTop` (đọc `zScale`, `zOffset` từ object-to-world để biết chiều cao thật của từng entity), nên thành hộp mang ảnh billboard lật dọc.
  - Texture lấy qua bindless: instance `< 6` → `textureIndex` từ gameplay SSBO (binding 7); instance `>= 6` → `textureIndex` + `flags` từ entity SSBO (binding 4); entity có cờ tint → nhân màu HSV giống `entity.mesh` (`hash11` + `hsv2rgb`, 85% greyscale + `*1.35`). `coverage = smoothstep(0.02, 0.60, texel.a)` để texel trong suốt không bị vẽ thành ô đục.
  - Tia trượt / texel trong suốt → màu nền tối `reflectionBackground(hitT) = (0.012, 0.018, 0.040) / (1 + 0.15 * hitT)` (tối dần theo khoảng cách).
  - `spriteShade = 0.45 + 0.65 * clamp(pool * intensity, 0, 1)` (gần vùng sáng của đèn thì phản chiếu rõ hơn); `gloss = 0.34 + 0.35 * (1 - clamp(-viewDir.z, 0, 1))` (góc nhìn càng xiên càng bóng); `rgb = mix(floorRgb, reflColor, gloss)`.
  - **Ngân sách tia phản chiếu**: luôn có 1 tia gương; khi `--rt-samples` nhỏ thì thêm tia blur để tổng số tia sàn không quá cao: N=1 → **3 tia** (1 + 2 blur), N=2 → **2 tia** (1 + 1 blur), N=4/8 → **1 tia**. Tia blur lệch trong nón bán kính `kBlurRoughness = 0.055` quanh tia gương, xoay golden-angle + `pixelHash` (blur cố định, không noise thời gian); log `[RT] reflections: ... ray(s)/floor pixel`.
- Ảnh hưởng: thêm **~0.5–0.7 ms** render pass ở 1280×720 (N=4: 2.775 → 3.454 ms; N=1 + reflections: 0.689 → ~2.86 ms vì có 3 tia sàn).
- Ghi chú: đây là xấp xỉ có chủ đích — sprite gốc là billboard phẳng nằm trên `z = 0` nên không thể tự phản chiếu chính nó; hộp được kéo cao theo `scale` để tia phản chiếu có bề mặt thật để bắt và sample texture, cho cảm giác sàn bóng phản chiếu sprite (không phải mirror vật lý của mặt phẳng 2D).

#### 3. Scale flag runtime (`--entity-count K`, `--particle-count P`)

- `--entity-count K` (bội số 64, `64..262144`, mặc định **4096**; đã test **16384**, **65536**):
  - Entity SSBO `K × EntityGPU`, visible list `K × uint32`, gameplay SSBO vẫn 6 entity.
  - `entity_update.comp`: dispatch `ceil(K / 64)` workgroup (local 64).
  - `entity_cull.comp`: 1 workgroup × 256 quét hết `K` entity, ghi visible list + args `{ceil(visible / 64), 1, 1}`; indirect draw tự suy ra số task/mesh workgroup từ args.
  - `write_tlas_instances.comp`: dispatch `ceil((6 + K) / 64)` workgroup; TLAS có **6 + K** instance (4102 / 16390 / 65542 với K = 4096 / 16384 / 65536).
- `--particle-count P` (bội số 64, `64..1048576`, mặc định **16384**; đã test **65536**):
  - Particle SSBO `P × 32` byte (`P = 65536` → 2 MiB).
  - `particle.comp`: dispatch `ceil(P / 256)` workgroup.
  - `particle.task`: push constant `{particleCount, workgroupCount = ceil(P / 64)}`, payload = `P`, phát `EmitMeshTasksEXT(ceil(P / 64), 1, 1)`.
  - `particle.mesh`: xử lý workgroup cuối không đủ 64 particle (`valid = min(64, P - base)` → `SetMeshOutputsEXT(valid * 4, valid * 2)`), không đọc quá SSBO.
  - Legacy `particle.vert` (`--legacy-particles`): `vkCmdDraw(4, P, 0, 0)`.
- Log khởi động in đúng số workgroup/byte theo runtime (không còn hard-code 4096/16384); `[Step 9]` in `visible=.../K`, `TLAS=6+K instances`.

#### 4. Điều kiện TLAS BUILD / UPDATE

- Mỗi slot frame-in-flight có 1 TLAS; `forceBuild = firstSlotUse || tlasRebuild_ || instanceCountChanged`:
  - `firstSlotUse = !tlasSlot.built` → BUILD lần đầu cho slot 0 và slot 1 (log `TLAS mode: BUILD (slot 0 first use)`, `BUILD (slot 1 first use)`).
  - `tlasRebuild_` (`--tlas-rebuild`) → BUILD mọi frame (log `(forced by --tlas-rebuild)` một lần).
  - `instanceCountChanged = lastTlasInstanceCount_ != 0 && lastTlasInstanceCount_ != totalTlasInstanceCount_` → frame đổi số instance tự chuyển sang BUILD, frame sau trở lại UPDATE (log `BUILD (instance count cũ -> mới)`).
- Các frame còn lại dùng `VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR` in-place (`srcAccelerationStructure = dstAccelerationStructure`, `PREFER_FAST_BUILD`); đã bỏ điều kiện "dính BUILD" của bản trước.
- Kết quả RX 7600 (4096 entity): UPDATE **~0.001–0.008 ms**/frame; `--tlas-rebuild` BUILD avg **0.470 ms**/frame.

#### 5. Timeline semaphore signal-only + thứ tự fence/acquire

- `vkQueueSubmit` signal **2 semaphore**: `renderFinishedSemaphores_[imageIndex]` (binary, per swapchain image) và `timelineSemaphore_` với value `framesSubmitted_` (1, 2, 3, ...) qua `VkTimelineSemaphoreSubmitInfo`.
- **Timeline semaphore chỉ được signal, không bao giờ được wait** (không nằm trong wait list của submit/present, không `vkWaitSemaphores`/`vkWaitForFences` trên timeline) → chỉ theo dõi tiến độ GPU; pacing frame vẫn do fence per-slot (`inFlightFences_`) đảm bảo.
- `vkQueuePresentKHR` chỉ chờ `renderFinishedSemaphores_[imageIndex]` (`waitSemaphoreCount = 1`, `pWaitSemaphores = signalSemaphores` trỏ vào phần tử đầu).
- `vkWaitForFences(slot)` được dời lên **trước** `vkAcquireNextImageKHR` → semaphore `imageAvailableSemaphores_[slot]` chắc chắn đã hoàn tất wait của frame trước khi acquire lại (tránh validation warning "semaphore has pending operations"), đồng thời UBO/gameplay/timestamp của slot an toàn để ghi đè.
- Cleanup: `vkDestroySemaphore(timelineSemaphore_)` cùng các semaphore/fence khác.

#### 6. Profiling GPU từng stage + CPU từng phase

- **GPU timestamps** (`VK_QUERY_TYPE_TIMESTAMP`, query pool 30 query = 2 slot × 7 stage × 2 + 2 MLP): `particle_compute`, `entity_update`, `entity_cull`, `write_tlas_instances`, `tlas_build`, `fragment_rt`, `mesh_rt`.
  - `fragment_rt` và `mesh_rt` cùng bọc render pass (2 worker secondary ghi timestamp ở 2 stage khác nhau), có giá trị bằng nhau; **GPU total chỉ cộng `max(fragment_rt, mesh_rt)` một lần** để không đếm đúp render pass.
  - Mỗi 60 frame in `[Step 9] frame N: ... | GPU total=... ms | visible=.../K, TLAS=... instances, rt=... shadow ray(s)/pixel (+ floor reflections), FPS=...` (FPS ở đây là wall FPS trung bình từ đầu tới frame đó).
- **CPU phases** đo bằng `steady_clock` mỗi frame: `setup` (poll MLP + updateGame + submit MLP + collect timestamp slot + camera UBO + upload 6 gameplay entity), `fence_wait`, `acquire`, `record` (primary + chờ 2 worker; log thêm workers avg), `submit`, `present` (gồm cả resize recreate), `frame` (toàn bộ vòng lặp).
  - Mỗi 60 frame in `[Step 11 CPU] frame N: CPU frame=... ms (setup=..., fence_wait=..., acquire=..., record=... [workers avg=...], submit=..., present=...), window ... FPS (wall)`.
  - Khi thoát in `Step 11 CPU profile summary`:
    - `CPU frame avg = setup + fence_wait + acquire + record + submit + present`, `CPU non-present = frame - present`, `wall FPS`.
    - `GPU total avg = compute stages + render pass (max(fragment_rt, mesh_rt))`.
    - Kết luận bottleneck: **vsync-paced** nếu không có `--no-vsync`; có `--no-vsync` thì **GPU-bound** khi `GPU total > 1.15 × CPU non-present`, **CPU-bound** khi ngược lại và **balanced** nếu trong ±15%. Khi GPU-bound, `present` phình ra là **back-pressure** của swapchain chờ GPU; khi CPU-bound, headroom bị giới hạn bởi đường record/submit/acquire + present. Verdict được in kèm giải thích trong log.

#### 7. Kết quả đo (RX 7600, 1280×720, `--no-vsync`, 180 frame mỗi run)

| Cờ thêm (`--frames 180 --no-vsync`) | Wall FPS | GPU tổng (ms) | CPU frame (ms) | CPU non-present (ms) | present (ms) | Bottleneck |
|---|---:|---:|---:|---:|---:|---|
| (mặc định: `--rt-samples 4`) | 293.8 | 2.792 | 3.380 | 0.866 | 2.515 | GPU-bound |
| `--rt-samples 1` | 858.6 | 0.707 | 1.158 | 0.701 | 0.457 | balanced |
| `--rt-samples 2` | 512.2 | 1.451 | 1.939 | 0.834 | 1.106 | GPU-bound |
| `--rt-samples 8` | 166.7 | 5.230 | 5.971 | 0.956 | 5.016 | GPU-bound |
| `--reflections` | 244.0 | 3.472 | 4.072 | 0.843 | 3.229 | GPU-bound |
| `--reflections --rt-samples 1` | 285.6 | 2.880 | 3.479 | 0.900 | 2.579 | GPU-bound |
| `--reflections --rt-samples 8` | 155.6 | 5.673 | 6.387 | 0.989 | 5.398 | GPU-bound |
| `--entity-count 16384` | 118.1 | 7.675 | 8.416 | 1.065 | 7.351 | GPU-bound |
| `--entity-count 65536` | 35.3 | 27.037 | 28.080 | 2.124 | 25.955 | GPU-bound |
| `--particle-count 65536` | 289.8 | 2.850 | 3.429 | 0.827 | 2.601 | GPU-bound |
| `--entity-count 65536 --particle-count 65536` | 46.4 | 20.634 | 21.544 | 1.486 | 20.059 | GPU-bound |
| `--reflections --entity-count 65536 --particle-count 65536` | 55.2 | 17.252 | 17.887 | 1.543 | 16.344 | GPU-bound |
| `--rt-samples 8 --reflections --entity-count 65536 --particle-count 65536` | 38.4 | 24.666 | 25.991 | 2.501 | 23.491 | GPU-bound |
| `--rt-samples 1 --reflections --entity-count 65536 --particle-count 65536` | 83.5 | 11.066 | 11.923 | 1.325 | 10.599 | GPU-bound |

Thành phần GPU/CPU tiêu biểu (4096 entity, 16384 particle):

- Mặc định N=4: `particle_compute 0.002`, `entity_update 0.001`, `entity_cull 0.005`, `write_tlas_instances 0.001`, `tlas_build 0.007` (gồm BUILD lần đầu của 2 slot), compute stages **0.017 ms** + render pass **2.775 ms** = GPU **2.792 ms**. CPU: `setup 0.083 + fence_wait 0.120 + acquire 0.097 + record 0.433 (workers 0.284) + submit 0.109 + present 2.515 = 3.380 ms`.
- `--reflections` N=4: render pass 2.775 → **3.454 ms** (+0.68 ms, phản chiếu 1 tia/sàn pixel).
- N=1 + `--reflections`: render pass **2.862 ms** (1 tia bóng + 3 tia phản chiếu blur/sàn pixel).
- `--entity-count 16384`: render pass **7.642 ms**; `65536`: **26.939 ms** (compute stages 0.10 ms). Entity vẫn là chi phí fragment/mesh chính (mỗi entity phủ texture alpha + ray query bóng/reflection).
- `--particle-count 65536`: compute dispatch 0.002 → **0.007 ms**, GPU tổng 2.850 ms (gần như không đổi so với 2.792 ms — particle rất rẻ).
- `--tlas-rebuild` (120 frame FIFO): compute stages 0.484 ms (chủ yếu `tlas_build` avg 0.470 ms) so với UPDATE ~0.007 ms.
- Ghi chú: các run 65536 entity dao động mạnh giữa các lần chạy do clock/power GPU (ví dụ run `--entity-count 65536` avg 27.0 ms trong khi run `--entity-count 65536 --particle-count 65536` avg 20.6 ms dù cùng 65536 entity; `fragment_rt` min/max 1.3–94 ms/frame) — bảng trên là số trung bình của từng run 180 frame, không phải so sánh tuyệt đối giữa các run stress.

**Giải thích headroom `--no-vsync`**: baseline Step 10 (1 tia/pixel) đạt ~1106–1219 FPS và bị giới hạn bởi đường CPU present (0.55–0.70 ms) trong khi GPU chỉ ~0.42 ms. Sau Step 11, ở mặc định 4 tia bóng + 4096 entity, GPU render pass 2.775 ms > CPU non-present 0.866 ms → **GPU-bound**; `vkQueuePresentKHR` 2.515 ms chủ yếu là chờ swapchain/GPU chứ không phải CPU chậm. Chỉ khi hạ `--rt-samples 1` (GPU 0.707 ms) thì GPU và CPU non-present (0.701 ms) cân bằng (~859 FPS) — lúc này giới hạn là tổng hợp của render pass 0.689 ms và đường record/submit/acquire (~0.70 ms). Muốn tăng FPS hơn nữa phải giảm chi phí fragment RT (số tia, độ phủ entity, resolution) hoặc giảm chi phí record/CPU; tăng tốc riêng `present` không giải quyết được vì present đang chờ GPU.

**So sánh vsync (FIFO, `--frames 120`, mặc định)**: 119.9 FPS (khóa vsync ~120 Hz), GPU tổng 5.069 ms, CPU frame 8.284 ms = non-present 7.028 ms (acquire 5.990 ms chờ vsync) + present 1.256 ms → **vsync-paced**; `--reflections`: 118.8 FPS, GPU 4.921 ms.

#### 8. Kiểm chứng

| Test | Kết quả |
|---|---|
| `build.bat` | 0 warning, 0 error |
| `run.bat --frames 120` | exit 0, 0 validation, **119.9 FPS** (FIFO), TLAS log `BUILD (slot 0 first use)` → `BUILD (slot 1 first use)` → `UPDATE`, GPU 5.07 ms, vsync-paced |
| `run.bat --frames 120 --reflections` | exit 0, 0 validation, **118.8 FPS**, GPU 4.92 ms |
| `run.bat --frames 120 --fsm` | exit 0, 0 validation, **119.0 FPS**, MLP disabled |
| `run.bat --frames 120 --legacy-particles` | exit 0, 0 validation, **118.9 FPS**, legacy `particle.vert` |
| `run.bat --frames 120 --tlas-rebuild` | exit 0, 0 validation, **118.7 FPS**; BUILD cả 120 frame (log `BUILD (slot 0 first use) (forced by --tlas-rebuild)`, `BUILD (slot 1 first use)`, 0 dòng UPDATE); `tlas_build` avg 0.470 ms, compute stages 0.484 ms |
| `run.bat --frames 120 --no-vsync --rt-samples 8 --reflections --entity-count 16384 --particle-count 65536` | exit 0, 0 validation, **60.1–74.6 FPS**, GPU **15.51–12.16 ms** (dao động clock GPU giữa 2 lần chạy), GPU-bound |
| 14 tổ hợp `--no-vsync` ở bảng mục 7 | tất cả exit 0, **0 VUID / Validation Warning / Validation Error** |
| Resize trực tiếp `--frames 400 --no-vsync --reflections --rt-samples 8 --entity-count 16384 --particle-count 65536` | 1280×720 → 984×601 → 1384×821: `Swapchain recreated` nhiều lần, render tiếp tục đúng (có ảnh chụp), 0 validation, GPU 15.97 ms, 57.2 FPS |
| Ảnh chụp so sánh | `--reflections` N=4 vs không reflection vs `--reflections --rt-samples 1`: thấy rõ hộp phản chiếu + texture/tint, N=1 cho ảnh blur 3 tia; bóng mềm N=4/8 mượt hơn N=1 |
| `run.bat --help` | liệt kê đủ `--rt-samples`, `--reflections`, `--entity-count`, `--particle-count` cùng các cờ cũ |

#### Pipeline / Resource mới hoặc thay đổi (Step 11)

- **`CameraUBO` 96 byte** (thêm `vec4 rtParams` ở offset 80) — cập nhật ở cả 8 shader.
- **Query pool 30 query**: thêm 2 stage `fragment_rt` / `mesh_rt` (mỗi slot) và 2 query MLP như cũ.
- **Hộp RT**: `kRtBoxThickness = 0.12`, `kRtBoxReflectionScale = 1.0`; `zTop = max(scale * 1.0, 0.06)` (khớp giữa `main.cpp`, `write_tlas_instances.comp`, `background.frag`); `kBoxVerts[24]` / `kBoxIndices[36]` trong `background.frag` khớp `kRtBoxVertices` / `kRtBoxIndices` trong `main.cpp`.
- **Cờ mới**: `--rt-samples N`, `--reflections`, `--entity-count K`, `--particle-count P`.
- **Buffers runtime**: entity SSBO `K × EntityGPU`, visible list `K × uint32`, particle SSBO `P × 32` byte, TLAS instance buffer `(6 + K) × 64` byte mỗi slot.
- **Đồng bộ**: timeline semaphore signal-only (value = `framesSubmitted_`); `renderFinishedSemaphores_` theo từng swapchain image được present chờ; fence-wait trước acquire.
- **Profiling**: `stageStats_` 7 stage, accumulator CPU 7 phase (cửa sổ 60 frame + toàn run), `Step 11 CPU profile summary` + verdict bottleneck.
- File sửa: `src/main.cpp`, `shaders/background.frag`, `background.vert`, `sprite.frag`, `sprite.vert`, `entity.frag`, `entity.mesh`, `entity.task`, `entity_update.comp`, `entity_cull.comp`, `particle.mesh`, `particle.vert`, `write_tlas_instances.comp`, `README.md`.

---

### Mở rộng 15 — Step 12: RT LOD / decimation cho mass entities (GPU-driven decorative)

Bước này giải quyết bottleneck RT ở số lượng entity lớn (65536 decorative entities) bằng cách giới hạn ray query cho các entity decorative: chỉ **top-N entity có screen-space area lớn nhất** (hoặc vượt ngưỡng diện tích pixel) mới chạy full RT soft-shadow + lighting; các entity còn lại dùng **dome+ambient fallback** (không ray query). TLAS vẫn chứa tất cả entity để background reflection vẫn bắt được tất cả.

#### 1. Chiến lược RT LOD (Screen-space area ranking)

- **`entity.mesh`** tính screen-space area cho mỗi entity: `scale² × |proj[0][0] × proj[1][1|]` (pixels²), truyền xuống `entity.frag` qua `fragScreenArea` (location 6).
- **`entity.frag`** quyết định `useFullRT` dựa trên push constants:
  - `--rt-entity-lod K` (mặc định **512**): số decorative entity tối đa được full RT. `K = 0` → tất cả entity full RT.
  - `--rt-lod-threshold F` (mặc định **0** = count-based): ngưỡng screen-area (pixels²). `F > 0` → entity có `screenArea ≥ F` được full RT.
  - **Count-based fallback** (threshold = 0): entity có `screenArea < 16 px²` (≈ 4×4 pixel) tự động LOD.
- **Gameplay entities** (6 entity chính: player, 4 enemies, object) **luôn full RT** (không bị LOD).
- **TLAS** vẫn chứa `6 + K` instance → background.frag reflection rays vẫn chạm được tất cả entity.

#### 2. Pixel decimation (`--rt-decimation N`)

- Giảm tần suất ray query cho decorative entity: chỉ 1 pixel trong mỗi khối `N×N` chạy RT, các pixel khác dùng giá trị láng giềng (implicit qua shader logic).
- `N` phải là lũy thừa của 2: **1, 2, 4, 8, 16** (mặc định **1** = không decimation).
- Chỉ áp dụng cho decorative entity đã pass LOD check; gameplay entities không bị decimation.

#### 3. Fallback lighting (dome + ambient)

Khi `useFullRT = false`, `entity.frag` dùng shading xấp xỉ:
```glsl
vec3 domeAmbientShade(...) {
    float dome = 0.5 + 0.5 * localXY.y;  // y ∈ [-1,1] → dome ∈ [0,1]
    return ambient * (0.7 + 0.3 * dome) +
           lightColor * (facing * 0.6 * falloff) * intensity;
}
```
- Không ray query, không traverse TLAS → GPU fragment time giảm mạnh.
- Vẫn có directional response (`facing`) và distance falloff, trông tự nhiên ở xa.

#### 4. Cờ mới

| Cờ | Mô tả | Mặc định |
|---|---|---|
| `--rt-entity-lod K` | Max decorative entity full RT (0 = all) | 512 |
| `--rt-lod-threshold F` | Screen-area threshold (pixels²), 0 = count-based | 0 |
| `--rt-decimation N` | Pixel decimation factor (1,2,4,8,16) | 1 |

#### 5. Kết quả profiling (RX 7600, 1280×720, `--frames 60 --no-vsync`)

##### 65536 decorative entities

| Cấu hình | Wall FPS | GPU render pass (ms) | GPU total (ms) | Speedup vs no-LOD |
|---|---:|---:|---:|---:|
| **Baseline Step 11 (no LOD, `--rt-entity-lod 0`)** | 37.9 | 24.9 | 25.0 | 1.0× |
| **LOD default (`--rt-entity-lod 512`)** | **202.6** | **4.0** | **4.1** | **5.3×** |
| LOD + `--rt-decimation 2` | 234.3 | 3.0 | 3.2 | 6.2× |
| LOD + `--rt-lod-threshold 100` | 239.6 | 3.2 | 3.3 | 6.3× |
| LOD + `--reflections --rt-samples 8` | 128.8 | 6.7 | 6.8 | 3.4× |

##### 16384 decorative entities

| Cấu hình | Wall FPS | GPU render pass (ms) | Speedup |
|---|---:|---:|---:|
| **Baseline (no LOD)** | 135.5 | 6.4 | 1.0× |
| **LOD default** | **394.1** | **1.8** | **2.9×** |

##### 4096 decorative entities (default)

| Cấu hình | Wall FPS | GPU render pass (ms) | Speedup |
|---|---:|---:|---:|
| **Baseline (no LOD)** | 283.1 | 2.7 | 1.0× |
| **LOD default** | **454.4** | **1.4** | **1.6×** |

> **Lưu ý**: Ở 4096 entities, mặc định `--rt-entity-lod 512` vẫn cắt giảm vì 4096 > 512. Tắt LOD (`--rt-entity-lod 0`) cho baseline so sánh.

#### 6. Kiểm chứng

| Test | Kết quả |
|---|---|
| `build.bat` | 0 warning, 0 error |
| `run.bat --frames 120` (vsync) | 0 validation, 119.5 FPS, vsync-paced |
| `run.bat --frames 120 --reflections` | 0 validation, 119.4 FPS |
| `run.bat --frames 120 --fsm` | 0 validation, 119.6 FPS |
| `run.bat --frames 120 --legacy-particles` | 0 validation, 120.0 FPS |
| `run.bat --frames 120 --tlas-rebuild` | 0 validation, 120.3 FPS, BUILD mỗi frame |
| `run.bat --frames 120 --no-vsync --rt-samples 8 --reflections --entity-count 16384 --particle-count 65536` | 0 validation, **172.9 FPS**, GPU 5.0 ms |
| `run.bat --frames 60 --no-vsync --entity-count 65536 --rt-entity-lod 0` | 0 validation, **37.9 FPS** (baseline no-LOD) |
| `run.bat --frames 60 --no-vsync --entity-count 65536` | 0 validation, **202.6 FPS** (LOD default) |
| `run.bat --frames 60 --no-vsync --entity-count 65536 --rt-decimation 2` | 0 validation, **234.3 FPS** |
| `run.bat --frames 60 --no-vsync --entity-count 65536 --rt-lod-threshold 100` | 0 validation, **239.6 FPS** |

#### 7. Pipeline / Resource mới hoặc thay đổi (Step 12)

- **Push constants entity pipeline** (16 bytes): `rtEntityLod` (uint), `rtLodThreshold` (float), `rtDecimation` (uint), `frameIndex` (uint) — visible to task, mesh, frag.
- **`entity.mesh` output mới**: `fragScreenArea` (location 6, flat float) — screen-space area pixels².
- **`entity.frag` logic mới**: LOD decision (`useFullRT`), decimation grid check, dome+ambient fallback.
- **Log khởi động**: in `[RT] ... LOD: max full-RT decorative = 512, screen-area threshold = 0 (count-based), decimation = 1x1`.
- File sửa: `src/main.cpp`, `shaders/entity.mesh`, `shaders/entity.frag`, `README.md`.

---

### Mở rộng 16 - Step 13a: Memory Budget + Sub-allocator

Bước này thêm **block sub-allocator** (header-only `src/sub_allocator.h`) và **VK_EXT_memory_budget** logging cho việc giám sát VRAM:

#### 1. Block Sub-allocator (device-local only)
- **Device-local (VRAM)**: block 256 MB (memory type 0, `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT`)
- **Host-visible (RAM)**: **chưa implement** — fallback `vkAllocateMemory` cho buffer có `HOST_VISIBLE`
- **Tham số**: alignment 256 KiB, fallback 128 MB nếu block chưa đủ
- **API**: `SubAllocator::alloc(size, alignment, requireDeviceLocal, memoryTypeIndex, outOffset, outMemory)` + `SubAllocator::free(offset, size, memory)`
- **Tích hợp**: `createBuffer()` dùng sub-allocator cho pure device-local buffer (không `HOST_VISIBLE`); fallback `vkAllocateMemory` cho buffer khác.
- **Leak check**: `destroy()` log tổng allocated/freed, cảnh báo nếu có leak.

#### 2. VK_EXT_memory_budget
- Probe lúc `initVulkan()` sau `vkCreateDevice`; nếu extension có thì `g_memBudgetAvailable = true`.
- Log mỗi **60 frame** (`kMemoryBudgetLogInterval`) + log cuối cùng khi cleanup:
  - In tổng số heap, mỗi heap: `budget (MB)`, `usage (MB)`, `usage%`
  - **Cảnh báo >85%**: dấu `** WARNING >85% **` nếu heap usage vượt 85% budget.
- Query dùng `vkGetPhysicalDeviceMemoryProperties2` + `VkPhysicalDeviceMemoryBudgetPropertiesEXT` trong pNext chain (không cần function pointer riêng).

#### 3. Kết quả kiểm chứng
| Test | Kết quả |
|---|---|
| `run.bat --frames 60 --no-vsync` | SubAlloc: 1 block 256MB VRAM, 4 alloc, **no leak**; MemoryBudget: heap 0 host 7466MB/34MB (0.46%), heap 1 VRAM 7365MB/385MB (5.23%) @frame60; heap 1 VRAM 0MB @cleanup |
| `run.bat --frames 60 --no-vsync --entity-count 65536` | SubAlloc: 1 block 256MB VRAM, 4 alloc, **no leak**; VRAM usage 444MB (6.03%) @frame60, 0MB @cleanup |

#### 4. File mới/thay đổi (Step 13a)
- **Mới**: `src/sub_allocator.h` (header-only block sub-allocator)
- **Sửa**: `src/main.cpp` (global `g_subAlloc`, `g_memBudgetAvailable`, `logMemoryBudgetStatic`, tích hợp vào `createBuffer`/`initVulkan`/`cleanup`/`mainLoop`)
- **Sửa**: `README.md` (nội dung này)

---

### Mở rộng 17 - Step 13b (partial): Worker Balance Detection + Descriptor Buffer Extension Probe

Bước này thêm:
1. **Worker balance detection**: Phát hiện imbalance >30% giữa 2 worker thread, log tối đa 5 lần (**detection only, no rebalancing**).
2. **`--descriptor-buffer` flag** (probed + enabled only): bật `VK_EXT_descriptor_buffer` extension + feature, **chưa dùng descriptor buffer API** (vẫn dùng descriptor set truyền thống).

#### 1. Worker Balance Detection (detection only)
- **Cơ chế**: Mỗi frame, sau khi 2 worker hoàn tất secondary recording, tính `cpuLastWorkerAvgMs_` và so sánh mỗi worker với trung bình.
- **Ngưỡng**: >30% deviation (`std::abs(workerTime - avg) / avg > 0.30`).
- **Log**: `[WorkerBalance] Worker W imbalance: X.XX% (avg=Y.YY ms, worker=Z.ZZ ms)`.
- **Giới hạn**: Tối đa 5 log (tránh spam console).
- **Không có rebalancing**: chỉ phát hiện và log, không phân chia lại công việc.

#### 2. Descriptor Buffer (extension probed + enabled, usage deferred)
- **Flag**: `--descriptor-buffer` bật `VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME` khi `createLogicalDevice` + enable feature `descriptorBuffer = VK_TRUE` trong pNext chain.
- **Trạng thái thực tế**: Extension có trên RX 7600 (log `VK_EXT_descriptor_buffer: enabled`), feature enabled, **nhưng runtime vẫn tạo descriptor pool/set như bình thường**. Các API `vkGetDescriptorSetLayoutSizeEXT`, `vkGetDescriptorEXT`, `vkCmdBindDescriptorBuffersEXT`, `vkCmdSetDescriptorBufferOffsetsEXT` **chưa được gọi**.
- **Mục đích**: Groundwork cho implementation sau (Step 13c/14), A/B comparison placeholder.

#### 3. Kết quả kiểm chứng
| Test | Kết quả |
|---|---|
| `run.bat --frames 60 --no-vsync --entity-count 65536` | Worker imbalance detected: Worker 0 (RT background + entities[0..2]) ~46-52% slower than Worker 1 (entities[3..5] + particle); 5 log entries max (detection only) |
| `run.bat --frames 60 --no-vsync --descriptor-buffer` | Extension enabled, feature enabled; **vẫn dùng descriptor set**; 0 validation error; FPS comparable |

#### 4. File mới/thay đổi (Step 13b partial)
- **Sửa**: `src/main.cpp` (flag `--descriptor-buffer`, `useDescriptorBuffer_`, enable extension/feature, worker balance detection trong `waitForRecordingWorkers`)
- **Sửa**: `README.md` (nội dung này)

---

### Mở rộng 18 - Step 14: Dynamic Rendering + Synchronization2

Bước này chuyển đổi toàn bộ pipeline từ render pass truyền thống (`VkRenderPass` + `VkFramebuffer`) sang **VK_KHR_dynamic_rendering** (Vulkan 1.3 core) và chuyển toàn bộ barrier sang **VK_KHR_synchronization2** (`vkCmdPipelineBarrier2` + `VkDependencyInfo`).

#### 1. Dynamic Rendering (VK_KHR_dynamic_rendering)
- **Bỏ hoàn toàn**: `createRenderPass()`, `createFramebuffers()`, `VkRenderPass`, `VkFramebuffer`.
- **Pipeline creation**: Mọi graphics pipeline (sprite, background, particle, entity) dùng `VkPipelineRenderingCreateInfo` với `colorAttachmentCount=1`, `pColorAttachmentFormats=&swapchainFormat_`, `renderPass=VK_NULL_HANDLE`.
- **Render loop**: Thay `vkCmdBeginRenderPass`/`vkCmdEndRenderPass` bằng `vkCmdBeginRendering`/`vkCmdEndRendering` với `VkRenderingInfo` + `VkRenderingAttachmentInfo`.
  - `VkRenderingInfo::flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT` (vì dùng secondary command buffers).
  - `VkRenderingAttachmentInfo`: `imageView = swapchainImageViews_[imageIndex]`, `loadOp=CLEAR`, `storeOp=STORE`, `clearValue` dark blue.
- **Secondary command buffers**: Được record với `VkCommandBufferInheritanceRenderingInfo` (colorAttachmentCount=1, pColorAttachmentFormats=&swapchainFormat_, rasterizationSamples=VK_SAMPLE_COUNT_1_BIT) trong `pNext` của `VkCommandBufferInheritanceInfo`. Flags: `VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT`.
- **Image layout transitions**: Trước rendering: `UNDEFINED` → `COLOR_ATTACHMENT_OPTIMAL`; sau rendering: `COLOR_ATTACHMENT_OPTIMAL` → `PRESENT_SRC_KHR` (qua `vkCmdPipelineBarrier2` với `VkImageMemoryBarrier2`).
- **Resize**: Không cần tạo lại render pass/framebuffer; pipeline giữ nguyên vì `swapchainFormat_` không đổi. Chỉ `swapchainImageViews_` được tạo lại.
- **Cleanup**: Không destroy render pass/framebuffer (chỉ destroy pipelines + swapchain image views).

#### 2. Synchronization2 (VK_KHR_synchronization2)
- **Helper function**: `cmdPipelineBarrier2()` wrapper nhận `VkMemoryBarrier2` / `VkImageMemoryBarrier2` (đã chứa `srcStageMask`/`dstStageMask`), xây `VkDependencyInfo` và gọi `vkCmdPipelineBarrier2`.
- **Chuyển đổi toàn bộ barrier** (15+ barriers):
  - `transitionImageLayout` (single-time): `VkImageMemoryBarrier2`
  - MLP compute: host→compute, compute→transfer (`VkMemoryBarrier2`)
  - Compute pass barriers: entity WAR, args clear, particle WAR/RAW, entity RAW, after-cull, TLAS input, TLAS build completion (`VkMemoryBarrier2` với stage flags `*_2_*` + `VK_ACCESS_2_*`)
  - Dynamic rendering image transitions: `UNDEFINED`→`COLOR_ATTACHMENT_OPTIMAL` (pre), `COLOR_ATTACHMENT_OPTIMAL`→`PRESENT_SRC_KHR` (post) dùng `VkImageMemoryBarrier2`
  - Post-draw diagnostic barrier: `VkMemoryBarrier2`
- **Stage/Access flags**: Dùng `VK_PIPELINE_STAGE_2_*_BIT` / `VK_ACCESS_2_*_BIT` (Vulkan 1.3 core).

#### 3. Vulkan 1.3 Feature Probe
- `VkPhysicalDeviceVulkan13Features`: `dynamicRendering = 1`, `synchronization2 = 1` (bắt buộc trên RX 7600).
- Enabled features chain: `enabled13.dynamicRendering = VK_TRUE`, `enabled13.synchronization2 = VK_TRUE` trong pNext chain trước `VkPhysicalDeviceVulkan12Features`.

#### 4. Kết quả kiểm chứng
| Test | Kết quả |
|---|---|
| `run.bat --frames 120 --no-vsync` | 0 validation error; dynamic rendering + sync2 hoạt động; 0 leak |
| `run.bat --frames 60 --no-vsync --entity-count 65536` | 0 validation error; 65536 entities + RT + dynamic rendering + sync2 |
| `run.bat --frames 60 --no-vsync --reflections` | 0 validation error; RT reflections + dynamic rendering |
| `run.bat --frames 60 --no-vsync --fsm --legacy-particles --tlas-rebuild --descriptor-buffer` | 0 validation error; mọi cờ Step 12/13a/13b hoạt động |
| `run.bat --frames 120` (vsync) | 0 validation error; resize sạch, present pacing đúng |
| **Resize test** (kéo cửa sổ lúc chạy) | Sạch, không validation error, không crash |

#### 5. Performance Impact (so với Step 13 baseline)
- **CPU record phase**: Giảm nhẹ do bỏ render pass begin/end overhead và framebuffer binding.
- **GPU**: Giống hệt nhau (cùng shader, cùng workload).
- **Validation layer overhead**: Giảm đáng kể do bỏ render pass/framebuffer object management.
- **Resize**: Nhanh hơn do không recreate render pass/framebuffer.

#### 6. File mới/thay đổi (Step 14)
- **Sửa**: `src/main.cpp` (probe Vulkan 1.3 features, dynamic rendering, synchronization2, helper `cmdPipelineBarrier2`, chuyển đổi 15+ barriers, render loop, secondary command buffer inheritance)
- **Sửa**: `README.md` (nội dung này)

---

### Mở rộng 19 - Step 15: Reflection Decimation (Floor RT Reflections)

Bước này thêm **reflection decimation** cho phản chiếu sàn (floor reflections) trong `background.frag` để giảm tải RT ray query khi bật `--reflections`.

#### 1. Kiến trúc
- **Cờ mới**: `--reflection-decimation N` với `N ∈ {1, 2, 4}` (mặc định 1 = full resolution).
- **Tham số truyền qua UBO**: `CameraUBO::reflParams.x` (vec4 mới ở offset 96).
- **Phạm vi**: Chỉ decimate **floor reflection rays** trong `background.frag`. Shadow rays (rt-samples) và entity/sprite reflections **không bị ảnh hưởng**.
- **Shader**: `background.frag` - thêm logic checkerboard (N=2) và 2x2 block (N=4) pattern ổn định theo frame.

#### 2. Chiến lược Decimation
| N | Pattern | Tỷ lệ ray trace | Mô tả |
|---|---|---|---|
| 1 | Full | 100% | Mặc định, mọi pixel trace reflection |
| 2 | Checkerboard | 50% | `(x+y) % 2 == 0` trace, pixel còn lại dùng fallback mờ |
| 4 | 2×2 block | 25% | Chỉ pixel top-left mỗi khối 2×2 trace, 3 pixel còn lại dùng fallback |

**Fallback cho pixel không trace**: Blend giữa màu sàn và màu reflection mờ (dựa trên `pool * intensity`), không tốn ray query.

**Lý do chọn checkerboard cho N=2**: Pattern ổn định theo frame (không flicker), phân bố đều, dễ implement. Block 2×2 cho N=4 đơn giản hơn nhưng có thể thấy blocky ở góc nhìn gần.

#### 3. Kết quả Profiling (RX 7600, 4096 entities, 180 frames, `--no-vsync`)

##### Baseline: `--reflections --rt-samples 8` (full reflection)
| Config | fragment_rt avg | GPU total | FPS wall | Speedup |
|---|---|---|---|---|
| N=1 (baseline) | 3.346 ms | 3.362 ms | 257.1 | 1.00× |
| N=2 (checkerboard) | 3.317 ms | 3.334 ms | 259.4 | ~1.01× |
| N=4 (2×2 block) | 3.253 ms | 3.269 ms | 261.0 | ~1.03× |

##### With `--rt-samples 4` (1 reflection ray/pixel, shadows 4 rays)
| Config | fragment_rt avg | GPU total | FPS wall | Speedup |
|---|---|---|---|---|
| N=1 (baseline) | 2.071 ms | 2.098 ms | ~477 | 1.00× |
| N=2 (checkerboard) | 1.971 ms | 1.996 ms | ~501 | ~1.05× |
| N=4 (2×2 block) | 1.840 ms | 1.867 ms | ~536 | ~1.12× |

##### High Entity Count: `--entity-count 65536 --reflections --rt-samples 8 --reflection-decimation 4`
- fragment_rt: **7.776 ms** (baseline N=1) → **~3.25 ms** (N=4, ước lượng từ sample)
- 0 validation error, chạy ổn định 60 frames.

#### 4. Phân tích & Trade-offs
- **Branch divergence**: Với `--rt-samples 8` (3 reflection rays/pixel), branch divergence trong warp làm giảm lợi ích decimation (warp thực thi cả 2 nhánh). Lợi ích rõ rệt hơn ở `--rt-samples 4` (chỉ 1 reflection ray).
- **Chất lượng hình ảnh**: N=2 (checkerboard) gần như không nhận thấy artifact. N=4 có thể thấy blocky 2×2 ở góc nhìn gần sàn, nhưng chấp nhận được cho hiệu năng.
- **Không ảnh hưởng**: Shadow rays (rt-samples), entity RT (entity.frag), particle, MLP, mesh shader, worker threads, sub-allocator, memory budget, dynamic rendering, sync2.

#### 5. Validation
- ✅ `build.bat`: 0 warning, 0 error
- ✅ Standard validation (0 WARNING/ERROR)
- ✅ Best Practices validation (chỉ cảnh báo sub-allocation nhỏ, unrelated)
- ✅ Synchronization Validation (`VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT`): 0 SYNC-HAZARD, 0 WRITE_AFTER_READ
- ✅ Resize test: sạch
- ✅ Tất cả cờ cũ hoạt động: `--entity-count 65536`, `--fsm`, `--legacy-particles`, `--tlas-rebuild`, `--descriptor-buffer`, `--no-vsync`, `--rt-entity-lod`, `--rt-lod-threshold`, `--rt-decimation`

#### 6. File mới/thay đổi (Step 15)
- **Sửa**: `src/main.cpp` (flag `--reflection-decimation`, UBO `reflParams`, probe + log)
- **Sửa**: `shaders/background.frag` (decimation logic checkerboard/block, fallback)
- **Sửa**: `README.md` (nội dung này)

---

### Mở rộng 20 - Step 16: Gameplay loop + HP + win/lose + bullet system

Bước này biến demo di chuyển thành một vòng chơi có luật hẳn hoi: bắn đạn, máu (HP), enemy chết/hồi sinh, điều kiện thắng/thua. Logic thuần C++ nằm trong `src/game.h` / `src/game.cpp`; phần Vulkan chỉ thêm render đạn và truyền tham số.

#### 1. Bullet system
- **Pool cố định 32 viên** (`kMaxBullets`), mỗi viên là `Bullet { pos, vel, life, active, baseScale }`; hết slot thì thôi (không cấp phát động).
- Bắn bằng **`Space`** theo hướng input gần nhất (`lastInputDir`, mặc định sang phải); cooldown, tốc độ, tuổi thọ đạn chỉnh được qua cờ (bảng dưới). Log `[Bullet] fired slot i: pos=(x, y) vel=(vx, vy) life=Ls`.
- `updateBullets()` được gọi **đúng 1 lần mỗi frame** trong `updateGame()`: tích phân vị trí, trừ `life`; đạn hết hạn hoặc ra khỏi màn hình thì despawn.
- `processBulletCollisions()`: AABB đạn–enemy → `enemy.hp -= 1`, đạn biến mất (1 đạn chỉ trúng 1 enemy); log `[Bullet] hit enemy[i] -> HP h/m`.
- **Vẽ** bằng sprite pipeline sẵn có: tint vàng, texture slot 0, scale 0.12 qua `bulletModelMatrix()`; chỉ **recording worker 1** vẽ đạn (sau dải entity của nó và sau particle draw), và rebind `graphicsPipeline_`, `pipelineLayout_`, vertex/index buffer, `descriptorSets_[frameIndex]` trước khi đẩy push constant; worker 0 không vẽ đạn.
- Kiểm chứng đường vẽ đơn: `std::array<std::atomic<uint64_t>, 2> bulletDrawsByWorker_` đếm số draw theo worker, in khi thoát `Bullet draw summary: N bullet draws over F frames (worker 0: 0, worker 1: N; single draw path in worker 1 after particles).`
- Đạn **không nằm trong TLAS** nên không đổ bóng/không phản chiếu (đúng thiết kế).

#### 2. HP + combat
- Player HP mặc định 3 (`--player-hp`, 1..10), enemy HP mặc định 3 (`--enemy-hp`, 1..10). `makePlayerEntity(playerHp_)` / `makeEnemyEntity(..., enemyHp_)` gán cả `hp` và `maxHp` ngay khi tạo entity (tham số gameplay được khai báo trước `entities_` trong class), nên `--player-hp`/`--enemy-hp` có tác dụng thật; log lúc khởi động `[Step 16] HP init: player=P/P (--player-hp P), enemies: enemy[1]=E/E ... (--enemy-hp E); invuln=..., respawn=..., fireCooldown=..., bulletSpeed=..., bulletLife=..., survive=...`.
- Sát thương kiểu **edge-trigger** (`processEnemyPlayerDamage`): với mỗi enemy, ngoài `Attack` (kể cả `Dead`) thì `collidingWithPlayer = false`; trong `Attack`, `overlapping = overlaps(AABB player, AABB enemy)`, chỉ cạnh lên `overlapping && !enemy.collidingWithPlayer` mới có thể gây 1 HP, sau đó `enemy.collidingWithPlayer = overlapping`. Player đứng yên trong enemy `Attack` chỉ mất **1 HP** cho tới khi tách ra rồi chạm lại; `player.invulnTimer > 0` chặn đòn, mỗi frame tối đa 1 lần trúng. Log `[Combat] player hit by enemy[i] -> HP h/m, invuln=X.XXs (overlap edge)`.
- Trúng đòn: `player.hp -= 1`, `player.invulnTimer = invulnTime` (`--invuln-time`, 0..5 s); `updatePlayerInvuln()` trừ `dt` và kẹp về 0. Trong lúc `invulnTimer > 0` (và game còn `Playing`), `entityTint()` cho player nhấp nháy **8 Hz**: `sin(2π·8·t) > 0` → tint đỏ nhạt `{1.0, 0.40, 0.40}`, nửa chu kỳ còn lại → trắng; nhấp nháy dừng khi `Won`/`Lost`.
- Enemy hết HP → `EnemyState::Dead`: đây là trạng thái FSM thật (`enemyStateName`, `runStateBehavior`, `fsmNextState`, `setEnemyState` đều có nhánh `Dead`). `updateGame()` bỏ qua enemy `Dead`; `applyMlpDecisions()` bỏ qua mọi hàng MLP cho enemy `Dead`; `updateEnemy()`/`updateEnemyBehavior()` là no-op khi `Dead`; `fsmNextState(Dead)` giữ `Dead`. **Chỉ `updateEnemyRespawn()`** tăng `stateTime` khi `Dead` và là nơi duy nhất rời `Dead`: đủ `--respawn-time` (mặc định 3 s) thì hồi sinh tại `home` với HP đầy, về `Idle`, `collidingWithPlayer = false`. Log đúng 1 lần mỗi lần chết `[Enemy] enemy[i] dead -> respawn in 3.0s` (`%.1f`) và 1 lần hồi sinh `[Enemy] enemy[i] respawned at home (x, y) with HP h/m`.
- Ẩn sprite enemy chết: CPU đặt `enemy.scale = 0`; `write_tlas_instances.comp` không ghi ma trận suy biến (`scale = 0` làm hàng XY bằng 0) mà giữ nguyên số instance TLAS (4102) và ghi một hộp cực nhỏ (`sc = 0.001`, cao `0.001`) đặt xa ở `z = -100` — tia shadow/reflection chỉ đi trong `z >= 0` nên không bao giờ chạm; mọi hàng ma trận vẫn hữu hạn và khả nghịch.
- Va chạm player–enemy giờ gây sát thương thật; log `Hit: player-enemy[i]` của bước 6 được thay bằng hệ damage này.

#### 3. Win/Lose
- `GameState { Playing, Won, Lost }`.
- Player HP ≤ 0 → `Lost`; sống sót ≥ `--survive-time` (mặc định 60 s, 1..300) → `Won`.
- Khi `Won`/`Lost`: gameplay đóng băng (Esc vẫn thoát được), log `[Game] WON ...` / `[Game] LOST ...`; tiến độ in mỗi 10 s (`[Game] Survived N / 60 seconds`).

#### 4. Cờ mới (8 cờ gameplay)
| Cờ | Giá trị | Mặc định | Ý nghĩa |
|---|---|---|---|
| `--player-hp N` | 1..10 | 3 | HP của player |
| `--enemy-hp N` | 1..10 | 3 | HP mỗi enemy |
| `--invuln-time S` | 0..5 s | 1 | Thời gian bất tử sau khi trúng đòn |
| `--respawn-time S` | 0..10 s | 3 | Thời gian enemy chết chờ hồi sinh |
| `--fire-cooldown S` | 0.05..2 s | 0.25 | Cooldown giữa 2 viên đạn |
| `--bullet-speed V` | 0.5..20 unit/s | 4 | Tốc độ đạn |
| `--bullet-life S` | 0.1..10 s | 2 | Tuổi thọ đạn |
| `--survive-time S` | 1..300 s | 60 | Sống sót đủ lâu để thắng |

Tất cả cờ gameplay đều có trong `--help`.

#### 5. Kết quả kiểm chứng (đo lại trên bản Step 16b)
| Test | Kết quả |
|---|---|
| Clean build từ đầu (Ninja, Debug, `-Wall -Wextra`) | 20/20 bước, **0 warning, 0 error** |
| `build.bat` | 0 warning, 0 error |
| `run.bat --frames 120 --no-vsync` | 0 issue validation, 0 VUID/SYNC-HAZARD, ~505 FPS |
| `--frames 60 --no-vsync` (mặc định) | 0 issue, ~471 FPS, GPU 1.82 ms |
| `--reflections --rt-samples 8` | 0 issue, ~237 FPS, GPU 3.60 ms |
| `--entity-count 65536 --reflections` | 0 issue, ~153 FPS, GPU 7.44 ms |
| `--fsm` | 0 issue, ~458 FPS |
| `--legacy-particles` | 0 issue, ~441 FPS |
| `--tlas-rebuild` | 0 issue, ~414 FPS |
| `--descriptor-buffer` | 0 issue, ~469 FPS |
| `--reflections --reflection-decimation 4` | 0 issue, ~359 FPS |
| `--rt-decimation 4 --rt-entity-lod 0 --rt-lod-threshold 10` | 0 issue, ~467 FPS |
| `--particle-count 1024` | 0 issue, ~459 FPS |
| Tất cả cờ kết hợp (`--reflections --rt-samples 8 --reflection-decimation 4 --entity-count 65536 --fsm --legacy-particles --tlas-rebuild --descriptor-buffer`) | 0 issue, ~129 FPS, GPU 5.58 ms |
| Win test `--frames 3000 --no-vsync --survive-time 5` | log `[Game] WON - Survived 5 seconds!` đúng 1 lần, 0 issue, ~595 FPS, GPU 1.35 ms |
| Live: bắn đạn + enemy chết/hồi sinh (`--frames 12000 --no-vsync --invuln-time 5`) | 5 phát bắn qua slot 0/1, 3 đạn trúng `enemy[1]` → HP 2/3, 1/3, 0/3 (frame 3240, 3360, 3540); `[Enemy] enemy[1] dead -> respawn in 3.0s` đúng 1 lần (frame 3540), `[Enemy] enemy[1] respawned at home (-1.15, 0.50) with HP 3/3` đúng 1 lần (frame 5520 ≈ 3.0 s sau); `Bullet draw summary: 704 bullet draws over 12000 frames (worker 0: 0, worker 1: 704; ...)`; 0 issue |
| Live: `--enemy-hp 5` (`--frames 14000 --no-vsync --invuln-time 5 --enemy-hp 5`) | 5 phát trúng `enemy[1]` → HP 4/5 → 3/5 → 2/5 → 1/5 → 0/5 rồi mới chết (frame 3120..4140); dead 1 lần, respawn 1 lần (frame 6180 ≈ 3.07 s sau); `Bullet draw summary: 221 bullet draws ... (worker 0: 0, worker 1: 221)`; 0 issue |
| Live: `--fsm --player-hp 1 --invuln-time 0.5` (`--frames 12000 --no-vsync --fsm --player-hp 1 --invuln-time 0.5`) | 1 dòng `[Combat] player hit by enemy[1] -> HP 0/1, invuln=0.50s (overlap edge)` (frame 3120) → `[Game] LOST - Player HP reached 0` đúng 1 lần cùng frame; đứng yên trong enemy `Attack` suốt phần còn lại (~13 s) không mất thêm HP, không có `[Combat]` thứ 2; 0 issue |
| Live: blink (`--frames 10000 --no-vsync --fsm --player-hp 10 --invuln-time 5`) | 240 mẫu pixel trên sprite player trong 2.03 s: mean kênh xanh 174.4 (bình thường) ↔ 106.2 (tint đỏ nhạt); 124/240 mẫu tinted, 32 lần chuyển trạng thái, 16 cạnh lên, chu kỳ trung bình 125.1 ms = **8.00 Hz** (ảnh chụp màn hình xen kẽ TINTED/normal); chỉ 1 `[Combat]` (HP 9/10); 0 issue |
| Live: `--fsm --invuln-time 0.1 --player-hp 10` (đứng trong `Attack`) | 14 000 frame (~22 s), chỉ 3 lần trúng: frame 3180 (enemy[1] → 9/10), frame 3420 và 4080 (enemy[2] → 8/10, 7/10; cách nhau ~0.35 s và ~0.97 s do tách ra chạm lại), sau đó không mất thêm HP → không phải 1 HP/frame; 0 issue |
| Live: `--fsm --invuln-time 0.1 --player-hp 3` (re-engage) | 3 lần trúng ở frame 3120 (enemy[1] → 2/3), 3360 và 3960 (enemy[2] → 1/3, 0/3; cách ~0.35 s và ~0.9 s) → `[Game] LOST - Player HP reached 0` đúng 1 lần; 0 issue |
| Live: resize cửa sổ (960×620 → 1500×860 → 1000×640, `--frames 9000 --no-vsync`) | 0 issue validation, `Bullet draw summary: 0 ...`; ảnh chụp màn hình ở cả 3 kích thước đều đúng tỉ lệ |
| Game logic tests (`tests/game_logic_test.cpp`: standalone `g++ -std=c++20 -Wall -Wextra`, và CMake `-DBUILD_GAME_LOGIC_TEST=ON`) | build 0 warning; chạy `==== 82/82 checks passed, 0 FAILED ====` (rc=0) |
| Sync / Best Practices validation (`sync_default`, `sync_fsm_legacy`) | 0 VUID, 0 SYNC-HAZARD, 0 WRITE_AFTER_READ; Best Practices chỉ còn cảnh báo sub-allocation `vkBindBufferMemory` cho buffer nhỏ < 1 MiB (như cũ) + thông báo env-injected layer |

#### 6. Hiệu năng (RX 7600, 4096 entity, 60 frame, `--no-vsync`, đo trên bản Step 16b)
| Cấu hình | GPU tổng | FPS |
|---|---|---|
| Mặc định | 1.82 ms | ~471 |
| `--reflections --rt-samples 8` | 3.60 ms | ~237 |
| `--entity-count 65536 --reflections` | 7.44 ms | ~153 |
| Tất cả cờ kết hợp | 5.58 ms | ~129 |

#### 7. File thay đổi (Step 16 + Step 16b)
- **Sửa**: `src/game.h` (thêm `Bullet`, `GameState`, `EnemyState::Dead`, trường HP/invuln/lastInputDir/collidingWithPlayer, khai báo hàm)
- **Sửa**: `src/game.cpp` (logic đạn, sát thương edge-trigger, bất tử + blink, `Dead` là trạng thái FSM thật với 1 timer hồi sinh duy nhất trong `updateEnemyRespawn`, thắng/thua, log `[Bullet]`/`[Combat]`/`[Enemy]`)
- **Sửa**: `src/main.cpp` (8 cờ mới, tham số constructor, `makePlayerEntity`/`makeEnemyEntity` nhận HP, log `[Step 16] HP init`, bỏ block `maxHp == 0` không tới được, bỏ lời gọi `updateBullets` trùng, vẽ đạn chỉ ở worker 1 sau particle, `entityTint` blink 8 Hz, bỏ qua enemy `Dead` trong `updateGame`/`applyMlpDecisions`, đếm draw đạn theo worker)
- **Sửa**: `shaders/write_tlas_instances.comp` (enemy `Dead`/`scale <= 0` ghi hộp nhỏ không suy biến ở `z = -100`, giữ nguyên số instance TLAS)
- **Mới**: `tests/game_logic_test.cpp` (82 check logic thuần C++: bullet pool/va chạm, `Dead` là FSM state thật, 1 timer hồi sinh, edge-trigger + `invulnTimer`, log contract, win/lose, `makeBulletEntity`) và `tests/README.md` (cách build/run standalone bằng g++ hoặc qua CMake)
- **Sửa**: `CMakeLists.txt` (thêm `option(BUILD_GAME_LOGIC_TEST ... OFF)` + target `game_logic_test`; mặc định OFF nên `build.bat`/target `all` không đổi)
- **Sửa**: `README.md` (nội dung này)
- **Dọn dẹp**: `a3ecc60` nối `--invuln-time` vào logic sát thương (`processEnemyPlayerDamage` nhận thêm `invulnTime`), `--help` liệt kê đủ 8 cờ gameplay, xử lý `EnemyState::Dead` trong switch tint, bỏ các barrier V1 còn sót từ Step 14; gỡ `vk_probe_step13.cpp/.exe` (file ignored) khỏi thư mục repo.
- **Commit Step 16b**: `5f885ba` (bullet draw worker 1 + `--player-hp`/`--enemy-hp`), `a3069d7` (`Dead` là FSM/MLP state thật, 1 timer hồi sinh), `b983683` (edge-trigger, blink 8 Hz, bỏ `updateBullets` trùng, warning), `1c877ed` (TLAS không suy biến + README trung thực), `30bd44d` (test logic + CMake option)
- **Ghi chú tag**: `step16-gameplay-hp-bullets-clean` (`cf79e05`) là **bản Step 16 ban đầu** — còn các lỗi được sửa ở Step 16b (bullet loop ngoài nhánh worker → validation error/crash, `--player-hp`/`--enemy-hp` bị bỏ qua, MLP hồi sinh enemy chết, `stateTime` cộng 2 lần, chưa edge-trigger, chưa blink, `updateBullets` gọi 2 lần, TLAS suy biến với enemy `Dead`, 6 warning trong `game.cpp`). Tag **`step16b-gameplay-fixed`** là bản đã sửa đầy đủ các lỗi đó.

### Mở rộng 21 — Step 17: UI text bằng bitmap font atlas

Bước này thêm giao diện người dùng (HUD) hiển thị trạng thái trò chơi bằng một sprite pipeline chung và một font bitmap atlas.

#### 1. Font atlas (bitmap font)

- **Generator**: `tools/generate_font.py` (Pillow) tạo `textures/font_atlas.png` — lưới 16×6 ô 32×32 pixel (512×192px), chứa các ký tự ASCII 0x20..0x7F (space đến DEL). Các glyph trắng (255,255,255) trên nền trong suốt. Font dùng `consolab.ttf` (Windows) hoặc `DejaVuSansMono-Bold.ttf`/`LiberationMono-Bold.ttf` (fallback). Các glyph được vẽ với anchor “mm” (centered) để cùng baseline.
- **Metadata**: `tools/font_atlas.json` ghi lại kích thước o, grid, advance_ratio (14/32 ≈ 0.4375), font file và kích thước 26px.
- **Bindless slot**: `kTextureFont = kSpriteTextureCount = 4`, cũng như `kTextureCount = 5`. Sprite pipeline dùng push constant để chỉ định vị trí ô trong atlas qua `uvRect`.

#### 2. Push constant 112 byte

```
Offset  Size   Trường
0       64     mat4 model
64      16     vec4 tint
80      4      int32_t textureIndex
84      4      int32_t uiFlags (bit 0 = unlit UI glyph)
88      8      int32_t padding[2]
96      16     vec4 uvRect (xy = uvMin, zw = uvMax; 0,0,1,1 cho sprite thường)
Tổng:   112 byte
```

- Vertex shader: nếu `uiFlags & 1` thì `gl_Position = pc.model` (NDC trực tiếp), ngược lại là `camera.viewProj * pc.model`. Vertex `inTexCoord` được remap: `mix(uvRect.xy, uvRect.zw, inTexCoord)` → UV trong ô font.
- Fragment shader: nếu `uiFlags & 1` trả về `texel.rgb * pc.tint.rgb, texel.a * pc.tint.a` sớm — bỏ qua lighting và ray query. Sprite thường trôi qua đường cũ.

#### 3. Text renderer

- Hàm `uiGlyphIndex(c)` chuyển ASCII → chỉ số ô (fallback '?').
- Hàm `drawText()` emits một push constant + `vkCmdDrawIndexed(6,1,0,0,0)` cho mỗi ký tự không dấu cách. Các helper `drawTextLeft/Center/Right` căn chỉnh theo trục X.
- HUD được tái tạo từ trạng thái game mỗi khung giờ không có cache phức tạp.

#### 4. UI layout

- **Top-left**: `HP: h/m` — đỏ khi HP ≤ 1, vàng khi HP = 2, trắng khi HP ≥ 3.
- **Top-right**: `TIME: s` — làm tròn ceil(surviveTime - elapsed), 0 khi thắng; ánh đèn nhẹ đỏ khi ≤ 10.
- **Centre**: Khi thắng `YOU WIN` lớn vàng, khi thua `YOU LOSE` lớn đỏ.
- **Bottom**: `ESC: QUIT | WASD: MOVE | SPACE: FIRE` — xám nhỏ.
- Bố cục dùng không gian thiết kế 1280×720, biến đổi thành NDC bằng `uy = 2/720`, `ux = uy * (H/W)` để giữ ô font vuông khi thay đổi kích thước cửa sổ.

#### 5. Kết quả (validation & screenshots)

| Test | Kết quả |
|---|---|
| Build từ đầu | 20/20 bước, **0 warning, 0 error** |
| `build.bat` | 0 warning |
| `run.bat --frames 120 --no-vsync` | 0 issue validation, 5040 glyph draws, ~492 FPS |
| `run.bat --frames 600 --no-vsync --survive-time 5` | 0 issue, `[Game] WON - Survived 5 seconds!` |
| `run.bat --frames 600 --no-vsync --player-hp 1 --invuln-time 0.1` | 0 issue, `[Game] LOST - Player HP reached 0` |
| Sync validation (`sync_ui_win`, `sync_ui_lose`) | 0 SYNC-HAZARD, 0 VALIDATION ERROR, 0 WRITE_AFTER_READ |
| Game logic tests (`tests/game_logic_test.cpp`) | 82/82 checks passed |

**Ảnh chụp màn hình** (lưu trong thư mục temp của phiên step17):
- `hud-t1.png` — HUD Playing: HP: 3/3 (white), TIME: 55 (white), hint (grey).
- `win-won-1.png` — WON: YOU WIN (yellow), TIME: 0 (light red), HP: 3/3.
- `lose-lost-1.png` — LOST: YOU LOSE (red), TIME: 56 (white), HP: 0/1 (red).
- `hp3-hp2.png`, `hp3-hit2.png`, `hp3-hit3-b.png` — HP giảm: 2/3 (yellow) → 1/3 (red) → 0/3 + YOU LOSE.
- `countdown-below10-a.png` — TIME: 10 (tint ≤10).
- `resize-small.png`, `resize-large.png`, `resize-small2.png`, `resize-small3.png` — resize sạch, font tỉ lệ.

---

### Mở rộng 22 — Step 18: âm thanh bằng miniaudio

Bước này thêm hiệu ứng âm thanh (SFX) phát theo sự kiện trong game. Âm thanh được
**tổng hợp bằng code** (sine / square / triangle, glide tần số và envelope giảm dần) nên dự án
không phụ thuộc file `.wav` nào; thư viện duy nhất là **miniaudio**
(`third_party/miniaudio.h`, single-header, public domain / MIT0).

- **Thiết bị âm thanh**: `audio_init()` mở một `ma_device` playback 44100 Hz / 2 kênh ở cuối
  `initVulkan()` (sau khi Vulkan device đã sẵn sàng); `audio_shutdown()` dừng và huỷ thiết bị
  trong `cleanup()` trước khi `vkDestroyDevice()`. Nếu mở thiết bị thất bại chương trình vẫn
  chạy bình thường, chỉ là không có tiếng.
- **Tổng hợp âm thanh**: callback `audio_data_callback()` chạy trên luồng âm thanh của miniaudio
  và mix tối đa `AUDIO_MAX_VOICES = 8` voice one-shot mỗi lần được gọi. Mỗi voice có cặp tần số
  đầu/cuối (glide), độ dài, mức âm lượng và loại sóng; envelope gồm attack 5 ms chống tiếng
  "cạch" và decay theo hàm mũ.
- **Bảng SFX** (`kSfx[7]` trong `src/audio.cpp`): `0 = fire`, `1 = hit_enemy`, `2 = enemy_death`,
  `3 = enemy_respawn`, `4 = player_hit`, `5 = win`, `6 = lose`. Các tần số và độ dài giữ nguyên
  theo bản Step 18 dựng sẵn, thêm đuôi tần số và loại sóng để mỗi sự kiện nghe khác nhau.
- **An toàn luồng**: `audio_play()` chỉ chạy trên luồng game — nó ghi tham số rồi
  `active.store(true, release)`, còn luồng âm thanh `active.load(acquire)` rồi mới đọc. Voice chỉ
  bị chiếm khi đang rảnh (không giựt voice đang phát), nên không có ghi đè dữ liệu.
- **Chỉ phát khi có sự kiện thật**: trước đây `audio_play()` được gọi **mỗi frame** cho
  `hit_enemy`, `enemy_respawn` và `player_hit`. Nay số đạn trúng lấy từ giá trị trả về của
  `processBulletCollisions()`; tử sinh và hồi sinh của enemy phát hiện bằng so sánh HP cùng trạng
  thái `Dead` trước/sau `updateEnemyRespawn()`; `player_hit` so sánh HP của player trước/sau
  `processEnemyPlayerDamage()`. Loại `2 = enemy_death` trước đây chưa được gọi ở đâu, nay đã nối
  vào. Riêng `win`/`lose` vốn chỉ chạy một lần vì `updateGame()` return sớm khi game đã kết thúc.
- **Tắt âm thanh**: `--no-audio` được nối vào `g_no_audio` trước khi engine được tạo; khi đó
  `audio_init()` bỏ qua việc mở thiết bị và in `Audio: disabled (--no-audio)`.
- **Kiểm chứng**: build sạch (hết warning `noAudio`); `run.bat --frames 120 --no-vsync` in
  `Audio: miniaudio playback device started (44100 Hz, stereo, 8 voices)` và không có validation
  error; `--no-audio` in đúng dòng "disabled"; chạy tới màn hình WON không lỗi; bộ test logic
  vẫn 82/82.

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
| `glfw3.dll was not found` | Chạy bằng `run.bat`, hoặc thêm thư mục `ucrt64\bin` của MSYS2 vào PATH |
| `cmake was not found on PATH and no MSYS2 install was detected` | Cài MSYS2 rồi chạy đúng dòng `pacman -S --needed ...` mà script in ra; nếu MSYS2 nằm ở chỗ khác thì đặt `MSYS2_ROOT` trỏ tới thư mục đó (xem phần **Build và chạy**) |
| `cmake was not found, although MSYS2 was detected at ...` | MSYS2 đã có nhưng thiếu package cmake/ninja: mở "MSYS2 UCRT64" và chạy `pacman -S --needed mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja` |
| `ninja was not found on PATH` | Cài Ninja (`pacman -S --needed mingw-w64-ucrt-x86_64-ninja`) hoặc cấu hình CMake bằng generator khác |
| `Could NOT find Vulkan` khi chạy `build.bat` | Thiếu loader + header: `pacman -S --needed mingw-w64-ucrt-x86_64-vulkan mingw-w64-ucrt-x86_64-vulkan-headers`, hoặc cài Vulkan SDK rồi đặt `VULKAN_SDK`. **Build chỉ cần header + loader, không cần GPU** — GPU/driver chỉ cần khi *chạy* |
| `Could NOT find glfw3` khi chạy `build.bat` | `pacman -S --needed mingw-w64-ucrt-x86_64-glfw` |
| `glslc not found` khi chạy `build.bat` | `pacman -S --needed mingw-w64-ucrt-x86_64-shaderc` |
| `VK_LAYER_KHRONOS_validation was not found` | Đặt `VK_LAYER_PATH` tới thư mục `ucrt64\bin` của MSYS2 |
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

---

## Phụ lục A — Các mốc phát triển (commit & tag)

Bảng dưới chạy theo thứ tự thời gian (cũ → mới) để đối chiếu với Nhật ký phát triển ở trên.
Cột "Mục" trỏ tới số phần mở rộng tương ứng trong tài liệu này.

| Commit | Tag | Mục | Nội dung |
|---|---|---|---|
| `3428691` | — | — | Initial commit |
| `d2e5838` | — | Mở rộng 1–3 | Vertex/index buffer, MVP uniform descriptors, textured sprite |
| `0b1c714` | — | Mở rộng 4 | WASD/arrow input + delta-time game loop |
| `8a2b44a` | — | Mở rộng 5 | Multiple sprites, camera UBO, per-sprite model push constants |
| `dce7466` | — | Mở rộng 6 | AABB collision + enemy FSM AI + state tint push constants |
| `cbed659` | — | Mở rộng 7 | Bindless multi-texture với descriptor indexing |
| `3baf091` | — | Mở rộng 8 | GPU compute particle simulation (SSBO + instanced draw) |
| `91e84ea` | — | Mở rộng 9 | `VK_KHR_ray_query` 2D shadows/lighting + BLAS/TLAS |
| `e41c841` | `step7-mlp-clean` | Mở rộng 10 | GPU compute MLP cho enemy decisions + FSM fallback |
| `9dad34e` | `step8-mesh-multithread` | Mở rộng 11 | `VK_EXT_mesh_shader` particle pipeline + multi-thread command recording |
| `55cf611` | `step9-gpu-driven-entities` | Mở rộng 12 | GPU-driven decorative entities + GPU-written TLAS |
| `d829b01` | `step10-tlas-timeline-cache-allocator-novsync` | Mở rộng 13 | TLAS incremental update, timeline semaphore, pipeline cache, memory allocator, `--no-vsync` |
| `90cf6f4`, `ba76ed2` | — | — | Cập nhật README |
| `aba6d67` | — | Mở rộng 14 | RT soft shadows/reflections, runtime scale flags, CPU/GPU profiling |
| `1809052` | `step12-rt-lod-decimation-mass-entities`, `step12-rtlod-clean` | Mở rộng 15 | RT LOD/decimation cho mass entities |
| `b71dcfe` | `step13a-budget-alloc-clean` | Mở rộng 16–17 | Sub-allocator device-local, `VK_EXT_memory_budget`, worker imbalance detection, descriptor buffer extension (usage deferred) |
| `4f3c035` | — | — | Dọn dẹp: bỏ probe files khỏi tracking, ignore `vk_probe_*` và `*.exe` |
| `f2c6342` | `step14-dynamic-rendering-sync2-clean` | Mở rộng 18 | Dynamic rendering + Synchronization2 (Vulkan 1.3) |
| `a651b91` | `step14-dynamic-rendering-sync2-clean` | Mở rộng 18 | Sync2 barrier fix for swapchain transition (VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT) |
| `b80ca21` | `step15-reflection-decimation-clean` | Mở rộng 19 | Reflection decimation cho phản chiếu sàn (`--reflection-decimation`) |
| `cf79e05` | `step16-gameplay-hp-bullets-clean` | Mở rộng 20 | Gameplay loop: HP, đạn, enemy chết/hồi sinh, thắng/thua |
| `75cef48` | `step16b-gameplay-fixed` | Mở rộng 20 | Step 16b: sửa bullet/HP/Dead/edge-trigger/blink/TLAS + test logic |
| `ad5e33e` | — | Mở rộng 21 | Step 17: font atlas (tools/generate_font.py) + bindless slot 4 + 112-byte push constant |
| `6d77bcf` | — | Mở rộng 21 | Step 17: sprite shaders (uvRect, uiFlags) + HUD text renderer (HP/TIME/YOU WIN/LOST/hint) |
| `c22ecfe` | `step17-ui-text-clean` | Mở rộng 21 | Step 17: README docs + screenshots + validation results |
| `765c880` | `step18-audio-clean` | Mở rộng 22 | Step 18: khung âm thanh miniaudio (chưa tổng hợp và chưa phát tiếng) |
| `7606d83` | — | Mở rộng 22 | Step 18 (sửa): SFX tổng hợp thật bằng miniaudio, nối `audio_init`/`audio_shutdown` vào `initVulkan`/`cleanup`, `--no-audio` có tác dụng, các tiếng chỉ phát khi có sự kiện thật |
