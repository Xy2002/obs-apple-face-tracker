# obs-apple-face-tracker

[English](README.md) | [简体中文](README.zh-CN.md)

从零打造的**纯 Apple Silicon 原生** OBS Studio 实时人脸跟拍滤镜插件，基于 **Objective-C++20** 编写，**零 `dlib`、零 OpenBLAS、零 Qt 依赖**。

彻底抛弃传统插件“GPU 纹理回读 CPU 内存 + `dlib` 推理”的重开销管线，全程运行在 Apple Silicon **统一内存（UMA）** 上：**OBS Metal → Metal Compute → `IOSurface` / `CVPixelBuffer` 零拷贝 → Apple Vision 神经网络引擎（ANE）**。

---

## 核心特性

- **极致轻量（`120 KB`）**：相比 `obs-face-tracker 0.9.1`（`35 MB`）缩小近 **298 倍**，无内置模型文件与第三方动态库。
- **真正 UMA 零拷贝**：3 槽位 `IOSurface` 环形缓冲（64 字节行对齐），同一块内存同时绑定为 `MTLTexture` 与 `CVPixelBufferRef`。
- **显式绑定 ANE**：`VNDetectFaceRectanglesRequestRevision3` 通过 CoreML API 显式锁定 `MLNeuralEngineComputeDevice`（GPU 兜底），独立 `QOS_CLASS_USER_INTERACTIVE` 队列，严格 **Latest-Frame-Wins** 丢弃过期帧。
- **ARM64 无锁通信**：基于 `std::atomic<uint64_t>` 词数组与 `acquire/release` 屏障的 `SeqLock`，渲染线程零锁读取。
- **防劫持主讲人锁定**：IoU + 中心距离 + 面积连续性匹配，支持 1.5s 滞回防路人抢镜与遮挡保持。
- **电影级平滑运镜**：2D 恒速卡尔曼延迟补偿 + 死区防微抖 + 解析临界阻尼弹簧（`zeta = 1.0`）。
- **高画质变焦与调试**：5-tap 硬件双线性 Catmull-Rom + CAS 对比度自适应锐化，内置零 CPU 开销着色器调试叠加层。
- **自适应推理帧率**：运动/搜脸时默认 30Hz（可选 15/30/60Hz），静止在死区内自动降至 12Hz（可选 8/12/15Hz）。

---

## 架构管线

```mermaid
flowchart LR
    A["OBS Metal 渲染环\n(3x gs_texrender, 帧 N-1)"] --> B["Metal Compute\ndownscale_bgra_box4"]
    B --> C["IOSurface / CVPixelBuffer\n(3 槽 UMA 零拷贝)"]
    C --> D["Apple Vision ANE\n(Latest-Frame-Wins)"]
    D --> E["SpeakerSelector\n(防劫持滞回锁定)"]
    E --> F["ARM64 SeqLock\n(无锁快照读取)"]
    F --> G["卡尔曼 + 死区 +\n临界阻尼弹簧"]
    G --> H["Catmull-Rom 5-tap + CAS\n+ 调试叠加层着色器"]
```

---

## Apple M4 同机实测对比

测试环境：**Apple M4（32 GB 统一内存，macOS 27.3）**，使用同一张 16:9 人像 [tests/test_portrait.jpg](tests/test_portrait.jpg) 与本机安装的 `obs-face-tracker 0.9.1`（已链接 Homebrew OpenBLAS，加载其真实 `.dat` 模型）。

*CPU 单核占用 % = `(user + sys CPU 时间) / 墙钟时间 × 100%`（`100%` 代表占满 1 个核心）。*

### 30 Hz 实际直播负载（90 帧 = 3.0 s）

| 方案 | 管线 | CPU 单核占用 | 延迟 (p50 / p95) | 丢帧 / 超 33ms | 检出率 | RSS 内存 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`obs-apple-face-tracker`** | 1920×1080 → 320×180 (Metal+ANE) | **`9.07%`** | GPU `220 µs` / ANE `4.35 ms` (`5.98 ms`) | **`0 / 0`** | **100%** | 92.5 MB (`+0.06`) |
| **`obs-apple-face-tracker`** | 3840×2160 → 320×180 (Metal+ANE) | **`10.27%`** | GPU `271 µs` / ANE `4.34 ms` (`7.72 ms`) | **`0 / 0`** | **100%** | 117.5 MB (`+0.03`) |
| `obs-face-tracker` (`dlib` HOG) | 1920×1080 → 320×180 (纯 CPU 内存*) | `12.80%` | `3.54 ms` / `8.11 ms` | `0 / 90` | 100% | 85.8 MB |
| `obs-face-tracker` (HOG 1Hz + Tracker 29Hz) | 1920×1080 → 960×540 (纯 CPU 内存*) | `13.99%` | HOG `29.40 ms` / Trk `3.32 ms` (`7.49 ms`) | `1 / 90` | 100% | 94.8 MB |
| `obs-face-tracker` (`dlib` MMOD CNN) | 1920×1080 → 320×180 (OpenBLAS) | **`100.62%`** | **`28.66 ms`** / `29.53 ms` | 无法跑满 | **`0%`** (0/10) | 188.1 MB |

> \* `dlib` 基线直接读取 CPU 内存数组，**未计入**真实 OBS 中的 GPU→CPU 纹理回读开销；我们的数据已包含完整的 `MTLTexture → Metal Compute → IOSurface → CVPixelBuffer → ANE Vision` 全链路。静止说话进入死区后会自动降频至 12Hz，实际 CPU 占用还会更低。

### 体积与极限吞吐

| 指标 | `obs-apple-face-tracker` | `obs-face-tracker 0.9.1` |
| :--- | :---: | :---: |
| 插件包大小 | **`120 KB`** | `35 MB` |
| 内置模型体积 | **`0 B`** | `9.6 MB`（3 个 `.dat`） |
| 捆绑第三方动态库 | **`0 个`** | `5 个`（~24 MB：OpenBLAS、gfortran、gomp 等） |
| 外部 GUI 依赖 | **无** | QtWidgets / QtGui / QtCore |
| 峰值吞吐 (1080p → 320×180) | **`246.0 FPS`** *(对比 MMOD CNN `35.03 FPS`)* | `35.03 FPS` (CNN) / `307.9 FPS` (HOG*) |
| 峰值吞吐 (4K → 320×180) | **`226.3 FPS`** | — |

---

## 环境要求

- **Apple Silicon Mac**（M1 / M2 / M3 / M4 及更新）
- **macOS 14.0+**（已在 macOS 27.3 / Apple M4 实测）
- **OBS Studio 32+**（已在 **OBS Studio 33.0.3** 实测），且需启用 **Metal** 渲染器
- Xcode Command Line Tools 与 CMake 3.22+

---

## 快速构建与安装

```bash
git clone https://github.com/Xy2002/obs-apple-face-tracker.git
cd obs-apple-face-tracker
./scripts/build_and_install.sh
```

脚本会自动稀疏拉取 OBS 33.0.3 头文件（`libobs` / `libobs-metal`）、使用 `-O3 -mcpu=native` 编译（如需打包分发给 M1–M4，可传入 `-DAFT_PORTABLE_ARM64=ON`）、运行单元测试、完成 ad-hoc 签名并安装至：

```text
~/Library/Application Support/obs-studio/plugins/obs-apple-face-tracker.plugin
```

### 开启 OBS Metal 渲染器（必选）

1. 打开 OBS → **设置 → 视频 → 渲染器**。
2. 选择 **`Metal (实验性)`**，确定后**完全退出并重启 OBS**。
   *（备选：退出 OBS 后在 `~/Library/Application Support/obs-studio/global.ini` 的 `[Video]` 段将 `Renderer=OpenGL` 改为 `Renderer=Metal`。）*

### 添加滤镜

1. 右键任意摄像头 / 采集卡 / 媒体源 → **滤镜 → `+` → `Apple Silicon Face Tracker (Metal + ANE)`**。
2. 如需查看调试框，勾选 **Diagnostics → Show Debug Overlay**（绿框锁定人脸 / 青框死区 / 橙标搜脸状态），点击 **Refresh Telemetry** 可查看实时 GPU/ANE 耗时与丢帧统计。

### 低延迟排查小贴士

本滤镜直接渲染当前帧 `N`，**对视频本身 0 帧缓冲延迟**。如感觉预览延迟偏高：

- 双击「视频采集设备」，**取消勾选「使用缓冲（Use Buffering）」**（macOS USB 摄像头开启缓冲常增加 100–250 ms 延迟）。
- 如希望跟拍更加跟手，可将 **Smoothing (Spring Speed)** 调至 `14.0–18.0`、**Deadzone Radius** 调至 `0.008–0.012`、**ANE Inference Resolution** 保持 `320 px`、**Active Rate** 选 `60 Hz`。

---

## 单元测试与基准测试

```bash
# 运行 SeqLock、防劫持、卡尔曼弹簧与动态帧率单元测试
./build/unit_tests

# 运行独立 Metal -> IOSurface -> Vision ANE 基准测试（1080p & 4K）
./build/metal_ane_benchmark tests/test_portrait.jpg
```

如需复现与 `dlib` 的对比测试（`dlib` **不会**链接进 `.plugin` 插件包）：

```bash
git clone --depth 1 --branch v19.24.6 https://github.com/davisking/dlib.git third_party/dlib
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target compare_benchmark -j
./build/compare_benchmark tests/test_portrait.jpg
```

---

## 开源协议

基于 **GNU General Public License v2.0 (GPL-2.0)** 开源，详见 [LICENSE](LICENSE)。
