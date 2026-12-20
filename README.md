# obs-apple-face-tracker

[English](README.md) | [简体中文](README.zh-CN.md)

A **pure Apple Silicon native** OBS Studio video filter plugin for ultra-low-overhead, cinema-smooth real-time face tracking — built from scratch in **Objective-C++20** with **zero `dlib`, zero OpenBLAS, and zero Qt dependencies**.

Instead of reading GPU textures back to CPU memory for legacy `dlib` HOG/CNN inference, `obs-apple-face-tracker` stays entirely on Apple Silicon's **Unified Memory Architecture (UMA)** using **OBS Metal → Metal Compute → `IOSurface` / `CVPixelBuffer` zero-copy → Apple Vision Neural Engine (ANE)**.

---

## Highlights

- **120 KB plugin bundle** (vs ~35 MB for `obs-face-tracker 0.9.1`) — zero bundled models or third-party dylibs.
- **True zero-copy UMA pipeline**: 3-slot `IOSurface` ring buffer shared directly between `MTLTexture` and `CVPixelBufferRef` (64-byte row alignment).
- **Explicit ANE offload**: `VNDetectFaceRectanglesRequestRevision3` pinned to `MLNeuralEngineComputeDevice` (GPU fallback) on a dedicated `QOS_CLASS_USER_INTERACTIVE` queue with strict **Latest-Frame-Wins** dropping.
- **Wait-free-read / lock-free `SeqLock`**: ARM64 `acquire/release` atomic snapshot handoff — zero mutex contention on the OBS render thread.
- **Anti-hijack speaker lock**: IoU + center-distance + area continuity with hysteresis so passers-by don't steal framing.
- **Cinema-smooth camera motion**: 2D constant-velocity Kalman latency prediction + deadzone micro-jitter suppression + analytic critically-damped spring (`zeta = 1.0`).
- **Crisp GPU digital zoom**: 5-tap hardware-bilinear Catmull-Rom bicubic sampling + Contrast-Adaptive Sharpening (CAS), plus an optional zero-CPU shader-drawn Debug Overlay.
- **Adaptive inference scheduling**: 30 Hz (selectable 15/30/60 Hz) when moving or searching; drops automatically to 12 Hz (selectable 8/12/15 Hz) when steady inside the deadzone.

---

## Architecture

```mermaid
flowchart LR
    A["OBS Metal Render Ring\n(3x gs_texrender, frame N-1)"] --> B["Metal Compute\ndownscale_bgra_box4"]
    B --> C["IOSurface / CVPixelBuffer\n(3-slot UMA zero-copy)"]
    C --> D["Apple Vision ANE\n(Latest-Frame-Wins)"]
    D --> E["SpeakerSelector\n(anti-hijack hysteresis)"]
    E --> F["ARM64 SeqLock\n(lock-free snapshot)"]
    F --> G["Kalman + Deadzone +\nCritically-Damped Spring"]
    G --> H["Catmull-Rom 5-tap + CAS\n+ Debug Overlay Shader"]
```

---

## Apple M4 Head-to-Head Benchmark

Measured on **Apple M4 (32 GB Unified Memory, macOS 27.3)** with the same 16:9 portrait (`tests/test_portrait.jpg`) against installed `obs-face-tracker 0.9.1` (linked with Homebrew OpenBLAS and using its bundled `.dat` models).

*CPU Core Usage % = `(user + sys CPU time) / wall time × 100%` (`100%` = 1 full core).*

### 30 Hz Paced Load (90 frames = 3.0 s)

| Implementation | Pipeline | CPU Core % | Latency (p50 / p95) | Dropped / >33ms | Detection | RSS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`obs-apple-face-tracker`** | 1920×1080 → 320×180 (Metal+ANE) | **`9.07%`** | GPU `220 µs` / ANE `4.35 ms` (`5.98 ms`) | **`0 / 0`** | **100%** | 92.5 MB (`+0.06`) |
| **`obs-apple-face-tracker`** | 3840×2160 → 320×180 (Metal+ANE) | **`10.27%`** | GPU `271 µs` / ANE `4.34 ms` (`7.72 ms`) | **`0 / 0`** | **100%** | 117.5 MB (`+0.03`) |
| `obs-face-tracker` (`dlib` HOG) | 1920×1080 → 320×180 (CPU only*) | `12.80%` | `3.54 ms` / `8.11 ms` | `0 / 90` | 100% | 85.8 MB |
| `obs-face-tracker` (HOG 1Hz + Tracker 29Hz) | 1920×1080 → 960×540 (CPU only*) | `13.99%` | HOG `29.40 ms` / Trk `3.32 ms` (`7.49 ms`) | `1 / 90` | 100% | 94.8 MB |
| `obs-face-tracker` (`dlib` MMOD CNN) | 1920×1080 → 320×180 (OpenBLAS) | **`100.62%`** | **`28.66 ms`** / `29.53 ms` | Cannot sustain | **`0%`** (0/10) | 188.1 MB |

> \* The `dlib` baselines read directly from CPU RAM and **exclude** real OBS GPU→CPU staging readback overhead. Our numbers include the **full** `MTLTexture → Metal Compute → IOSurface → CVPixelBuffer → ANE Vision` pipeline. In idle speech inside the deadzone, adaptive rate control drops inference to 12 Hz, cutting CPU usage further.

### Peak Throughput & Footprint

| Metric | `obs-apple-face-tracker` | `obs-face-tracker 0.9.1` |
| :--- | :---: | :---: |
| Plugin bundle size | **`120 KB`** | `35 MB` |
| Bundled ML models | **`0 B`** | `9.6 MB` (3 `.dat` files) |
| Bundled third-party dylibs | **`0`** | `5` (~24 MB: OpenBLAS, gfortran, gomp, etc.) |
| External GUI dependency | **None** | QtWidgets / QtGui / QtCore |
| Peak FPS (1080p → 320×180) | **`246.0 FPS`** *(vs MMOD CNN `35.03 FPS`)* | `35.03 FPS` (CNN) / `307.9 FPS` (HOG*) |
| Peak FPS (4K → 320×180) | **`226.3 FPS`** | — |

---

## Requirements

- **Apple Silicon Mac** (M1 / M2 / M3 / M4 or newer)
- **macOS 14.0+** (verified on macOS 27.3 / Apple M4)
- **OBS Studio 32+** (verified on **OBS Studio 33.0.3**) with the **Metal** renderer enabled
- Xcode Command Line Tools & CMake 3.22+

---

## Quickstart (Build & Install)

```bash
git clone https://github.com/Xy2002/obs-apple-face-tracker.git
cd obs-apple-face-tracker
./scripts/build_and_install.sh
```

The script automatically sparse-clones OBS 33.0.3 headers (`libobs` / `libobs-metal`), compiles with `-O3 -mcpu=native` (pass `-DAFT_PORTABLE_ARM64=ON` for `-mcpu=apple-m1` distribution builds), runs unit tests, ad-hoc codesigns `obs-apple-face-tracker.plugin`, and installs it into:

```text
~/Library/Application Support/obs-studio/plugins/obs-apple-face-tracker.plugin
```

### Enable OBS Metal Renderer (Required)

1. Open OBS Studio → **Settings → Video → Renderer**.
2. Select **Metal (Experimental)** and click **OK**.
3. **Fully quit and restart OBS**.
   *(Alternative: quit OBS and set `Renderer=Metal` under `[Video]` in `~/Library/Application Support/obs-studio/global.ini`.)*

### Add the Filter

1. Right-click any Video Capture / Camera / Media source → **Filters → `+` → `Apple Silicon Face Tracker (Metal + ANE)`**.
2. *(Optional)* Enable **Diagnostics → Show Debug Overlay** to visualize the green locked-face box, cyan deadzone, and amber searching indicator. Click **Refresh Telemetry** to inspect live GPU/ANE latency and drop counters.

### Low-Latency Webcam Tip

The filter renders the current frame `N` with **zero added frame delay**. If your camera preview still feels sluggish:

- Open your **Video Capture Device** properties and **uncheck `Use Buffering`** (macOS USB webcams with buffering enabled often add 100–250 ms of latency).
- For ultra-snappy tracking, set **Smoothing (Spring Speed)** to `14.0–18.0`, **Deadzone Radius** to `0.008–0.012`, **ANE Inference Resolution** to `320 px`, and **Active Rate** to `60 Hz`.

---

## Benchmarks & Tests

```bash
# Run lock-free SeqLock, SpeakerSelector, CameraController & AdaptiveRate unit tests
./build/unit_tests

# Standalone Metal -> IOSurface -> Vision ANE benchmark (1080p & 4K)
./build/metal_ane_benchmark tests/test_portrait.jpg
```

To reproduce the optional `compare_benchmark` against `dlib` (never linked into the `.plugin` bundle):

```bash
git clone --depth 1 --branch v19.24.6 https://github.com/davisking/dlib.git third_party/dlib
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target compare_benchmark -j
./build/compare_benchmark tests/test_portrait.jpg
```

---

## License

Licensed under the **GNU General Public License v2.0 (GPL-2.0)** — see [LICENSE](LICENSE) for details.
