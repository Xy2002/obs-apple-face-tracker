#import "lock_free_state.hpp"
#import "metal_iosurface_pool.hpp"
#import "vision_engine.hpp"

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#import <mach/mach.h>
#import <sys/resource.h>

#include <dlib/dnn.h>
#include <dlib/image_processing.h>
#include <dlib/image_processing/correlation_tracker.h>
#include <dlib/image_processing/frontal_face_detector.h>
#include <dlib/matrix.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

// Exact dlib MMOD 5-layer ResNet face detector used by obs-face-tracker's face-detector-dlib-cnn.cpp
template <long num_filters, typename SUBNET>
using con5d = dlib::con<num_filters, 5, 5, 2, 2, SUBNET>;
template <long num_filters, typename SUBNET>
using con5 = dlib::con<num_filters, 5, 5, 1, 1, SUBNET>;
template <typename SUBNET>
using downsampler = dlib::relu<dlib::affine<con5d<32, dlib::relu<dlib::affine<con5d<32, dlib::relu<dlib::affine<con5d<16, SUBNET>>>>>>>>>;
template <typename SUBNET>
using rcon5 = dlib::relu<dlib::affine<con5<45, SUBNET>>>;
using mmod_net_type = dlib::loss_mmod<
    dlib::con<1, 9, 9, 1, 1, rcon5<rcon5<rcon5<downsampler<dlib::input_rgb_image_pyramid<dlib::pyramid_down<6>>>>>>>>;

inline uint64_t monotonicNowNs() noexcept {
    using namespace std::chrono;
    return static_cast<uint64_t>(
        duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

uint64_t processCpuTimeUs() noexcept {
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) != 0) {
        return 0;
    }
    const uint64_t user_us = static_cast<uint64_t>(ru.ru_utime.tv_sec) * 1000000ULL +
                             static_cast<uint64_t>(ru.ru_utime.tv_usec);
    const uint64_t sys_us = static_cast<uint64_t>(ru.ru_stime.tv_sec) * 1000000ULL +
                            static_cast<uint64_t>(ru.ru_stime.tv_usec);
    return user_us + sys_us;
}

double processRssMB() noexcept {
    mach_task_basic_info info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) {
        return 0.0;
    }
    return static_cast<double>(info.resident_size) / (1024.0 * 1024.0);
}

uint64_t percentile(std::vector<uint64_t> &v, double p) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const size_t idx = std::min(v.size() - 1, static_cast<size_t>(std::llround(p * (v.size() - 1))));
    return v[idx];
}

// Renders portrait PNG into a CPU BGRA buffer (row stride = w * 4).
std::vector<uint8_t> loadPortraitBGRA(NSString *imagePath, uint32_t w, uint32_t h) {
    std::vector<uint8_t> pixels(static_cast<size_t>(w) * h * 4, 0);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        pixels.data(), w, h, 8, static_cast<size_t>(w) * 4, cs,
        static_cast<uint32_t>(kCGImageAlphaPremultipliedFirst) | static_cast<uint32_t>(kCGBitmapByteOrder32Little));
    CGColorSpaceRelease(cs);

    CGContextSetRGBFillColor(ctx, 0.14, 0.16, 0.22, 1.0);
    CGContextFillRect(ctx, CGRectMake(0, 0, w, h));

    if (imagePath) {
        NSURL *url = [NSURL fileURLWithPath:imagePath];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
        if (src) {
            CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
            if (img) {
                const CGFloat iw = CGImageGetWidth(img);
                const CGFloat ih = CGImageGetHeight(img);
                const CGFloat scale = std::min(static_cast<CGFloat>(w) / iw, static_cast<CGFloat>(h) / ih);
                const CGFloat dw = iw * scale;
                const CGFloat dh = ih * scale;
                CGContextDrawImage(ctx, CGRectMake((w - dw) * 0.5, (h - dh) * 0.5, dw, dh), img);
                CGImageRelease(img);
            }
            CFRelease(src);
        }
    }
    CGContextRelease(ctx);
    return pixels;
}

id<MTLTexture> uploadBGRAtoMetal(id<MTLDevice> device, const std::vector<uint8_t> &bgra, uint32_t w, uint32_t h) {
    MTLTextureDescriptor *desc = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                     width:w
                                    height:h
                                 mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    desc.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
    [tex replaceRegion:MTLRegionMake2D(0, 0, w, h)
           mipmapLevel:0
             withBytes:bgra.data()
           bytesPerRow:static_cast<NSUInteger>(w) * 4];
    return tex;
}

// Fast CPU BGRA -> RGB bilinear-ish/box downscale simulating obs-face-tracker's CPU staging conversion.
void cpuDownscaleBGRAtoRGB(
    const std::vector<uint8_t> &src_bgra, uint32_t src_w, uint32_t src_h,
    dlib::matrix<dlib::rgb_pixel> &dst, uint32_t dst_w, uint32_t dst_h) {
    if (static_cast<uint32_t>(dst.nc()) != dst_w || static_cast<uint32_t>(dst.nr()) != dst_h) {
        dst.set_size(dst_h, dst_w);
    }
    const float sx = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float sy = static_cast<float>(src_h) / static_cast<float>(dst_h);
    for (uint32_t y = 0; y < dst_h; ++y) {
        const uint32_t sy0 = std::min(src_h - 1, static_cast<uint32_t>(y * sy));
        const uint8_t *row = src_bgra.data() + static_cast<size_t>(sy0) * src_w * 4;
        for (uint32_t x = 0; x < dst_w; ++x) {
            const uint32_t sx0 = std::min(src_w - 1, static_cast<uint32_t>(x * sx));
            const uint8_t *p = row + static_cast<size_t>(sx0) * 4;
            // BGRA little-endian: p[0]=B, p[1]=G, p[2]=R
            dst(y, x) = dlib::rgb_pixel(p[2], p[1], p[0]);
        }
    }
}

void runOursScenario(id<MTLDevice> device, const std::vector<uint8_t> &bgra,
                     uint32_t src_w, uint32_t src_h, uint32_t max_edge, int peak_frames) {
    id<MTLTexture> srcTex = uploadBGRAtoMetal(device, bgra, src_w, src_h);
    aft::MetalIOSurfacePool pool;
    if (!pool.initialize(device, src_w, src_h, max_edge)) {
        std::fprintf(stderr, "Failed to initialize MetalIOSurfacePool\n");
        return;
    }

    aft::SeqLock<aft::FaceDetectionSnapshot> snapshot;
    aft::VisionEngine vision(pool, snapshot);

    std::mutex mu;
    std::vector<uint64_t> gpu_us_samples;
    std::vector<uint64_t> vis_us_samples;
    std::atomic<int> detected{0};

    vision.setCompletionHook([&](const aft::FaceDetectionSnapshot &s) {
        std::lock_guard<std::mutex> lock(mu);
        gpu_us_samples.push_back(s.gpu_downscale_us);
        vis_us_samples.push_back(s.vision_us);
        if (s.has_face) {
            detected.fetch_add(1, std::memory_order_relaxed);
        }
    });

    // Warm-up 5 frames
    for (int i = 0; i < 5; ++i) {
        const uint64_t target_done = vision.completedFrames() + 1;
        while (!pool.submitDownscale(srcTex, monotonicNowNs(), [&](int slot, uint64_t gpu_us, uint64_t cap) {
            vision.enqueueSlot(slot, gpu_us, cap, 30.0f);
        })) {
            std::this_thread::yield();
        }
        pool.waitUntilIdle();
        vision.waitForIdle();
        while (vision.completedFrames() < target_done) std::this_thread::yield();
    }

    std::printf("\n--- [Ours] Metal + IOSurface Zero-Copy + Vision ANE (%ux%u -> %ux%u) ---\n",
                src_w, src_h, pool.width(), pool.height());

    // 30Hz Paced (90 frames = 3.0s)
    {
        std::lock_guard<std::mutex> lock(mu);
        gpu_us_samples.clear();
        vis_us_samples.clear();
        detected.store(0);
    }
    const uint64_t dg0 = pool.droppedGpuFrames();
    const uint64_t da0 = vision.droppedAneFrames();
    const int paced_n = 90;
    const auto interval = std::chrono::microseconds(33333);
    auto next_tick = std::chrono::steady_clock::now();
    const uint64_t cpu0 = processCpuTimeUs();
    const uint64_t wall0 = monotonicNowNs();
    const double rss0 = processRssMB();

    for (int i = 0; i < paced_n; ++i) {
        pool.submitDownscale(srcTex, monotonicNowNs(), [&](int slot, uint64_t gpu_us, uint64_t cap) {
            vision.enqueueSlot(slot, gpu_us, cap, 30.0f);
        });
        next_tick += interval;
        std::this_thread::sleep_until(next_tick);
    }
    pool.waitUntilIdle();
    vision.waitForIdle();

    const uint64_t cpu_used = processCpuTimeUs() - cpu0;
    const double wall_us = static_cast<double>(monotonicNowNs() - wall0) * 1e-3;
    const double cpu_pct = (wall_us > 0.0) ? (static_cast<double>(cpu_used) / wall_us * 100.0) : 0.0;
    const double rss1 = processRssMB();

    {
        std::lock_guard<std::mutex> lock(mu);
        std::printf("  [30Hz Paced, %d frames]\n", paced_n);
        std::printf("    CPU Core Usage   : %.2f%% (cpu=%.1fms / wall=%.1fms)\n",
                    cpu_pct, cpu_used / 1000.0, wall_us / 1000.0);
        std::printf("    GPU Downscale    : p50=%llu us  p95=%llu us\n",
                    static_cast<unsigned long long>(percentile(gpu_us_samples, 0.50)),
                    static_cast<unsigned long long>(percentile(gpu_us_samples, 0.95)));
        std::printf("    ANE Vision       : p50=%.2f ms  p95=%.2f ms\n",
                    percentile(vis_us_samples, 0.50) / 1000.0,
                    percentile(vis_us_samples, 0.95) / 1000.0);
        std::printf("    Dropped GPU/ANE  : %llu / %llu\n",
                    static_cast<unsigned long long>(pool.droppedGpuFrames() - dg0),
                    static_cast<unsigned long long>(vision.droppedAneFrames() - da0));
        std::printf("    Face Detected    : %d / %zu (%.1f%%)\n",
                    detected.load(), vis_us_samples.size(),
                    vis_us_samples.empty() ? 0.0 : (100.0 * detected.load() / vis_us_samples.size()));
        std::printf("    RSS (MB)         : %.2f (delta %+.2f)\n", rss1, rss1 - rss0);
    }

    // Peak Throughput (300 frames)
    {
        std::lock_guard<std::mutex> lock(mu);
        gpu_us_samples.clear();
        vis_us_samples.clear();
        detected.store(0);
    }
    const uint64_t done0 = vision.completedFrames();
    const uint64_t p_cpu0 = processCpuTimeUs();
    const uint64_t p_wall0 = monotonicNowNs();
    const double p_rss0 = processRssMB();

    for (int i = 0; i < peak_frames; ++i) {
        const uint64_t target_done = done0 + static_cast<uint64_t>(i + 1);
        while (!pool.submitDownscale(srcTex, monotonicNowNs(), [&](int slot, uint64_t gpu_us, uint64_t cap) {
            vision.enqueueSlot(slot, gpu_us, cap, 60.0f);
        })) {
            std::this_thread::yield();
        }
        while (vision.completedFrames() + 1 < target_done) std::this_thread::yield();
    }
    pool.waitUntilIdle();
    vision.waitForIdle();

    const uint64_t p_cpu_used = processCpuTimeUs() - p_cpu0;
    const double p_wall_us = static_cast<double>(monotonicNowNs() - p_wall0) * 1e-3;
    const double p_cpu_pct = (p_wall_us > 0.0) ? (static_cast<double>(p_cpu_used) / p_wall_us * 100.0) : 0.0;
    const double p_rss1 = processRssMB();

    {
        std::lock_guard<std::mutex> lock(mu);
        const double fps = static_cast<double>(vis_us_samples.size()) / std::max(1e-6, p_wall_us * 1e-6);
        std::printf("  [Peak Throughput, %d frames]\n", peak_frames);
        std::printf("    Peak FPS         : %.1f FPS\n", fps);
        std::printf("    CPU Core Usage   : %.2f%% (cpu=%.1fms / wall=%.1fms)\n",
                    p_cpu_pct, p_cpu_used / 1000.0, p_wall_us / 1000.0);
        std::printf("    GPU Downscale    : p50=%llu us  p95=%llu us\n",
                    static_cast<unsigned long long>(percentile(gpu_us_samples, 0.50)),
                    static_cast<unsigned long long>(percentile(gpu_us_samples, 0.95)));
        std::printf("    ANE Vision       : p50=%.2f ms  p95=%.2f ms\n",
                    percentile(vis_us_samples, 0.50) / 1000.0,
                    percentile(vis_us_samples, 0.95) / 1000.0);
        std::printf("    RSS (MB)         : %.2f (delta %+.2f)\n", p_rss1, p_rss1 - p_rss0);
    }
}

void runDlibHogScenario(const std::vector<uint8_t> &src_bgra, uint32_t src_w, uint32_t src_h,
                        uint32_t dst_w, uint32_t dst_h, const std::string &hog_path) {
    dlib::frontal_face_detector detector;
    bool loaded_custom = false;
    try {
        if (!hog_path.empty()) {
            dlib::deserialize(hog_path) >> detector;
            loaded_custom = true;
        }
    } catch (...) {
        loaded_custom = false;
    }
    if (!loaded_custom) {
        detector = dlib::get_frontal_face_detector();
    }

    dlib::matrix<dlib::rgb_pixel> img;
    cpuDownscaleBGRAtoRGB(src_bgra, src_w, src_h, img, dst_w, dst_h);
    (void)detector(img); // warm-up

    std::printf("\n--- [obs-face-tracker Baseline A] dlib HOG (%ux%u -> %ux%u, model=%s) ---\n",
                src_w, src_h, dst_w, dst_h, loaded_custom ? "obs-face-tracker.dat" : "builtin");

    // 30Hz Paced (90 frames)
    const int paced_n = 90;
    const auto interval = std::chrono::microseconds(33333);
    auto next_tick = std::chrono::steady_clock::now();
    std::vector<uint64_t> lat_us;
    lat_us.reserve(paced_n);
    int detected = 0;
    int over_budget = 0;

    const double rss0 = processRssMB();
    const uint64_t cpu0 = processCpuTimeUs();
    const uint64_t wall0 = monotonicNowNs();

    for (int i = 0; i < paced_n; ++i) {
        const uint64_t t0 = monotonicNowNs();
        cpuDownscaleBGRAtoRGB(src_bgra, src_w, src_h, img, dst_w, dst_h);
        auto dets = detector(img);
        const uint64_t dt_us = (monotonicNowNs() - t0) / 1000ULL;
        lat_us.push_back(dt_us);
        if (!dets.empty()) ++detected;
        if (dt_us > 33333) ++over_budget;

        next_tick += interval;
        const auto now = std::chrono::steady_clock::now();
        if (next_tick > now) {
            std::this_thread::sleep_until(next_tick);
        }
    }

    const uint64_t cpu_used = processCpuTimeUs() - cpu0;
    const double wall_us = static_cast<double>(monotonicNowNs() - wall0) * 1e-3;
    const double cpu_pct = (wall_us > 0.0) ? (static_cast<double>(cpu_used) / wall_us * 100.0) : 0.0;
    const double rss1 = processRssMB();

    std::printf("  [30Hz Paced, %d frames]\n", paced_n);
    std::printf("    CPU Core Usage   : %.2f%% (cpu=%.1fms / wall=%.1fms)\n",
                cpu_pct, cpu_used / 1000.0, wall_us / 1000.0);
    std::printf("    HOG+Downscale    : p50=%.2f ms  p95=%.2f ms (over 33ms budget: %d/%d)\n",
                percentile(lat_us, 0.50) / 1000.0, percentile(lat_us, 0.95) / 1000.0,
                over_budget, paced_n);
    std::printf("    Face Detected    : %d / %d (%.1f%%)\n",
                detected, paced_n, 100.0 * detected / paced_n);
    std::printf("    RSS (MB)         : %.2f (delta %+.2f)\n", rss1, rss1 - rss0);

    // Peak Throughput (100 frames)
    const int peak_n = 100;
    lat_us.clear();
    const uint64_t p_cpu0 = processCpuTimeUs();
    const uint64_t p_wall0 = monotonicNowNs();
    for (int i = 0; i < peak_n; ++i) {
        const uint64_t t0 = monotonicNowNs();
        cpuDownscaleBGRAtoRGB(src_bgra, src_w, src_h, img, dst_w, dst_h);
        auto dets = detector(img);
        (void)dets;
        lat_us.push_back((monotonicNowNs() - t0) / 1000ULL);
    }
    const uint64_t p_cpu_used = processCpuTimeUs() - p_cpu0;
    const double p_wall_us = static_cast<double>(monotonicNowNs() - p_wall0) * 1e-3;
    std::printf("  [Peak Throughput, %d frames]\n", peak_n);
    std::printf("    Peak FPS         : %.1f FPS\n",
                static_cast<double>(peak_n) / std::max(1e-6, p_wall_us * 1e-6));
    std::printf("    CPU Core Usage   : %.2f%%\n",
                static_cast<double>(p_cpu_used) / std::max(1.0, p_wall_us) * 100.0);
    std::printf("    HOG+Downscale    : p50=%.2f ms  p95=%.2f ms\n",
                percentile(lat_us, 0.50) / 1000.0, percentile(lat_us, 0.95) / 1000.0);
}

void runDlibHybridScenario(const std::vector<uint8_t> &src_bgra, uint32_t src_w, uint32_t src_h,
                           uint32_t dst_w, uint32_t dst_h, const std::string &hog_path) {
    dlib::frontal_face_detector detector;
    try {
        dlib::deserialize(hog_path) >> detector;
    } catch (...) {
        detector = dlib::get_frontal_face_detector();
    }

    dlib::matrix<dlib::rgb_pixel> img;
    cpuDownscaleBGRAtoRGB(src_bgra, src_w, src_h, img, dst_w, dst_h);
    auto init_dets = detector(img);
    if (init_dets.empty()) {
        std::printf("\n--- [obs-face-tracker Baseline B] dlib HOG + correlation_tracker (%ux%u -> %ux%u) ---\n",
                    src_w, src_h, dst_w, dst_h);
        std::printf("  Skipped: no initial face detected by HOG at %ux%u\n", dst_w, dst_h);
        return;
    }

    dlib::correlation_tracker tracker;
    tracker.start_track(img, init_dets[0]);
    tracker.update(img); // warm-up

    std::printf("\n--- [obs-face-tracker Baseline B] dlib HOG(1Hz) + correlation_tracker(29Hz) (%ux%u -> %ux%u) ---\n",
                src_w, src_h, dst_w, dst_h);

    const int n = 90;
    const auto interval = std::chrono::microseconds(33333);
    auto next_tick = std::chrono::steady_clock::now();
    std::vector<uint64_t> hog_us;
    std::vector<uint64_t> trk_us;
    int over_budget = 0;

    const double rss0 = processRssMB();
    const uint64_t cpu0 = processCpuTimeUs();
    const uint64_t wall0 = monotonicNowNs();

    for (int i = 0; i < n; ++i) {
        const uint64_t t0 = monotonicNowNs();
        cpuDownscaleBGRAtoRGB(src_bgra, src_w, src_h, img, dst_w, dst_h);
        if (i % 30 == 0) {
            auto dets = detector(img);
            if (!dets.empty()) {
                tracker.start_track(img, dets[0]);
            }
            const uint64_t dt_us = (monotonicNowNs() - t0) / 1000ULL;
            hog_us.push_back(dt_us);
            if (dt_us > 33333) ++over_budget;
        } else {
            tracker.update(img);
            const uint64_t dt_us = (monotonicNowNs() - t0) / 1000ULL;
            trk_us.push_back(dt_us);
            if (dt_us > 33333) ++over_budget;
        }

        next_tick += interval;
        const auto now = std::chrono::steady_clock::now();
        if (next_tick > now) {
            std::this_thread::sleep_until(next_tick);
        }
    }

    const uint64_t cpu_used = processCpuTimeUs() - cpu0;
    const double wall_us = static_cast<double>(monotonicNowNs() - wall0) * 1e-3;
    const double cpu_pct = (wall_us > 0.0) ? (static_cast<double>(cpu_used) / wall_us * 100.0) : 0.0;
    const double rss1 = processRssMB();

    std::printf("  [30Hz Paced, %d frames (3s)]\n", n);
    std::printf("    CPU Core Usage   : %.2f%% (cpu=%.1fms / wall=%.1fms)\n",
                cpu_pct, cpu_used / 1000.0, wall_us / 1000.0);
    std::printf("    HOG Frame (1Hz)  : p50=%.2f ms\n", percentile(hog_us, 0.50) / 1000.0);
    std::printf("    Tracker (29Hz)   : p50=%.2f ms  p95=%.2f ms\n",
                percentile(trk_us, 0.50) / 1000.0, percentile(trk_us, 0.95) / 1000.0);
    std::printf("    Over 33ms Budget : %d / %d frames\n", over_budget, n);
    std::printf("    Effective FPS    : %.1f FPS\n",
                static_cast<double>(n) / std::max(1e-6, wall_us * 1e-6));
    std::printf("    RSS (MB)         : %.2f (delta %+.2f)\n", rss1, rss1 - rss0);
}

void runDlibCnnScenario(const std::vector<uint8_t> &src_bgra, uint32_t src_w, uint32_t src_h,
                        uint32_t dst_w, uint32_t dst_h, const std::string &cnn_path) {
    std::printf("\n--- [obs-face-tracker Baseline C] dlib MMOD CNN (%ux%u -> %ux%u) ---\n",
                src_w, src_h, dst_w, dst_h);
    mmod_net_type net;
    try {
        dlib::deserialize(cnn_path) >> net;
    } catch (const std::exception &e) {
        std::printf("  Failed to load MMOD CNN model '%s': %s\n", cnn_path.c_str(), e.what());
        return;
    }

    dlib::matrix<dlib::rgb_pixel> img;
    cpuDownscaleBGRAtoRGB(src_bgra, src_w, src_h, img, dst_w, dst_h);
    (void)net(img); // warm-up

    const int n = 10;
    std::vector<uint64_t> lat_us;
    lat_us.reserve(n);
    int detected = 0;

    const double rss0 = processRssMB();
    const uint64_t cpu0 = processCpuTimeUs();
    const uint64_t wall0 = monotonicNowNs();

    for (int i = 0; i < n; ++i) {
        const uint64_t t0 = monotonicNowNs();
        cpuDownscaleBGRAtoRGB(src_bgra, src_w, src_h, img, dst_w, dst_h);
        auto dets = net(img);
        lat_us.push_back((monotonicNowNs() - t0) / 1000ULL);
        if (!dets.empty()) ++detected;
    }

    const uint64_t cpu_used = processCpuTimeUs() - cpu0;
    const double wall_us = static_cast<double>(monotonicNowNs() - wall0) * 1e-3;
    const double cpu_pct = (wall_us > 0.0) ? (static_cast<double>(cpu_used) / wall_us * 100.0) : 0.0;
    const double rss1 = processRssMB();

    std::printf("  [Peak Throughput, %d frames]\n", n);
    std::printf("    Peak FPS         : %.2f FPS\n",
                static_cast<double>(n) / std::max(1e-6, wall_us * 1e-6));
    std::printf("    CPU Core Usage   : %.2f%% (multi-thread OpenBLAS)\n", cpu_pct);
    std::printf("    CNN+Downscale    : p50=%.2f ms  p95=%.2f ms\n",
                percentile(lat_us, 0.50) / 1000.0, percentile(lat_us, 0.95) / 1000.0);
    std::printf("    Face Detected    : %d / %d (%.1f%%)\n",
                detected, n, 100.0 * detected / n);
    std::printf("    RSS (MB)         : %.2f (delta %+.2f)\n", rss1, rss1 - rss0);
}

} // namespace

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc < 2) {
            std::fprintf(stderr, "Usage: %s <portrait.png> [hog.dat] [cnn.dat]\n", argv[0]);
            return EXIT_FAILURE;
        }
        NSString *imagePath = [NSString stringWithUTF8String:argv[1]];
        const std::string default_res =
            std::string(std::getenv("HOME") ? std::getenv("HOME") : "") +
            "/Library/Application Support/obs-studio/plugins/obs-face-tracker.plugin/Contents/Resources";
        const std::string hog_path = (argc > 2) ? argv[2] : (default_res + "/dlib_hog_model/frontal_face_detector.dat");
        const std::string cnn_path = (argc > 3) ? argv[3] : (default_res + "/dlib_cnn_model/mmod_human_face_detector.dat");

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "No Metal device available.\n");
            return EXIT_FAILURE;
        }

        std::printf("==================================================================\n");
        std::printf("  Apple M4 Head-to-Head Benchmark\n");
        std::printf("  Device: %s | Unified Memory: %s\n",
                    device.name.UTF8String, device.hasUnifiedMemory ? "YES" : "NO");
        std::printf("  Image : %s\n", imagePath.UTF8String);
        std::printf("  Note  : CPU Core Usage %% = (user+sys CPU time) / wall time * 100%%\n");
        std::printf("          (100%% = 1 full core; >100%% = multi-core)\n");
        std::printf("==================================================================\n");

        const auto bgra1080 = loadPortraitBGRA(imagePath, 1920, 1080);
        const auto bgra4k   = loadPortraitBGRA(imagePath, 3840, 2160);

        runOursScenario(device, bgra1080, 1920, 1080, 320, 300);
        runOursScenario(device, bgra4k,   3840, 2160, 320, 300);

        runDlibHogScenario(bgra1080, 1920, 1080, 320, 180, hog_path);
        runDlibHybridScenario(bgra1080, 1920, 1080, 960, 540, hog_path);
        runDlibCnnScenario(bgra1080, 1920, 1080, 320, 180, cnn_path);

        return EXIT_SUCCESS;
    }
}
