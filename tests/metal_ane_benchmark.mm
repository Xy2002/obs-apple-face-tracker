#import "lock_free_state.hpp"
#import "metal_iosurface_pool.hpp"
#import "vision_engine.hpp"

#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#import <mach/mach.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

namespace {

inline uint64_t monotonicNowNs() noexcept {
    using namespace std::chrono;
    return static_cast<uint64_t>(
        duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

double processRssMB() {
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

// Generates a BGRA MTLTexture containing a procedural test frame (with optional portrait image path).
id<MTLTexture> createTestTexture(id<MTLDevice> device, uint32_t w, uint32_t h, NSString *imagePath) {
    std::vector<uint8_t> pixels(static_cast<size_t>(w) * h * 4, 0);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        pixels.data(), w, h, 8, static_cast<size_t>(w) * 4, cs,
        static_cast<uint32_t>(kCGImageAlphaPremultipliedFirst) | static_cast<uint32_t>(kCGBitmapByteOrder32Little));
    CGColorSpaceRelease(cs);

    // Subtle studio gradient background
    CGContextSetRGBFillColor(ctx, 0.14, 0.16, 0.22, 1.0);
    CGContextFillRect(ctx, CGRectMake(0, 0, w, h));

    bool drewImage = false;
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
                drewImage = true;
            }
            CFRelease(src);
        }
    }

    if (!drewImage) {
        // Draw stylized high-contrast studio portrait silhouette (eyes, brows, nose, mouth, shoulders).
        const CGFloat cx = w * 0.5;
        const CGFloat cy = h * 0.54;
        const CGFloat fh = h * 0.34;
        const CGFloat fw = fh * 0.72;

        // Shoulders
        CGContextSetRGBFillColor(ctx, 0.22, 0.25, 0.32, 1.0);
        CGContextFillEllipseInRect(ctx, CGRectMake(cx - fw * 1.4, -fh * 0.35, fw * 2.8, fh * 1.25));
        // Hair
        CGContextSetRGBFillColor(ctx, 0.12, 0.09, 0.07, 1.0);
        CGContextFillEllipseInRect(ctx, CGRectMake(cx - fw * 0.56, cy - fh * 0.44, fw * 1.12, fh * 1.08));
        // Skin face oval
        CGContextSetRGBFillColor(ctx, 0.89, 0.73, 0.62, 1.0);
        CGContextFillEllipseInRect(ctx, CGRectMake(cx - fw * 0.48, cy - fh * 0.50, fw * 0.96, fh));
        // Eyes
        CGContextSetRGBFillColor(ctx, 0.97, 0.97, 0.97, 1.0);
        CGContextFillEllipseInRect(ctx, CGRectMake(cx - fw * 0.26, cy + fh * 0.04, fw * 0.18, fh * 0.07));
        CGContextFillEllipseInRect(ctx, CGRectMake(cx + fw * 0.08, cy + fh * 0.04, fw * 0.18, fh * 0.07));
        CGContextSetRGBFillColor(ctx, 0.10, 0.08, 0.07, 1.0);
        CGContextFillEllipseInRect(ctx, CGRectMake(cx - fw * 0.20, cy + fh * 0.045, fw * 0.07, fh * 0.06));
        CGContextFillEllipseInRect(ctx, CGRectMake(cx + fw * 0.14, cy + fh * 0.045, fw * 0.07, fh * 0.06));
        // Eyebrows
        CGContextFillRect(ctx, CGRectMake(cx - fw * 0.27, cy + fh * 0.14, fw * 0.20, fh * 0.025));
        CGContextFillRect(ctx, CGRectMake(cx + fw * 0.07, cy + fh * 0.14, fw * 0.20, fh * 0.025));
        // Nose shadow
        CGContextSetRGBFillColor(ctx, 0.72, 0.54, 0.44, 1.0);
        CGContextFillRect(ctx, CGRectMake(cx - fw * 0.04, cy - fh * 0.13, fw * 0.08, fh * 0.14));
        // Mouth
        CGContextSetRGBFillColor(ctx, 0.65, 0.30, 0.28, 1.0);
        CGContextFillEllipseInRect(ctx, CGRectMake(cx - fw * 0.15, cy - fh * 0.28, fw * 0.30, fh * 0.06));
    }

    CGContextRelease(ctx);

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
             withBytes:pixels.data()
           bytesPerRow:static_cast<NSUInteger>(w) * 4];
    return tex;
}

bool runBenchPass(id<MTLDevice> device, uint32_t src_w, uint32_t src_h,
                  uint32_t max_edge, int iterations, NSString *imagePath) {
    id<MTLTexture> srcTex = createTestTexture(device, src_w, src_h, imagePath);
    if (!srcTex) {
        std::fprintf(stderr, "Failed to create %ux%u source texture\n", src_w, src_h);
        return false;
    }

    aft::MetalIOSurfacePool pool;
    if (!pool.initialize(device, src_w, src_h, max_edge)) {
        std::fprintf(stderr, "Failed to initialize MetalIOSurfacePool\n");
        return false;
    }

    // Verify true zero-copy IOSurface backing across all ring slots.
    bool zero_copy_ok = true;
    for (int i = 0; i < aft::MetalIOSurfacePool::kPoolSize; ++i) {
        IOSurfaceRef surf = pool.slotIOSurface(i);
        CVPixelBufferRef pb = pool.slotPixelBuffer(i);
        if (!surf || !pb || CVPixelBufferGetIOSurface(pb) != surf) {
            zero_copy_ok = false;
        }
    }
    std::printf("\n=== Benchmark %ux%u -> %ux%u (max_edge=%u, %d frames) ===\n",
                src_w, src_h, pool.width(), pool.height(), max_edge, iterations);
    std::printf("zero_copy_iosurface: %s\n", zero_copy_ok ? "PASS" : "FAIL");
    if (!zero_copy_ok) return false;

    aft::SeqLock<aft::FaceDetectionSnapshot> snapshot;
    aft::VisionEngine vision(pool, snapshot);

    std::mutex mu;
    std::vector<uint64_t> gpu_us_samples;
    std::vector<uint64_t> vision_us_samples;
    gpu_us_samples.reserve(iterations);
    vision_us_samples.reserve(iterations);
    std::atomic<int> faces_detected_frames{0};
    aft::FaceDetection last_face{};

    vision.setCompletionHook([&](const aft::FaceDetectionSnapshot &s) {
        std::lock_guard<std::mutex> lock(mu);
        gpu_us_samples.push_back(s.gpu_downscale_us);
        vision_us_samples.push_back(s.vision_us);
        if (s.has_face) {
            faces_detected_frames.fetch_add(1, std::memory_order_relaxed);
            last_face = s.locked_face;
        }
    });

    // Warm-up ANE compilation/caching (5 frames), waiting for each completion.
    for (int i = 0; i < 5; ++i) {
        const uint64_t target_done = vision.completedFrames() + 1;
        while (!pool.submitDownscale(srcTex, monotonicNowNs(), [&](int slot, uint64_t gpu_us, uint64_t cap) {
            vision.enqueueSlot(slot, gpu_us, cap, 30.0f);
        })) {
            std::this_thread::yield();
        }
        pool.waitUntilIdle();
        vision.waitForIdle();
        while (vision.completedFrames() < target_done) {
            std::this_thread::yield();
        }
    }

    // Mode 1: 30Hz Paced (90 frames, realistic OBS active tracking load).
    {
        std::lock_guard<std::mutex> lock(mu);
        gpu_us_samples.clear();
        vision_us_samples.clear();
        faces_detected_frames.store(0);
    }
    const uint64_t dropped_gpu_start_paced = pool.droppedGpuFrames();
    const uint64_t dropped_ane_start_paced = vision.droppedAneFrames();
    const int paced_frames = 90;
    const auto paced_interval = std::chrono::microseconds(33333);
    auto next_tick = std::chrono::steady_clock::now();

    for (int i = 0; i < paced_frames; ++i) {
        const uint64_t cap_ns = monotonicNowNs();
        pool.submitDownscale(srcTex, cap_ns, [&](int slot, uint64_t gpu_us, uint64_t cap) {
            vision.enqueueSlot(slot, gpu_us, cap, 30.0f);
        });
        next_tick += paced_interval;
        std::this_thread::sleep_until(next_tick);
    }
    pool.waitUntilIdle();
    vision.waitForIdle();

    {
        std::lock_guard<std::mutex> lock(mu);
        const uint64_t gpu_p50 = percentile(gpu_us_samples, 0.50);
        const uint64_t gpu_p95 = percentile(gpu_us_samples, 0.95);
        const uint64_t gpu_p99 = percentile(gpu_us_samples, 0.99);
        const uint64_t vis_p50 = percentile(vision_us_samples, 0.50);
        const uint64_t vis_p95 = percentile(vision_us_samples, 0.95);
        const uint64_t vis_p99 = percentile(vision_us_samples, 0.99);
        std::printf("[30Hz Paced, %d frames]\n", paced_frames);
        std::printf("  Completed ANE frames : %zu / %d (dropped ANE: %llu, dropped GPU: %llu)\n",
                    vision_us_samples.size(), paced_frames,
                    static_cast<unsigned long long>(vision.droppedAneFrames() - dropped_ane_start_paced),
                    static_cast<unsigned long long>(pool.droppedGpuFrames() - dropped_gpu_start_paced));
        std::printf("  GPU Downscale (us)   : p50=%llu  p95=%llu  p99=%llu\n",
                    static_cast<unsigned long long>(gpu_p50),
                    static_cast<unsigned long long>(gpu_p95),
                    static_cast<unsigned long long>(gpu_p99));
        std::printf("  ANE Vision (ms)      : p50=%.2f  p95=%.2f  p99=%.2f\n",
                    vis_p50 / 1000.0, vis_p95 / 1000.0, vis_p99 / 1000.0);
        std::printf("  Face Detections      : %d / %zu frames",
                    faces_detected_frames.load(), vision_us_samples.size());
        if (faces_detected_frames.load() > 0) {
            std::printf(" (rect: x=%.3f y=%.3f w=%.3f h=%.3f conf=%.2f)",
                        last_face.rect.x, last_face.rect.y,
                        last_face.rect.w, last_face.rect.h,
                        last_face.confidence);
        }
        std::printf("\n");
    }

    // Mode 2: Peak Throughput (300 frames, paced strictly to slot completion to measure ceiling FPS).
    {
        std::lock_guard<std::mutex> lock(mu);
        gpu_us_samples.clear();
        vision_us_samples.clear();
        faces_detected_frames.store(0);
    }
    const uint64_t dropped_ane_start_peak = vision.droppedAneFrames();
    const double rss_before = processRssMB();
    const uint64_t wall_t0 = monotonicNowNs();
    const uint64_t completed_before = vision.completedFrames();

    for (int i = 0; i < iterations; ++i) {
        const uint64_t target_done = completed_before + static_cast<uint64_t>(i + 1);
        const uint64_t cap_ns = monotonicNowNs();
        while (!pool.submitDownscale(srcTex, cap_ns, [&](int slot, uint64_t gpu_us, uint64_t cap) {
            vision.enqueueSlot(slot, gpu_us, cap, 60.0f);
        })) {
            std::this_thread::yield();
        }
        // Keep pipeline full without overflowing Latest-Frame-Wins mailbox.
        while (vision.completedFrames() + 1 < target_done) {
            std::this_thread::yield();
        }
    }

    pool.waitUntilIdle();
    vision.waitForIdle();
    const double wall_sec = static_cast<double>(monotonicNowNs() - wall_t0) * 1e-9;
    const double rss_after = processRssMB();

    std::lock_guard<std::mutex> lock(mu);
    const uint64_t gpu_p50 = percentile(gpu_us_samples, 0.50);
    const uint64_t gpu_p95 = percentile(gpu_us_samples, 0.95);
    const uint64_t gpu_p99 = percentile(gpu_us_samples, 0.99);
    const uint64_t vis_p50 = percentile(vision_us_samples, 0.50);
    const uint64_t vis_p95 = percentile(vision_us_samples, 0.95);
    const uint64_t vis_p99 = percentile(vision_us_samples, 0.99);

    std::printf("[Peak Throughput, %d frames]\n", iterations);
    std::printf("  Completed ANE frames : %zu / %d (dropped ANE: %llu)\n",
                vision_us_samples.size(), iterations,
                static_cast<unsigned long long>(vision.droppedAneFrames() - dropped_ane_start_peak));
    std::printf("  GPU Downscale (us)   : p50=%llu  p95=%llu  p99=%llu\n",
                static_cast<unsigned long long>(gpu_p50),
                static_cast<unsigned long long>(gpu_p95),
                static_cast<unsigned long long>(gpu_p99));
    std::printf("  ANE Vision (ms)      : p50=%.2f  p95=%.2f  p99=%.2f\n",
                vis_p50 / 1000.0, vis_p95 / 1000.0, vis_p99 / 1000.0);
    std::printf("  Pipeline Throughput  : %.1f FPS (wall=%.2fs)\n",
                static_cast<double>(vision_us_samples.size()) / std::max(1e-6, wall_sec), wall_sec);
    std::printf("  RSS Memory (MB)      : before=%.2f  after=%.2f  delta=%+.2f\n",
                rss_before, rss_after, rss_after - rss_before);
    std::printf("  Face Detections      : %d / %zu frames\n",
                faces_detected_frames.load(), vision_us_samples.size());
    return true;
}

} // namespace

int main(int argc, char **argv) {
    @autoreleasepool {
        NSString *imagePath = (argc > 1) ? [NSString stringWithUTF8String:argv[1]] : nil;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "No Metal device available.\n");
            return EXIT_FAILURE;
        }
        std::printf("Device: %s | Unified Memory: %s\n",
                    device.name.UTF8String, device.hasUnifiedMemory ? "YES" : "NO");

        const bool ok1080 = runBenchPass(device, 1920, 1080, 320, 300, imagePath);
        const bool ok4k   = runBenchPass(device, 3840, 2160, 320, 300, imagePath);
        return (ok1080 && ok4k) ? EXIT_SUCCESS : EXIT_FAILURE;
    }
}
