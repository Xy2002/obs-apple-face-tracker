#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>

#ifdef __OBJC__
#import <CoreVideo/CoreVideo.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#else
typedef struct __IOSurface *IOSurfaceRef;
typedef struct __CVBuffer *CVPixelBufferRef;
#endif

namespace aft {

// Triple-buffered zero-copy Unified Memory pool bridging:
//   OBS MTLTexture -> Metal Compute box4 downscale -> IOSurface -> CVPixelBuffer -> Apple Vision (ANE)
// Zero CPU memcpy, zero waitUntilCompleted(), zero per-frame allocations.
class MetalIOSurfacePool {
public:
    static constexpr int kPoolSize = 3;

    enum class SlotState : uint32_t {
        Free = 0,
        GpuWriting = 1,
        AnePending = 2,
        AneReading = 3,
    };

    struct Slot {
        IOSurfaceRef io_surface = nullptr;
        CVPixelBufferRef pixel_buffer = nullptr;
#ifdef __OBJC__
        __strong id<MTLTexture> mtl_texture = nil;
#else
        void *mtl_texture = nullptr;
#endif
        std::atomic<SlotState> state{SlotState::Free};
        uint64_t capture_ns = 0;
        uint64_t gpu_downscale_us = 0;
        uint64_t generation = 0;
    };

    using SlotReadyCallback = std::function<void(int slot_index, uint64_t gpu_downscale_us, uint64_t capture_ns)>;

    MetalIOSurfacePool();
    ~MetalIOSurfacePool();

    MetalIOSurfacePool(const MetalIOSurfacePool &) = delete;
    MetalIOSurfacePool &operator=(const MetalIOSurfacePool &) = delete;

#ifdef __OBJC__
    // Initializes the pool using the shared OBS MTLDevice (or system default for tests).
    bool initialize(id<MTLDevice> device, uint32_t src_w, uint32_t src_h, uint32_t max_long_edge);

    // Reconfigures dimensions when source size or max_long_edge changes.
    // Returns false if re-allocation fails.
    bool reconfigureIfNeeded(uint32_t src_w, uint32_t src_h, uint32_t max_long_edge);

    // Asynchronously downscales src_tex into a free IOSurface slot on a dedicated MTLCommandQueue.
    // Never blocks the caller. If no slot is free, drops the frame immediately (Latest-Frame-Wins).
    bool submitDownscale(id<MTLTexture> src_tex, uint64_t capture_ns, SlotReadyCallback on_ready);

    id<MTLDevice> device() const noexcept;
    id<MTLCommandQueue> commandQueue() const noexcept;
#endif

    // Transitions a slot from AnePending -> AneReading (for Vision worker).
    bool tryBeginRead(int slot_index, uint64_t &out_capture_ns, uint64_t &out_gpu_us, CVPixelBufferRef &out_pb) noexcept;

    // Transitions a slot back to Free after Vision finishes or when superseded.
    void releaseSlot(int slot_index) noexcept;

    // Direct slot accessor for verification/benchmarking.
    IOSurfaceRef slotIOSurface(int slot_index) const noexcept;
    CVPixelBufferRef slotPixelBuffer(int slot_index) const noexcept;

    uint32_t width() const noexcept;
    uint32_t height() const noexcept;
    uint64_t droppedGpuFrames() const noexcept;
    uint64_t generation() const noexcept;

    // Waits until all in-flight GPU command buffers complete and all slots are Free.
    void waitUntilIdle() noexcept;

    static void computeDownscaleSize(uint32_t src_w, uint32_t src_h, uint32_t max_long_edge,
                                     uint32_t &out_w, uint32_t &out_h) noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace aft
