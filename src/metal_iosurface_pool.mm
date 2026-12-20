#import "metal_iosurface_pool.hpp"

#import <Foundation/Foundation.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <thread>

namespace aft {

namespace {

NSString *const kDownscaleKernelMSL = @R"MSL(
#include <metal_stdlib>
using namespace metal;

constexpr sampler kLinearClamp(coord::normalized,
                               address::clamp_to_edge,
                               filter::linear);

// 4-tap bilinear box filter downscale directly into IOSurface-backed BGRA8Unorm.
// Eliminates high-frequency aliasing at 4K->320p and 1080p->320p ratios while
// staying well under ~80us on Apple M-series GPUs.
kernel void downscale_bgra_box4(
    texture2d<float, access::sample> src_tex [[texture(0)]],
    texture2d<float, access::write>  dst_tex [[texture(1)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint dst_w = dst_tex.get_width();
    const uint dst_h = dst_tex.get_height();
    if (gid.x >= dst_w || gid.y >= dst_h) {
        return;
    }

    const float2 inv_dst = float2(1.0f / float(dst_w), 1.0f / float(dst_h));
    const float2 center = (float2(gid) + 0.5f) * inv_dst;
    const float2 off = inv_dst * 0.25f;

    float4 c = src_tex.sample(kLinearClamp, center + float2(-off.x, -off.y))
             + src_tex.sample(kLinearClamp, center + float2( off.x, -off.y))
             + src_tex.sample(kLinearClamp, center + float2(-off.x,  off.y))
             + src_tex.sample(kLinearClamp, center + float2( off.x,  off.y));
    c *= 0.25f;
    c.a = 1.0f;

    dst_tex.write(c, gid);
}
)MSL";

inline size_t alignUp(size_t value, size_t alignment) noexcept {
    return (value + alignment - 1) & ~(alignment - 1);
}

} // namespace

struct MetalIOSurfacePool::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> pipeline = nil;

    std::array<Slot, kPoolSize> slots{};
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t max_long_edge = 320;
    std::atomic<uint64_t> generation{1};
    std::atomic<uint64_t> dropped_gpu_frames{0};
    std::atomic<int32_t> inflight_gpu{0};
    std::atomic<int32_t> rr_cursor{0};

    bool buildPipeline() {
        if (!device) {
            return false;
        }
        NSError *error = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.mathMode = MTLMathModeFast;
        id<MTLLibrary> lib = [device newLibraryWithSource:kDownscaleKernelMSL options:opts error:&error];
        if (!lib) {
            NSLog(@"[obs-apple-face-tracker] Metal shader compile failed: %@", error);
            return false;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"downscale_bgra_box4"];
        if (!fn) {
            NSLog(@"[obs-apple-face-tracker] Missing Metal kernel downscale_bgra_box4");
            return false;
        }
        pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
        if (!pipeline) {
            NSLog(@"[obs-apple-face-tracker] Metal pipeline creation failed: %@", error);
            return false;
        }
        if (!queue) {
            queue = [device newCommandQueue];
            if (queue) {
                queue.label = @"com.obs.apple-face-tracker.downscale";
            }
        }
        return queue != nil;
    }

    void destroySlots() {
        for (auto &slot : slots) {
            slot.mtl_texture = nil;
            if (slot.pixel_buffer) {
                CVPixelBufferRelease(slot.pixel_buffer);
                slot.pixel_buffer = nullptr;
            }
            if (slot.io_surface) {
                CFRelease(slot.io_surface);
                slot.io_surface = nullptr;
            }
            slot.state.store(SlotState::Free, std::memory_order_release);
            slot.capture_ns = 0;
            slot.gpu_downscale_us = 0;
        }
        width = 0;
        height = 0;
    }

    bool allocateSlots(uint32_t w, uint32_t h) {
        destroySlots();
        const uint64_t gen = generation.fetch_add(1, std::memory_order_acq_rel) + 1;

        const size_t bytes_per_elem = 4;
        const size_t bytes_per_row = alignUp(static_cast<size_t>(w) * bytes_per_elem, 64);
        const size_t alloc_size = bytes_per_row * static_cast<size_t>(h);

        NSDictionary *surfProps = @{
            (__bridge NSString *)kIOSurfaceWidth : @(w),
            (__bridge NSString *)kIOSurfaceHeight : @(h),
            (__bridge NSString *)kIOSurfaceBytesPerElement : @(bytes_per_elem),
            (__bridge NSString *)kIOSurfaceBytesPerRow : @(bytes_per_row),
            (__bridge NSString *)kIOSurfaceAllocSize : @(alloc_size),
            (__bridge NSString *)kIOSurfacePixelFormat : @(kCVPixelFormatType_32BGRA),
        };

        NSDictionary *pbAttrs = @{
            (__bridge NSString *)kCVPixelBufferIOSurfacePropertiesKey : @{},
            (__bridge NSString *)kCVPixelBufferMetalCompatibilityKey : @YES,
        };

        MTLTextureDescriptor *texDesc = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                         width:w
                                        height:h
                                     mipmapped:NO];
        texDesc.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
        texDesc.storageMode = MTLStorageModeShared;

        for (int i = 0; i < kPoolSize; ++i) {
            IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)surfProps);
            if (!surf) {
                destroySlots();
                return false;
            }

            CVPixelBufferRef pb = nullptr;
            const CVReturn cvErr = CVPixelBufferCreateWithIOSurface(
                kCFAllocatorDefault, surf, (__bridge CFDictionaryRef)pbAttrs, &pb);
            if (cvErr != kCVReturnSuccess || !pb) {
                CFRelease(surf);
                destroySlots();
                return false;
            }

            id<MTLTexture> tex = [device newTextureWithDescriptor:texDesc iosurface:surf plane:0];
            if (!tex) {
                CVPixelBufferRelease(pb);
                CFRelease(surf);
                destroySlots();
                return false;
            }
            tex.label = [NSString stringWithFormat:@"aft.iosurface.%d", i];

            slots[i].io_surface = surf;
            slots[i].pixel_buffer = pb;
            slots[i].mtl_texture = tex;
            slots[i].state.store(SlotState::Free, std::memory_order_release);
            slots[i].capture_ns = 0;
            slots[i].gpu_downscale_us = 0;
            slots[i].generation = gen;
        }

        width = w;
        height = h;
        return true;
    }

    int acquireFreeSlot() noexcept {
        const int start = rr_cursor.fetch_add(1, std::memory_order_relaxed);
        for (int i = 0; i < kPoolSize; ++i) {
            const int idx = (start + i) % kPoolSize;
            SlotState expected = SlotState::Free;
            if (slots[idx].state.compare_exchange_strong(
                    expected, SlotState::GpuWriting,
                    std::memory_order_acq_rel, std::memory_order_relaxed)) {
                return idx;
            }
        }
        return -1;
    }
};

MetalIOSurfacePool::MetalIOSurfacePool() : impl_(std::make_unique<Impl>()) {}

MetalIOSurfacePool::~MetalIOSurfacePool() {
    waitUntilIdle();
    impl_->destroySlots();
}

void MetalIOSurfacePool::computeDownscaleSize(
    uint32_t src_w, uint32_t src_h, uint32_t max_long_edge,
    uint32_t &out_w, uint32_t &out_h) noexcept {
    if (src_w == 0 || src_h == 0) {
        out_w = 0;
        out_h = 0;
        return;
    }
    const uint32_t clamped_edge = std::clamp(max_long_edge, 160u, 1280u);
    const uint32_t long_edge = std::max(src_w, src_h);
    const float scale = (long_edge > clamped_edge)
                            ? (static_cast<float>(clamped_edge) / static_cast<float>(long_edge))
                            : 1.0f;
    uint32_t w = static_cast<uint32_t>(std::lround(static_cast<float>(src_w) * scale));
    uint32_t h = static_cast<uint32_t>(std::lround(static_cast<float>(src_h) * scale));
    // Round to even dimensions >= 64 for optimal ANE/VideoToolbox alignment.
    w = std::max(64u, (w + 1u) & ~1u);
    h = std::max(64u, (h + 1u) & ~1u);
    out_w = w;
    out_h = h;
}

bool MetalIOSurfacePool::initialize(
    id<MTLDevice> device, uint32_t src_w, uint32_t src_h, uint32_t max_long_edge) {
    if (!device) {
        device = MTLCreateSystemDefaultDevice();
    }
    if (!device) {
        return false;
    }

    impl_->device = device;
    impl_->max_long_edge = max_long_edge;

    if (!impl_->pipeline && !impl_->buildPipeline()) {
        return false;
    }

    uint32_t dw = 0;
    uint32_t dh = 0;
    computeDownscaleSize(src_w, src_h, max_long_edge, dw, dh);
    if (dw == 0 || dh == 0) {
        return false;
    }

    return impl_->allocateSlots(dw, dh);
}

bool MetalIOSurfacePool::reconfigureIfNeeded(
    uint32_t src_w, uint32_t src_h, uint32_t max_long_edge) {
    if (!impl_->device || !impl_->pipeline) {
        return false;
    }
    uint32_t dw = 0;
    uint32_t dh = 0;
    computeDownscaleSize(src_w, src_h, max_long_edge, dw, dh);
    if (dw == 0 || dh == 0) {
        return false;
    }
    if (dw == impl_->width && dh == impl_->height) {
        return true;
    }

    waitUntilIdle();
    impl_->max_long_edge = max_long_edge;
    return impl_->allocateSlots(dw, dh);
}

bool MetalIOSurfacePool::submitDownscale(
    id<MTLTexture> src_tex, uint64_t capture_ns, SlotReadyCallback on_ready) {
    if (!src_tex || !impl_->pipeline || !impl_->queue || impl_->width == 0 || impl_->height == 0) {
        return false;
    }

    const int slot_idx = impl_->acquireFreeSlot();
    if (slot_idx < 0) {
        impl_->dropped_gpu_frames.fetch_add(1, std::memory_order_relaxed);
        return false;
    }

    Slot &slot = impl_->slots[slot_idx];
    const uint64_t slot_gen = slot.generation;
    id<MTLTexture> dst_tex = slot.mtl_texture;
    slot.capture_ns = capture_ns;
    slot.gpu_downscale_us = 0;

    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
        if (!cmd) {
            slot.state.store(SlotState::Free, std::memory_order_release);
            return false;
        }
        cmd.label = @"aft.downscale";

        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) {
            slot.state.store(SlotState::Free, std::memory_order_release);
            return false;
        }

        [enc setComputePipelineState:impl_->pipeline];
        [enc setTexture:src_tex atIndex:0];
        [enc setTexture:dst_tex atIndex:1];

        const NSUInteger tw = impl_->pipeline.threadExecutionWidth;
        const NSUInteger th = std::max<NSUInteger>(1, impl_->pipeline.maxTotalThreadsPerThreadgroup / tw);
        const MTLSize tgSize = MTLSizeMake(tw, th, 1);
        const MTLSize gridSize = MTLSizeMake(impl_->width, impl_->height, 1);

        [enc dispatchThreads:gridSize threadsPerThreadgroup:tgSize];
        [enc endEncoding];

        impl_->inflight_gpu.fetch_add(1, std::memory_order_acq_rel);
        Impl *raw_impl = impl_.get();
        SlotReadyCallback callback = std::move(on_ready);

        [cmd addCompletedHandler:^(id<MTLCommandBuffer> completed) {
            @autoreleasepool {
                uint64_t gpu_us = 0;
                const bool ok = (completed.status == MTLCommandBufferStatusCompleted);
                if (ok && completed.GPUEndTime >= completed.GPUStartTime && completed.GPUStartTime > 0.0) {
                    gpu_us = static_cast<uint64_t>((completed.GPUEndTime - completed.GPUStartTime) * 1e6);
                }

                Slot &s = raw_impl->slots[slot_idx];
                if (ok && s.generation == slot_gen) {
                    s.gpu_downscale_us = gpu_us;
                    s.state.store(SlotState::AnePending, std::memory_order_release);
                    if (callback) {
                        callback(slot_idx, gpu_us, capture_ns);
                    }
                    raw_impl->inflight_gpu.fetch_sub(1, std::memory_order_acq_rel);
                } else {
                    s.state.store(SlotState::Free, std::memory_order_release);
                    raw_impl->inflight_gpu.fetch_sub(1, std::memory_order_acq_rel);
                }
            }
        }];

        [cmd commit];
    }

    return true;
}

bool MetalIOSurfacePool::tryBeginRead(
    int slot_index, uint64_t &out_capture_ns, uint64_t &out_gpu_us, CVPixelBufferRef &out_pb) noexcept {
    if (slot_index < 0 || slot_index >= kPoolSize) {
        return false;
    }
    Slot &slot = impl_->slots[slot_index];
    SlotState expected = SlotState::AnePending;
    if (!slot.state.compare_exchange_strong(
            expected, SlotState::AneReading,
            std::memory_order_acq_rel, std::memory_order_relaxed)) {
        return false;
    }
    out_capture_ns = slot.capture_ns;
    out_gpu_us = slot.gpu_downscale_us;
    out_pb = slot.pixel_buffer;
    return out_pb != nullptr;
}

void MetalIOSurfacePool::releaseSlot(int slot_index) noexcept {
    if (slot_index < 0 || slot_index >= kPoolSize) {
        return;
    }
    impl_->slots[slot_index].state.store(SlotState::Free, std::memory_order_release);
}

IOSurfaceRef MetalIOSurfacePool::slotIOSurface(int slot_index) const noexcept {
    if (slot_index < 0 || slot_index >= kPoolSize) {
        return nullptr;
    }
    return impl_->slots[slot_index].io_surface;
}

CVPixelBufferRef MetalIOSurfacePool::slotPixelBuffer(int slot_index) const noexcept {
    if (slot_index < 0 || slot_index >= kPoolSize) {
        return nullptr;
    }
    return impl_->slots[slot_index].pixel_buffer;
}

id<MTLDevice> MetalIOSurfacePool::device() const noexcept { return impl_->device; }
id<MTLCommandQueue> MetalIOSurfacePool::commandQueue() const noexcept { return impl_->queue; }
uint32_t MetalIOSurfacePool::width() const noexcept { return impl_->width; }
uint32_t MetalIOSurfacePool::height() const noexcept { return impl_->height; }
uint64_t MetalIOSurfacePool::droppedGpuFrames() const noexcept {
    return impl_->dropped_gpu_frames.load(std::memory_order_relaxed);
}
uint64_t MetalIOSurfacePool::generation() const noexcept {
    return impl_->generation.load(std::memory_order_acquire);
}

void MetalIOSurfacePool::waitUntilIdle() noexcept {
    while (impl_->inflight_gpu.load(std::memory_order_acquire) > 0) {
        std::this_thread::yield();
    }
}

} // namespace aft
