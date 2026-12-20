#import "vision_engine.hpp"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <Vision/Vision.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <vector>

namespace aft {

namespace {

inline uint64_t monotonicNowUs() noexcept {
    using namespace std::chrono;
    return static_cast<uint64_t>(
        duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count());
}

} // namespace

struct VisionEngine::Impl {
    MetalIOSurfacePool &pool;
    SeqLock<FaceDetectionSnapshot> &snapshot_out;
    dispatch_queue_t queue = nil;
    VNDetectFaceRectanglesRequest *request = nil;

    SpeakerSelector selector{};
    std::mutex config_mutex{};
    std::atomic<bool> reset_requested{false};

    // Latest-Frame-Wins single-slot mailbox.
    std::atomic<int> pending_slot{-1};
    std::atomic<bool> worker_scheduled{false};
    std::atomic<float> latest_effective_hz{0.0f};
    std::atomic<uint64_t> dropped_ane_frames{0};
    std::atomic<uint64_t> completed_frames{0};
    std::atomic<uint64_t> frame_seq{0};
    std::atomic<bool> shutting_down{false};

    std::mutex hook_mutex{};
    CompletionHook completion_hook{};

    Impl(MetalIOSurfacePool &p, SeqLock<FaceDetectionSnapshot> &s)
        : pool(p), snapshot_out(s) {
        dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
        queue = dispatch_queue_create("com.obs.apple-face-tracker.ane", attr);

        request = [[VNDetectFaceRectanglesRequest alloc] init];
        request.revision = VNDetectFaceRectanglesRequestRevision3;
        // Explicitly pin VNComputeStageMain to Apple Neural Engine (ANE) when available.
        NSError *devErr = nil;
        NSDictionary<VNComputeStage, NSArray<id<MLComputeDeviceProtocol>> *> *supported =
            [request supportedComputeStageDevicesAndReturnError:&devErr];
        NSArray<id<MLComputeDeviceProtocol>> *mainDevices = supported[VNComputeStageMain];
        id<MLComputeDeviceProtocol> chosen = nil;
        for (id<MLComputeDeviceProtocol> dev in mainDevices) {
            if ([dev isKindOfClass:[MLNeuralEngineComputeDevice class]]) {
                chosen = dev;
                break;
            }
        }
        if (!chosen) {
            for (id<MLComputeDeviceProtocol> dev in mainDevices) {
                if ([dev isKindOfClass:[MLGPUComputeDevice class]]) {
                    chosen = dev;
                    break;
                }
            }
        }
        if (chosen) {
            [request setComputeDevice:chosen forComputeStage:VNComputeStageMain];
        }
    }

    void processNext() {
        while (!shutting_down.load(std::memory_order_acquire)) {
            const int slot_idx = pending_slot.exchange(-1, std::memory_order_acq_rel);
            if (slot_idx < 0) {
                worker_scheduled.store(false, std::memory_order_release);
                // Re-check to avoid missed wakeup race between exchange and store.
                if (pending_slot.load(std::memory_order_acquire) >= 0) {
                    bool expected = false;
                    if (worker_scheduled.compare_exchange_strong(
                            expected, true, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                        continue;
                    }
                }
                return;
            }

            uint64_t capture_ns = 0;
            uint64_t gpu_us = 0;
            CVPixelBufferRef pb = nullptr;
            if (!pool.tryBeginRead(slot_idx, capture_ns, gpu_us, pb)) {
                pool.releaseSlot(slot_idx);
                continue;
            }

            @autoreleasepool {
                const uint64_t t0 = monotonicNowUs();
                VNImageRequestHandler *handler = [[VNImageRequestHandler alloc]
                    initWithCVPixelBuffer:pb
                              orientation:kCGImagePropertyOrientationUp
                                  options:@{}];
                NSError *error = nil;
                const BOOL ok = [handler performRequests:@[request] error:&error];
                const uint64_t vision_us = monotonicNowUs() - t0;

                // Release IOSurface slot back to GPU immediately after Vision completes.
                pool.releaseSlot(slot_idx);

                if (!ok) {
                    continue;
                }

                NSArray<VNFaceObservation *> *results = request.results;
                std::vector<FaceDetection> detections;
                detections.reserve(results ? results.count : 0);

                for (VNFaceObservation *obs in results) {
                    const CGRect b = obs.boundingBox;
                    // Vision uses bottom-left normalized origin; OBS uses top-left.
                    // Flip Y exactly once here at the Vision output boundary.
                    FaceDetection det{};
                    det.rect.x = std::clamp(static_cast<float>(b.origin.x), 0.0f, 1.0f);
                    det.rect.y = std::clamp(static_cast<float>(1.0 - b.origin.y - b.size.height), 0.0f, 1.0f);
                    det.rect.w = std::clamp(static_cast<float>(b.size.width), 0.0f, 1.0f);
                    det.rect.h = std::clamp(static_cast<float>(b.size.height), 0.0f, 1.0f);
                    det.roll_rad = obs.roll ? obs.roll.floatValue : 0.0f;
                    det.yaw_rad = obs.yaw ? obs.yaw.floatValue : 0.0f;
                    det.confidence = obs.confidence;
                    if (det.rect.valid()) {
                        detections.push_back(det);
                    }
                }

                if (reset_requested.exchange(false, std::memory_order_acq_rel)) {
                    selector.reset();
                }

                SelectionResult sel{};
                {
                    std::lock_guard<std::mutex> lock(config_mutex);
                    sel = selector.select(detections, capture_ns);
                }

                const uint64_t seq = frame_seq.fetch_add(1, std::memory_order_relaxed) + 1;
                completed_frames.fetch_add(1, std::memory_order_relaxed);

                FaceDetectionSnapshot snap{};
                snap.has_face = sel.has_face;
                snap.is_locked = sel.is_locked;
                snap.face_count = static_cast<int32_t>(detections.size());
                snap.locked_face = sel.face;
                snap.capture_ns = capture_ns;
                snap.vision_us = vision_us;
                snap.gpu_downscale_us = gpu_us;
                snap.frame_seq = seq;
                snap.dropped_gpu_frames = pool.droppedGpuFrames();
                snap.dropped_ane_frames = dropped_ane_frames.load(std::memory_order_relaxed);
                snap.effective_hz = latest_effective_hz.load(std::memory_order_relaxed);

                snapshot_out.write(snap);

                CompletionHook hook_copy;
                {
                    std::lock_guard<std::mutex> lock(hook_mutex);
                    hook_copy = completion_hook;
                }
                if (hook_copy) {
                    hook_copy(snap);
                }
            }
        }
        worker_scheduled.store(false, std::memory_order_release);
    }
};

VisionEngine::VisionEngine(MetalIOSurfacePool &pool, SeqLock<FaceDetectionSnapshot> &snapshot_out)
    : impl_(std::make_unique<Impl>(pool, snapshot_out)) {}

VisionEngine::~VisionEngine() {
    impl_->shutting_down.store(true, std::memory_order_release);
    flush();
}

void VisionEngine::enqueueSlot(
    int slot_index, uint64_t gpu_downscale_us, uint64_t capture_ns, float effective_hz) noexcept {
    (void)gpu_downscale_us;
    (void)capture_ns;
    if (impl_->shutting_down.load(std::memory_order_acquire)) {
        impl_->pool.releaseSlot(slot_index);
        return;
    }

    impl_->latest_effective_hz.store(effective_hz, std::memory_order_relaxed);

    // Latest-Frame-Wins: supersede any waiting slot and free it immediately.
    const int displaced = impl_->pending_slot.exchange(slot_index, std::memory_order_acq_rel);
    if (displaced >= 0) {
        impl_->pool.releaseSlot(displaced);
        impl_->dropped_ane_frames.fetch_add(1, std::memory_order_relaxed);
    }

    bool expected = false;
    if (impl_->worker_scheduled.compare_exchange_strong(
            expected, true, std::memory_order_acq_rel, std::memory_order_relaxed)) {
        Impl *raw = impl_.get();
        dispatch_async(impl_->queue, ^{
            raw->processNext();
        });
    }
}

void VisionEngine::setSelectorConfig(const SpeakerSelectorConfig &cfg) noexcept {
    std::lock_guard<std::mutex> lock(impl_->config_mutex);
    impl_->selector.setConfig(cfg);
}

void VisionEngine::resetSelector() noexcept {
    impl_->reset_requested.store(true, std::memory_order_release);
}

void VisionEngine::setCompletionHook(CompletionHook hook) {
    std::lock_guard<std::mutex> lock(impl_->hook_mutex);
    impl_->completion_hook = std::move(hook);
}

uint64_t VisionEngine::droppedAneFrames() const noexcept {
    return impl_->dropped_ane_frames.load(std::memory_order_relaxed);
}

uint64_t VisionEngine::completedFrames() const noexcept {
    return impl_->completed_frames.load(std::memory_order_relaxed);
}

void VisionEngine::waitForIdle() noexcept {
    while (impl_->pending_slot.load(std::memory_order_acquire) >= 0) {
        dispatch_sync(impl_->queue, ^{});
    }
    dispatch_sync(impl_->queue, ^{});
}

void VisionEngine::flush() noexcept {
    const int displaced = impl_->pending_slot.exchange(-1, std::memory_order_acq_rel);
    if (displaced >= 0) {
        impl_->pool.releaseSlot(displaced);
    }
    dispatch_sync(impl_->queue, ^{});
}

} // namespace aft
