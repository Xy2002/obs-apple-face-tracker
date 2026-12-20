#pragma once

#include "lock_free_state.hpp"
#include "metal_iosurface_pool.hpp"
#include "speaker_selector.hpp"

#include <cstdint>
#include <functional>
#include <memory>

namespace aft {

// Asynchronous Apple Vision ANE face detection engine.
// Runs VNDetectFaceRectanglesRequest (Revision 3, usesCPUOnly = NO) on a dedicated
// QOS_CLASS_USER_INTERACTIVE serial dispatch queue with strict Latest-Frame-Wins
// slot handoff. Publishes results lock-free into the caller's SeqLock snapshot.
class VisionEngine {
public:
    using CompletionHook = std::function<void(const FaceDetectionSnapshot &)>;

    VisionEngine(MetalIOSurfacePool &pool, SeqLock<FaceDetectionSnapshot> &snapshot_out);
    ~VisionEngine();

    VisionEngine(const VisionEngine &) = delete;
    VisionEngine &operator=(const VisionEngine &) = delete;

    // Enqueues a completed IOSurface slot index for Vision inference.
    // If an older slot is still waiting in pending_, immediately frees the older
    // slot and replaces it with this newer one (Latest-Frame-Wins).
    void enqueueSlot(int slot_index, uint64_t gpu_downscale_us, uint64_t capture_ns, float effective_hz) noexcept;

    void setSelectorConfig(const SpeakerSelectorConfig &cfg) noexcept;
    void resetSelector() noexcept;
    void setCompletionHook(CompletionHook hook);

    uint64_t droppedAneFrames() const noexcept;
    uint64_t completedFrames() const noexcept;

    // Waits until all queued/in-flight Vision inference completes without discarding pending slot.
    void waitForIdle() noexcept;

    // Blocks until currently executing Vision inference completes and discards pending slot (shutdown).
    void flush() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace aft
