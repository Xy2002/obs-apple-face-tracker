#pragma once

#include "lock_free_state.hpp"

#include <cstdint>
#include <span>

namespace aft {

struct SpeakerSelectorConfig {
    float hijack_hold_sec = 1.5f;   // Challenger must dominate this long before switching
    float lost_timeout_sec = 2.0f;  // Release lock after face absent this long
    float area_switch_ratio = 1.45f; // Challenger area must exceed locked * ratio
    float match_iou_weight = 0.55f;
    float match_dist_weight = 0.30f;
    float match_area_weight = 0.15f;
};

struct SelectionResult {
    bool has_face = false;
    bool is_locked = false;
    FaceDetection face{};
};

// Anti-hijack speaker lock selector.
// Uses IoU + center-distance + area continuity with hysteresis so passers-by
// cannot steal focus from the locked presenter.
class SpeakerSelector {
public:
    SpeakerSelector() = default;
    explicit SpeakerSelector(const SpeakerSelectorConfig &cfg) : config_(cfg) {}

    void setConfig(const SpeakerSelectorConfig &cfg) noexcept { config_ = cfg; }
    const SpeakerSelectorConfig &config() const noexcept { return config_; }

    void reset() noexcept;

    SelectionResult select(std::span<const FaceDetection> detections, uint64_t timestamp_ns) noexcept;

    static float computeIoU(const FaceRect &a, const FaceRect &b) noexcept;

private:
    SpeakerSelectorConfig config_{};
    bool has_lock_ = false;
    FaceRect locked_rect_{};
    uint64_t last_seen_ns_ = 0;

    bool challenger_active_ = false;
    FaceRect challenger_rect_{};
    uint64_t challenger_start_ns_ = 0;
};

} // namespace aft
