#pragma once

#include <algorithm>
#include <cstdint>

namespace aft {

struct AdaptiveRateConfig {
    float active_hz = 30.0f; // Motion / face acquisition rate
    float idle_hz = 12.0f;   // Stable inside deadzone power-saving rate
};

// Dynamic scheduler for ANE Vision submissions.
// Runs at active_hz when tracking motion or acquiring a face,
// and drops to idle_hz when the speaker is steady inside the deadzone.
class AdaptiveRateController {
public:
    AdaptiveRateController() = default;
    explicit AdaptiveRateController(const AdaptiveRateConfig &cfg) : config_(cfg) {}

    void setConfig(const AdaptiveRateConfig &cfg) noexcept { config_ = cfg; }
    const AdaptiveRateConfig &config() const noexcept { return config_; }

    void reset() noexcept {
        last_submit_ns_ = 0;
        effective_hz_ = 0.0f;
    }

    bool shouldSubmit(uint64_t now_ns, bool is_moving, bool has_face) noexcept {
        const float target_hz = (is_moving || !has_face)
                                    ? std::max(1.0f, config_.active_hz)
                                    : std::max(1.0f, config_.idle_hz);
        const uint64_t min_interval_ns = static_cast<uint64_t>(1e9 / static_cast<double>(target_hz));

        if (last_submit_ns_ == 0 || (now_ns >= last_submit_ns_ && (now_ns - last_submit_ns_) >= min_interval_ns)) {
            if (last_submit_ns_ > 0 && now_ns > last_submit_ns_) {
                const float inst_hz = static_cast<float>(1e9 / static_cast<double>(now_ns - last_submit_ns_));
                effective_hz_ = (effective_hz_ <= 0.0f) ? inst_hz : (effective_hz_ * 0.8f + inst_hz * 0.2f);
            }
            last_submit_ns_ = now_ns;
            return true;
        }
        return false;
    }

    float effectiveHz() const noexcept { return effective_hz_; }

private:
    AdaptiveRateConfig config_{};
    uint64_t last_submit_ns_ = 0;
    float effective_hz_ = 0.0f;
};

} // namespace aft
