#include "speaker_selector.hpp"

#include <algorithm>
#include <cmath>

namespace aft {

namespace {
constexpr double kNsToSec = 1e-9;

float computeAreaSimilarity(const FaceRect &a, const FaceRect &b) noexcept {
    const float aa = a.area();
    const float ab = b.area();
    if (aa <= 1e-6f || ab <= 1e-6f) {
        return 0.0f;
    }
    return std::min(aa, ab) / std::max(aa, ab);
}

float computeCenterProximity(const FaceRect &a, const FaceRect &b) noexcept {
    const float dx = a.cx() - b.cx();
    const float dy = a.cy() - b.cy();
    const float dist = std::sqrt(dx * dx + dy * dy);
    // Smooth exponential falloff; distance 0.25 -> ~0.37, 0.5 -> ~0.14.
    return std::exp(-dist * 4.0f);
}

size_t pickLargestFace(std::span<const FaceDetection> detections) noexcept {
    size_t best_idx = 0;
    float best_score = -1.0f;
    for (size_t i = 0; i < detections.size(); ++i) {
        const float area = detections[i].rect.area();
        const float conf = std::clamp(detections[i].confidence, 0.1f, 1.0f);
        const float score = area * (0.6f + 0.4f * conf);
        if (score > best_score) {
            best_score = score;
            best_idx = i;
        }
    }
    return best_idx;
}

} // namespace

void SpeakerSelector::reset() noexcept {
    has_lock_ = false;
    locked_rect_ = {};
    last_seen_ns_ = 0;
    challenger_active_ = false;
    challenger_rect_ = {};
    challenger_start_ns_ = 0;
}

float SpeakerSelector::computeIoU(const FaceRect &a, const FaceRect &b) noexcept {
    const float x1 = std::max(a.x, b.x);
    const float y1 = std::max(a.y, b.y);
    const float x2 = std::min(a.x + a.w, b.x + b.w);
    const float y2 = std::min(a.y + a.h, b.y + b.h);
    const float iw = std::max(0.0f, x2 - x1);
    const float ih = std::max(0.0f, y2 - y1);
    const float inter = iw * ih;
    if (inter <= 0.0f) {
        return 0.0f;
    }
    const float uni = a.area() + b.area() - inter;
    return (uni > 1e-6f) ? (inter / uni) : 0.0f;
}

SelectionResult SpeakerSelector::select(std::span<const FaceDetection> detections, uint64_t timestamp_ns) noexcept {
    SelectionResult result{};

    if (detections.empty()) {
        challenger_active_ = false;
        if (has_lock_ && last_seen_ns_ > 0 && timestamp_ns >= last_seen_ns_) {
            const double elapsed_sec = static_cast<double>(timestamp_ns - last_seen_ns_) * kNsToSec;
            if (elapsed_sec >= static_cast<double>(config_.lost_timeout_sec)) {
                has_lock_ = false;
                locked_rect_ = {};
            }
        }
        result.has_face = false;
        result.is_locked = has_lock_;
        return result;
    }

    // No active lock: acquire the most prominent face immediately.
    if (!has_lock_) {
        const size_t best_idx = pickLargestFace(detections);
        has_lock_ = true;
        locked_rect_ = detections[best_idx].rect;
        last_seen_ns_ = timestamp_ns;
        challenger_active_ = false;

        result.has_face = true;
        result.is_locked = true;
        result.face = detections[best_idx];
        return result;
    }

    // Match existing locked speaker across current detections.
    size_t match_idx = 0;
    float best_match_score = -1.0f;
    for (size_t i = 0; i < detections.size(); ++i) {
        const float iou = computeIoU(locked_rect_, detections[i].rect);
        const float prox = computeCenterProximity(locked_rect_, detections[i].rect);
        const float area_sim = computeAreaSimilarity(locked_rect_, detections[i].rect);
        const float score = config_.match_iou_weight * iou +
                            config_.match_dist_weight * prox +
                            config_.match_area_weight * area_sim;
        if (score > best_match_score) {
            best_match_score = score;
            match_idx = i;
        }
    }

    const float match_iou = computeIoU(locked_rect_, detections[match_idx].rect);
    const float match_prox = computeCenterProximity(locked_rect_, detections[match_idx].rect);
    const bool locked_still_visible = (match_iou > 0.08f) || (match_prox > 0.35f && best_match_score > 0.25f);

    if (!locked_still_visible) {
        // Locked speaker left or was occluded. If timeout elapsed, re-acquire immediately.
        const double missing_sec = (timestamp_ns >= last_seen_ns_)
                                       ? static_cast<double>(timestamp_ns - last_seen_ns_) * kNsToSec
                                       : 0.0;
        if (missing_sec >= static_cast<double>(config_.lost_timeout_sec)) {
            const size_t best_idx = pickLargestFace(detections);
            locked_rect_ = detections[best_idx].rect;
            last_seen_ns_ = timestamp_ns;
            challenger_active_ = false;
            result.has_face = true;
            result.is_locked = true;
            result.face = detections[best_idx];
            return result;
        }

        // Wait briefly during transient occlusion while checking if the same new face persists.
        const size_t candidate_idx = pickLargestFace(detections);
        const FaceDetection &candidate = detections[candidate_idx];
        if (!challenger_active_ || computeIoU(challenger_rect_, candidate.rect) < 0.2f) {
            challenger_active_ = true;
            challenger_rect_ = candidate.rect;
            challenger_start_ns_ = timestamp_ns;
        } else {
            challenger_rect_ = candidate.rect;
            const double hold = static_cast<double>(timestamp_ns - challenger_start_ns_) * kNsToSec;
            if (hold >= static_cast<double>(config_.hijack_hold_sec)) {
                locked_rect_ = candidate.rect;
                last_seen_ns_ = timestamp_ns;
                challenger_active_ = false;
                result.has_face = true;
                result.is_locked = true;
                result.face = candidate;
                return result;
            }
        }

        // Still holding lock during brief occlusion.
        result.has_face = false;
        result.is_locked = true;
        return result;
    }

    // Locked speaker is visible: check for a significantly larger challenger with hysteresis.
    const FaceDetection &matched = detections[match_idx];
    const float locked_area = matched.rect.area();
    size_t largest_idx = pickLargestFace(detections);
    const bool has_strong_challenger =
        (detections.size() > 1) &&
        (largest_idx != match_idx) &&
        (detections[largest_idx].rect.area() > locked_area * config_.area_switch_ratio);

    if (has_strong_challenger) {
        const FaceDetection &challenger = detections[largest_idx];
        if (!challenger_active_ || computeCenterProximity(challenger_rect_, challenger.rect) < 0.35f) {
            challenger_active_ = true;
            challenger_rect_ = challenger.rect;
            challenger_start_ns_ = timestamp_ns;
        } else {
            challenger_rect_ = challenger.rect;
            const double hold = static_cast<double>(timestamp_ns - challenger_start_ns_) * kNsToSec;
            if (hold >= static_cast<double>(config_.hijack_hold_sec)) {
                locked_rect_ = challenger.rect;
                last_seen_ns_ = timestamp_ns;
                challenger_active_ = false;
                result.has_face = true;
                result.is_locked = true;
                result.face = challenger;
                return result;
            }
        }
    } else {
        challenger_active_ = false;
    }

    locked_rect_ = matched.rect;
    last_seen_ns_ = timestamp_ns;
    result.has_face = true;
    result.is_locked = true;
    result.face = matched;
    return result;
}

} // namespace aft
