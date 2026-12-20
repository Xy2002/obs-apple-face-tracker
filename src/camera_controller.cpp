#include "camera_controller.hpp"

#include <algorithm>
#include <cmath>

namespace aft {

namespace {
constexpr double kNsToSec = 1e-9;

float clampf(float v, float lo, float hi) noexcept {
    return std::max(lo, std::min(hi, v));
}
} // namespace

void CameraController::Kalman1D::predict(float dt, float q_pos, float q_vel) noexcept {
    if (!initialized || dt <= 0.0f) {
        return;
    }
    x += v * dt;

    const float p00_n = p00 + dt * (p01 + p01 + dt * p11) + q_pos * dt;
    const float p01_n = p01 + dt * p11;
    const float p11_n = p11 + q_vel * dt;
    p00 = p00_n;
    p01 = p01_n;
    p11 = p11_n;
}

void CameraController::Kalman1D::correct(float z, float r_meas) noexcept {
    if (!initialized) {
        x = z;
        v = 0.0f;
        p00 = r_meas;
        p01 = 0.0f;
        p11 = 0.5f;
        initialized = true;
        return;
    }
    const float innovation = z - x;
    const float s = p00 + r_meas;
    if (s <= 1e-9f) {
        return;
    }
    const float k0 = p00 / s;
    const float k1 = p01 / s;

    x += k0 * innovation;
    v += k1 * innovation;

    const float p00_n = (1.0f - k0) * p00;
    const float p01_n = (1.0f - k0) * p01;
    const float p11_n = p11 - k1 * p01;
    p00 = std::max(0.0f, p00_n);
    p01 = p01_n;
    p11 = std::max(0.0f, p11_n);
}

void CameraController::Spring1D::step(float target, float omega, float dt) noexcept {
    if (dt <= 0.0f) {
        return;
    }
    const float w = std::max(0.5f, omega);
    const float e = std::exp(-w * dt);
    const float delta = pos - target;
    const float temp = (vel + w * delta) * dt;
    pos = target + (delta + temp) * e;
    vel = (vel - w * temp) * e;
}

void CameraController::reset() noexcept {
    kf_x_.reset();
    kf_y_.reset();
    kf_h_.reset();
    cam_cx_.reset(0.5f);
    cam_cy_.reset(0.5f);
    cam_zoom_.reset(1.0f);
    aim_cx_ = 0.5f;
    aim_cy_ = 0.5f;
    aim_zoom_ = 1.0f;
    last_seq_ = 0;
    last_meas_ns_ = 0;
    last_face_ns_ = 0;
    last_face_w_ = 0.0f;
    last_face_h_ = 0.0f;
    initialized_ = false;
}

CameraStateOutput CameraController::update(
    float dt_sec, uint64_t now_ns, const FaceDetectionSnapshot &snapshot) noexcept {
    CameraStateOutput out{};
    const float dt = clampf(dt_sec, 1e-4f, 0.25f);

    if (!initialized_) {
        initialized_ = true;
        cam_cx_.reset(0.5f);
        cam_cy_.reset(0.5f);
        cam_zoom_.reset(1.0f);
        aim_cx_ = 0.5f;
        aim_cy_ = 0.5f;
        aim_zoom_ = 1.0f;
    }

    // Feed new ANE measurement into Kalman filters exactly once per frame_seq.
    if (snapshot.has_face && snapshot.frame_seq != last_seq_ && snapshot.locked_face.rect.valid()) {
        const float meas_dt = (last_meas_ns_ > 0 && snapshot.capture_ns >= last_meas_ns_)
                                  ? clampf(static_cast<float>(static_cast<double>(snapshot.capture_ns - last_meas_ns_) * kNsToSec), 0.0f, 0.5f)
                                  : 0.0f;

        if (meas_dt > 0.0f) {
            kf_x_.predict(meas_dt, config_.process_noise_pos, config_.process_noise_vel);
            kf_y_.predict(meas_dt, config_.process_noise_pos, config_.process_noise_vel);
            kf_h_.predict(meas_dt, config_.process_noise_pos * 0.5f, config_.process_noise_vel * 0.2f);
        }

        const FaceRect &r = snapshot.locked_face.rect;
        kf_x_.correct(r.cx(), config_.meas_noise_pos);
        kf_y_.correct(r.cy(), config_.meas_noise_pos);
        kf_h_.correct(r.h, config_.meas_noise_pos * 2.5f);

        // Clamp velocities to reject outlier spikes.
        kf_x_.v = clampf(kf_x_.v, -2.0f, 2.0f);
        kf_y_.v = clampf(kf_y_.v, -2.0f, 2.0f);
        kf_h_.v = clampf(kf_h_.v, -0.8f, 0.8f);

        last_face_w_ = r.w;
        last_face_h_ = r.h;
        last_seq_ = snapshot.frame_seq;
        last_meas_ns_ = snapshot.capture_ns;
        last_face_ns_ = (snapshot.capture_ns > 0) ? snapshot.capture_ns : now_ns;
    }

    const double face_age_sec = (last_face_ns_ > 0 && now_ns >= last_face_ns_)
                                    ? static_cast<double>(now_ns - last_face_ns_) * kNsToSec
                                    : 1e9;
    const bool face_active = kf_x_.initialized && (face_age_sec < static_cast<double>(config_.lost_timeout_sec));
    out.has_active_face = face_active;

    if (face_active) {
        const float predict_ahead = clampf(
            (last_meas_ns_ > 0 && now_ns >= last_meas_ns_)
                ? static_cast<float>(static_cast<double>(now_ns - last_meas_ns_) * kNsToSec)
                : 0.0f,
            0.0f, config_.max_predict_sec);

        const float pred_cx = clampf(kf_x_.extrapolated(predict_ahead), 0.0f, 1.0f);
        const float pred_cy = clampf(kf_y_.extrapolated(predict_ahead), 0.0f, 1.0f);
        const float pred_h = clampf(kf_h_.extrapolated(predict_ahead), 0.04f, 0.95f);

        out.predicted_face = {
            pred_cx - last_face_w_ * 0.5f,
            pred_cy - pred_h * 0.5f,
            last_face_w_,
            pred_h,
        };

        // Compute ideal composition target center & zoom.
        const float min_z = std::max(1.0f, config_.min_zoom);
        const float max_z = std::max(min_z, config_.max_zoom);
        const float desired_zoom = clampf(config_.target_face_height / pred_h, min_z, max_z);

        const float crop_w = 1.0f / desired_zoom;
        const float crop_h = 1.0f / desired_zoom;
        const float desired_cx = pred_cx - config_.horizontal_offset * crop_w;
        const float desired_cy = pred_cy + config_.vertical_offset * crop_h;

        // Deadzone hysteresis relative to current aim.
        const float dx = desired_cx - aim_cx_;
        const float dy = desired_cy - aim_cy_;
        const float dist = std::sqrt(dx * dx + dy * dy);
        const float dz_ratio = std::fabs(desired_zoom - aim_zoom_) / std::max(1.0f, aim_zoom_);

        const bool inside_pos_dz = dist <= config_.deadzone_radius;
        const bool inside_zoom_dz = dz_ratio <= config_.deadzone_zoom;
        out.in_deadzone = inside_pos_dz && inside_zoom_dz;

        if (!inside_pos_dz) {
            aim_cx_ = desired_cx;
            aim_cy_ = desired_cy;
        }
        if (!inside_zoom_dz) {
            aim_zoom_ = desired_zoom;
        }

        // Compute deadzone rectangle in normalized source space for debug overlay.
        out.deadzone_rect = {
            aim_cx_ - config_.deadzone_radius,
            aim_cy_ - config_.deadzone_radius,
            config_.deadzone_radius * 2.0f,
            config_.deadzone_radius * 2.0f,
        };
    } else {
        // Lost face past timeout: smoothly ease back to full frame.
        aim_cx_ = 0.5f;
        aim_cy_ = 0.5f;
        aim_zoom_ = 1.0f;
        out.in_deadzone = true;
        out.deadzone_rect = {
            0.5f - config_.deadzone_radius,
            0.5f - config_.deadzone_radius,
            config_.deadzone_radius * 2.0f,
            config_.deadzone_radius * 2.0f,
        };
    }

    // Clamp aim center strictly inside valid bounds for current target zoom.
    const float target_w = 1.0f / std::max(1.0f, aim_zoom_);
    const float target_h = 1.0f / std::max(1.0f, aim_zoom_);
    const float clamped_aim_cx = clampf(aim_cx_, target_w * 0.5f, 1.0f - target_w * 0.5f);
    const float clamped_aim_cy = clampf(aim_cy_, target_h * 0.5f, 1.0f - target_h * 0.5f);

    // Critically-damped spring transition (zeta = 1.0).
    cam_cx_.step(clamped_aim_cx, config_.smooth_omega, dt);
    cam_cy_.step(clamped_aim_cy, config_.smooth_omega, dt);
    cam_zoom_.step(std::max(1.0f, aim_zoom_), config_.smooth_omega * 0.85f, dt);

    const float final_zoom = clampf(cam_zoom_.pos, 1.0f, std::max(1.0f, config_.max_zoom));
    const float crop_w = 1.0f / final_zoom;
    const float crop_h = 1.0f / final_zoom;
    const float crop_x = clampf(cam_cx_.pos - crop_w * 0.5f, 0.0f, 1.0f - crop_w);
    const float crop_y = clampf(cam_cy_.pos - crop_h * 0.5f, 0.0f, 1.0f - crop_h);

    out.crop_rect = {crop_x, crop_y, crop_w, crop_h};

    const float speed = std::sqrt(cam_cx_.vel * cam_cx_.vel + cam_cy_.vel * cam_cy_.vel);
    out.is_moving = !out.in_deadzone || speed > 0.015f || std::fabs(cam_zoom_.vel) > 0.03f;

    return out;
}

} // namespace aft
