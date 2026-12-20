#pragma once

#include "lock_free_state.hpp"

#include <cstdint>

namespace aft {

struct CameraControllerConfig {
    float target_face_height = 0.32f; // Desired face height relative to cropped frame
    float min_zoom = 1.0f;            // 1.0 = full frame
    float max_zoom = 2.6f;            // Maximum digital crop zoom
    float vertical_offset = 0.08f;    // Positive shifts face slightly higher (more chest, less ceiling)
    float horizontal_offset = 0.0f;   // Positive shifts face right
    float smooth_omega = 7.5f;        // Critically-damped spring angular frequency (rad/s)
    float deadzone_radius = 0.025f;   // Deadzone radius in normalized source coordinates
    float deadzone_zoom = 0.04f;      // Zoom deadzone fraction
    float lost_timeout_sec = 2.0f;    // Wait before easing back to full frame
    float max_predict_sec = 0.080f;   // Max Kalman latency compensation (80ms)
    float process_noise_pos = 1e-3f;
    float process_noise_vel = 2e-2f;
    float meas_noise_pos = 1.5e-4f;
};

struct CameraStateOutput {
    FaceRect crop_rect{0.0f, 0.0f, 1.0f, 1.0f};
    FaceRect deadzone_rect{0.475f, 0.475f, 0.05f, 0.05f};
    FaceRect predicted_face{};
    bool has_active_face = false;
    bool in_deadzone = true;
    bool is_moving = false;
};

// Render-thread controller combining:
// 1. 2D constant-velocity Kalman filter for latency compensation (smooth 60fps from 12-30Hz ANE)
// 2. 1D Kalman filter for face scale stability
// 3. Deadzone hysteresis to suppress micro-jitter
// 4. Critically-damped spring (zeta = 1.0) for cinema-smooth pan/tilt/zoom
// 5. Strict [0, 1] aspect-preserving crop clamping
class CameraController {
public:
    CameraController() = default;
    explicit CameraController(const CameraControllerConfig &cfg) : config_(cfg) {}

    void setConfig(const CameraControllerConfig &cfg) noexcept { config_ = cfg; }
    const CameraControllerConfig &config() const noexcept { return config_; }

    void reset() noexcept;

    CameraStateOutput update(float dt_sec, uint64_t now_ns, const FaceDetectionSnapshot &snapshot) noexcept;

private:
    struct Kalman1D {
        float x = 0.0f;
        float v = 0.0f;
        float p00 = 1.0f;
        float p01 = 0.0f;
        float p11 = 1.0f;
        bool initialized = false;

        void reset() noexcept {
            x = 0.0f;
            v = 0.0f;
            p00 = 1.0f;
            p01 = 0.0f;
            p11 = 1.0f;
            initialized = false;
        }

        void predict(float dt, float q_pos, float q_vel) noexcept;
        void correct(float z, float r_meas) noexcept;
        float extrapolated(float dt_ahead) const noexcept { return x + v * dt_ahead; }
    };

    struct Spring1D {
        float pos = 0.0f;
        float vel = 0.0f;

        void reset(float initial) noexcept {
            pos = initial;
            vel = 0.0f;
        }

        // Analytic critically-damped spring update (unconditionally stable for any dt).
        void step(float target, float omega, float dt) noexcept;
    };

    CameraControllerConfig config_{};
    Kalman1D kf_x_{};
    Kalman1D kf_y_{};
    Kalman1D kf_h_{};

    Spring1D cam_cx_{0.5f, 0.0f};
    Spring1D cam_cy_{0.5f, 0.0f};
    Spring1D cam_zoom_{1.0f, 0.0f};

    float aim_cx_ = 0.5f;
    float aim_cy_ = 0.5f;
    float aim_zoom_ = 1.0f;

    uint64_t last_seq_ = 0;
    uint64_t last_meas_ns_ = 0;
    uint64_t last_face_ns_ = 0;
    float last_face_w_ = 0.0f;
    float last_face_h_ = 0.0f;
    bool initialized_ = false;
};

} // namespace aft
