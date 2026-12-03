#include "depallet/sim/d435_noise_model.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <random>

namespace depallet::sim {

D435NoiseModel::D435NoiseModel(const D435NoiseConfig& config) : config_(config) {}

cv::Mat D435NoiseModel::apply(const cv::Mat& depth_clean_m,
                              const CameraIntrinsics& intr,
                              uint32_t seed,
                              const cv::Mat& tape_mask) const {
    CV_Assert(!depth_clean_m.empty() && depth_clean_m.type() == CV_32FC1);

    std::mt19937 rng(seed);
    std::normal_distribution<float> norm01(0.0f, 1.0f);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    const int rows = depth_clean_m.rows;
    const int cols = depth_clean_m.cols;
    cv::Mat out = depth_clean_m.clone();

    // 1. Nhiễu lượng tử hóa theo Z^2: sigma_z = (Z^2 * sigma_d) / (ir_fx * B)
    const float fx_ir = (config_.ir_fx > 10.0f) ? config_.ir_fx : intr.fx;
    const float inv_fB = config_.sigma_disparity_px / (fx_ir * config_.baseline_m);
    for (int v = 0; v < rows; ++v) {
        const float* src = depth_clean_m.ptr<float>(v);
        float* dst = out.ptr<float>(v);
        for (int u = 0; u < cols; ++u) {
            const float z = src[u];
            if (z < config_.min_valid_depth_m || z > config_.max_valid_depth_m) {
                dst[u] = 0.0f;
                continue;
            }
            const float sigma_z = z * z * inv_fB;
            dst[u] = std::max(0.0f, z + norm01(rng) * sigma_z);
        }
    }

    // 2. Vùng khuất Stereo (Occlusion Shadow) dọc theo trục baseline (ngang trái -> phải)
    if (config_.enable_occlusion_shadow) {
        cv::Mat shadow_mask(rows, cols, CV_8UC1, cv::Scalar(0));
        for (int v = 0; v < rows; ++v) {
            const float* z_row = depth_clean_m.ptr<float>(v);
            uint8_t* m_row = shadow_mask.ptr<uint8_t>(v);
            for (int u = 1; u < cols; ++u) {
                const float z_left = z_row[u - 1];
                const float z_curr = z_row[u];
                if (z_left > config_.min_valid_depth_m &&
                    z_curr - z_left > config_.occlusion_edge_thresh_m) {
                    // Độ rộng vùng bóng khuất tỉ lệ với chênh lệch disparity
                    const float disp_diff = fx_ir * config_.baseline_m *
                                            (1.0f / z_left - 1.0f / z_curr);
                    const int shadow_px = std::clamp(static_cast<int>(std::round(disp_diff)), 1, 18);
                    for (int k = 0; k < shadow_px && (u + k) < cols; ++k) {
                        if (z_row[u + k] > z_left + 0.5f * config_.occlusion_edge_thresh_m) {
                            m_row[u + k] = 255;
                        }
                    }
                }
            }
        }
        out.setTo(0.0f, shadow_mask);
    }

    // 3. Lỗ hổng phản quang (Specular Depth Holes) tại vùng băng keo hoặc các đốm ngẫu nhiên
    if (config_.enable_specular_holes) {
        cv::Mat hole_mask(rows, cols, CV_8UC1, cv::Scalar(0));
        if (!tape_mask.empty() && tape_mask.size() == depth_clean_m.size()) {
            // Tạo các cụm lỗ nhỏ trên vùng băng keo bằng ngưỡng nhiễu làm mờ
            cv::Mat noise_field(rows, cols, CV_32FC1);
            for (int v = 0; v < rows; ++v) {
                float* p = noise_field.ptr<float>(v);
                for (int u = 0; u < cols; ++u) p[u] = u01(rng);
            }
            cv::GaussianBlur(noise_field, noise_field, cv::Size(9, 9), 2.5);
            const float thresh = 0.5f + (0.5f - config_.specular_hole_prob) * 0.35f;
            for (int v = 0; v < rows; ++v) {
                const uint8_t* tm = tape_mask.ptr<uint8_t>(v);
                const float* nf = noise_field.ptr<float>(v);
                uint8_t* hm = hole_mask.ptr<uint8_t>(v);
                for (int u = 0; u < cols; ++u) {
                    if (tm[u] > 0 && nf[u] > thresh) {
                        hm[u] = 255;
                    }
                }
            }
        } else {
            // Nếu không truyền tape_mask, tạo các đốm lỗ elip ngẫu nhiên
            for (int i = 0; i < config_.specular_num_blobs; ++i) {
                if (u01(rng) > config_.specular_hole_prob * 2.5f) continue;
                const cv::Point center(static_cast<int>(u01(rng) * cols),
                                       static_cast<int>(u01(rng) * rows));
                const cv::Size axes(4 + static_cast<int>(u01(rng) * 14),
                                    3 + static_cast<int>(u01(rng) * 8));
                cv::ellipse(hole_mask, center, axes, u01(rng) * 180.0, 0, 360, cv::Scalar(255), -1);
            }
        }
        out.setTo(0.0f, hole_mask);
    }

    // 4. Nhiễu rìa (Flying Pixels) tại đường biên có gradient độ sâu lớn
    if (config_.enable_flying_pixels) {
        cv::Mat gx, gy;
        cv::Sobel(depth_clean_m, gx, CV_32F, 1, 0, 3);
        cv::Sobel(depth_clean_m, gy, CV_32F, 0, 1, 3);
        cv::Mat grad_mag;
        cv::magnitude(gx, gy, grad_mag);

        for (int v = 1; v < rows - 1; ++v) {
            const float* g_row = grad_mag.ptr<float>(v);
            const float* z_row = depth_clean_m.ptr<float>(v);
            float* o_row = out.ptr<float>(v);
            for (int u = 1; u < cols - 1; ++u) {
                if (o_row[u] > 0.0f && g_row[u] > config_.edge_grad_thresh_m * 4.0f) {
                    // Nội suy sai lệch giữa pixel hiện tại và lân cận
                    const int du = (u01(rng) < 0.5f) ? -1 : 1;
                    const float z_nb = z_row[u + du];
                    if (z_nb > config_.min_valid_depth_m) {
                        const float alpha = 0.25f + 0.50f * u01(rng);
                        o_row[u] = alpha * z_row[u] + (1.0f - alpha) * z_nb;
                    }
                }
            }
        }
    }

    return out;
}

} // namespace depallet::sim
