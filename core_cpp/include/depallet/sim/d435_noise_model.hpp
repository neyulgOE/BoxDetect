#pragma once

#include "depallet/types.hpp"
#include <opencv2/core.hpp>
#include <cstdint>

namespace depallet::sim {

struct D435NoiseConfig {
    float ir_fx = 389.242f;            // Tiêu cự Stereo IR thực tế của D435if (640x480)
    float baseline_m = 0.0500813f;     // Baseline 50.08 mm của Intel RealSense D435if
    float sigma_disparity_px = 0.08f;  // Độ lệch chuẩn sai số disparity (pixel)
    float min_valid_depth_m = 0.15f;
    float max_valid_depth_m = 3.00f;

    bool enable_occlusion_shadow = true;
    float occlusion_edge_thresh_m = 0.035f; // Chênh độ sâu tối thiểu tạo vùng khuất stereo

    bool enable_specular_holes = true;
    float specular_hole_prob = 0.25f;       // Xác suất thủng depth trên vùng băng keo bóng
    int specular_num_blobs = 6;

    bool enable_flying_pixels = true;
    float edge_grad_thresh_m = 0.04f;
};

class D435NoiseModel {
public:
    explicit D435NoiseModel(const D435NoiseConfig& config = D435NoiseConfig{});

    // Áp dụng 4 bước giả lập nhiễu Sim2Real lên ảnh Depth sạch (CV_32FC1, đơn vị mét).
    // tape_mask (tùy chọn, CV_8UC1): vùng pixel băng keo bóng để đục lỗ phản quang chính xác hơn.
    cv::Mat apply(const cv::Mat& depth_clean_m,
                  const CameraIntrinsics& intr,
                  uint32_t seed,
                  const cv::Mat& tape_mask = cv::Mat()) const;

private:
    D435NoiseConfig config_;
};

} // namespace depallet::sim
