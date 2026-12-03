#pragma once

#include "depallet/types.hpp"
#include <opencv2/core.hpp>
#include <optional>
#include <vector>

namespace depallet {

struct GeometricSegConfig {
    float min_elevated_height_m = 0.03f;  // Cao hơn mặt sàn/pallet > 30 mm mới xét là vật thể
    float depth_jump_thresh_m = 0.020f;   // Bước nhảy độ sâu > 20 mm -> cắt ranh giới
    float normal_angle_thresh_deg = 16.0f;// Lệch góc pháp tuyến > 16 độ -> cắt ranh giới
    float max_tilt_from_cam_deg = 38.0f;  // Loại bỏ các mặt đứng/vách bên của hộp
    int min_cluster_pixels = 350;
    float min_valid_depth_m = 0.15f;
    float max_valid_depth_m = 3.00f;
};

struct GeoSegResult {
    cv::Mat label_map;               // CV_32SC1: 0 = sàn/nhiễu, 1..K = ID cụm mặt phẳng 3D
    std::vector<InstanceMask> regions;
};

class GeometricSegmenter {
public:
    explicit GeometricSegmenter(const GeometricSegConfig& config = GeometricSegConfig{});

    // Tách các mặt phẳng nhô cao khỏi sàn thuần hình học 3D (không dùng AI)
    GeoSegResult segment(const cv::Mat& depth_m,
                         const cv::Mat& normal_map_bgr,
                         const CameraIntrinsics& intr,
                         const std::optional<PlaneModel>& floor_plane = std::nullopt) const;

private:
    GeometricSegConfig config_;
};

} // namespace depallet
