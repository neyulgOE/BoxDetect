#pragma once

#include "depallet/types.hpp"
#include <opencv2/core.hpp>
#include <optional>

namespace depallet {

class GeoFeatureExtractor {
public:
    // Trích xuất 6 kênh Hình học 3D chuẩn mét (CV_32FC(6)):
    // [X, Y, H_elev, nx, ny, dihedral_step_curvature]
    // Nếu normal_bgr_out != nullptr, đồng thời xuất bản đồ Normal CV_8UC3 để hiển thị & Region Growing.
    static cv::Mat extract6Ch(const cv::Mat& depth_m,
                              const CameraIntrinsics& intr,
                              const std::optional<PlaneModel>& floor_plane = std::nullopt,
                              cv::Mat* normal_bgr_out = nullptr,
                              int sobel_ksize = 3);
};

} // namespace depallet
