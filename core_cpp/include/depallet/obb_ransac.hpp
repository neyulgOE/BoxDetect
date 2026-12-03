#pragma once

#include "depallet/types.hpp"
#include <optional>
#include <vector>

namespace depallet {

struct ObbConfig {
    int mask_erode_px = 3;                 // Co biên mask để lọc flying pixels
    int ransac_max_iters = 200;
    float ransac_inlier_thresh_m = 0.004f; // 4 mm
    int min_valid_points = 150;
    float trim_outlier_ratio = 0.02f;      // Lọc 2% điểm móp méo cực trị ở góc hộp
};

class ObbRansacEstimator {
public:
    explicit ObbRansacEstimator(const ObbConfig& config);

    // Ước lượng mặt phẳng đỉnh (RANSAC) + OBB 3D (Rotating Calipers) cho 1 mặt nạ
    std::optional<Box3D> estimateBox(const InstanceMask& mask,
                                     const cv::Mat& depth_m,
                                     const CameraIntrinsics& intr) const;

    // Hiệu chuẩn mặt phẳng sàn/pallet từ nhiều khung hình Depth trống
    PlaneModel calibrateFloorPlane(const std::vector<cv::Mat>& empty_depth_frames,
                                   const CameraIntrinsics& intr) const;

private:
    ObbConfig config_;
    PlaneModel fitPlaneRansac(const std::vector<Eigen::Vector3f>& points,
                              std::vector<int>& inlier_indices) const;
};

class HeightTracker {
public:
    void setFloorPlane(const PlaneModel& floor_plane);

    // Tính chiều cao H cho từng hộp (tầng đáy tính từ sàn, tầng trên cập nhật theo trạng thái)
    void updateHeights(std::vector<Box3D>& boxes,
                       const cv::Mat& depth_m,
                       const CameraIntrinsics& intr);

    // Gọi ngay sau khi robot gắp xong 1 hộp để chốt chiều cao chính xác của hộp vừa gắp
    std::optional<float> refinePickedBoxHeight(const Box3D& picked_box,
                                               const cv::Mat& post_pick_depth_m,
                                               const CameraIntrinsics& intr);

private:
    PlaneModel floor_plane_;
    bool has_floor_ = false;
};

} // namespace depallet
