#include "depallet/obb_ransac.hpp"
#include <algorithm>
#include <cmath>

namespace depallet {

void HeightTracker::setFloorPlane(const PlaneModel& floor_plane) {
    floor_plane_ = floor_plane;
    has_floor_ = true;
}

void HeightTracker::updateHeights(std::vector<Box3D>& boxes,
                                  const cv::Mat& depth_m,
                                  const CameraIntrinsics& intr) {
    (void)depth_m;
    (void)intr;
    if (!has_floor_ || boxes.empty()) {
        return;
    }

    // Ước lượng khoảng cách từ tâm mặt trên của mỗi hộp tới mặt phẳng sàn/pallet
    for (auto& box : boxes) {
        const float dist_to_floor =
            std::abs(floor_plane_.normal.dot(box.top_center) + floor_plane_.d);
        box.height_m = dist_to_floor;
        box.height_is_exact = false;
    }

    // Xác định các hộp nằm tầng đáy (không chồng lên hộp nào thấp hơn lân cận)
    for (size_t i = 0; i < boxes.size(); ++i) {
        bool supported_by_other = false;
        float nearest_lower_top = 0.0f;

        for (size_t j = 0; j < boxes.size(); ++j) {
            if (i == j) {
                continue;
            }
            const float dx = boxes[i].top_center.x() - boxes[j].top_center.x();
            const float dy = boxes[i].top_center.y() - boxes[j].top_center.y();
            const float dist_xy = std::sqrt(dx * dx + dy * dy);
            const float reach = 0.5f * (boxes[i].length_m + boxes[j].length_m);

            if (dist_xy < reach && boxes[i].height_m > boxes[j].height_m + 0.03f) {
                supported_by_other = true;
                nearest_lower_top = std::max(nearest_lower_top, boxes[j].height_m);
            }
        }

        if (!supported_by_other) {
            boxes[i].height_is_exact = true;
        } else {
            boxes[i].height_m = std::max(0.01f, boxes[i].height_m - nearest_lower_top);
            boxes[i].height_is_exact = false;
        }
    }
}

std::optional<float> HeightTracker::refinePickedBoxHeight(
    const Box3D& picked_box,
    const cv::Mat& post_pick_depth_m,
    const CameraIntrinsics& intr) {
    if (post_pick_depth_m.empty() || post_pick_depth_m.type() != CV_32FC1) {
        return std::nullopt;
    }

    // Chiếu tâm mặt trên hộp vừa gắp lên ảnh sau khi nhấc để đo cao độ bề mặt lộ ra bên dưới
    const int u = static_cast<int>(
        std::round(picked_box.top_center.x() * intr.fx / picked_box.top_center.z() + intr.cx));
    const int v = static_cast<int>(
        std::round(picked_box.top_center.y() * intr.fy / picked_box.top_center.z() + intr.cy));

    if (u < 0 || u >= post_pick_depth_m.cols || v < 0 || v >= post_pick_depth_m.rows) {
        return std::nullopt;
    }

    const float z_below = post_pick_depth_m.at<float>(v, u);
    if (z_below <= 0.05f || !std::isfinite(z_below)) {
        return std::nullopt;
    }

    const Eigen::Vector3f p_below(
        (static_cast<float>(u) - intr.cx) * z_below / intr.fx,
        (static_cast<float>(v) - intr.cy) * z_below / intr.fy,
        z_below);

    return std::abs(picked_box.top_plane.normal.dot(p_below) + picked_box.top_plane.d);
}

} // namespace depallet
