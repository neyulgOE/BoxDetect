#include "depallet/obb_ransac.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace depallet {

namespace {

bool footprintsOverlapXY(const Box3D& a, const Box3D& b) {
    if (a.top_corners_3d.size() >= 3 && b.top_corners_3d.size() >= 3) {
        std::vector<cv::Point2f> poly_a, poly_b;
        poly_a.reserve(a.top_corners_3d.size());
        poly_b.reserve(b.top_corners_3d.size());
        for (const auto& c : a.top_corners_3d) poly_a.emplace_back(c.x(), c.y());
        for (const auto& c : b.top_corners_3d) poly_b.emplace_back(c.x(), c.y());
        const cv::RotatedRect ra = cv::minAreaRect(poly_a);
        const cv::RotatedRect rb = cv::minAreaRect(poly_b);
        std::vector<cv::Point2f> inter;
        return cv::rotatedRectangleIntersection(ra, rb, inter) != cv::INTERSECT_NONE &&
               !inter.empty();
    }
    const float dx = a.top_center.x() - b.top_center.x();
    const float dy = a.top_center.y() - b.top_center.y();
    const float dist_xy = std::sqrt(dx * dx + dy * dy);
    return dist_xy < 0.45f * (a.length_m + b.length_m);
}

} // namespace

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
    std::vector<float> top_elev(boxes.size(), 0.0f);
    for (size_t i = 0; i < boxes.size(); ++i) {
        top_elev[i] = std::abs(floor_plane_.normal.dot(boxes[i].top_center) + floor_plane_.d);
        boxes[i].height_m = top_elev[i];
        boxes[i].height_is_exact = false;
    }

    // Xác định hộp tầng đáy vs tầng trên dựa trên giao cắt đa giác 2D XY
    for (size_t i = 0; i < boxes.size(); ++i) {
        bool supported_by_other = false;
        float nearest_lower_top = 0.0f;

        for (size_t j = 0; j < boxes.size(); ++j) {
            if (i == j) continue;
            if (top_elev[i] > top_elev[j] + 0.03f && footprintsOverlapXY(boxes[i], boxes[j])) {
                supported_by_other = true;
                nearest_lower_top = std::max(nearest_lower_top, top_elev[j]);
            }
        }

        if (!supported_by_other) {
            boxes[i].height_is_exact = true;
        } else {
            boxes[i].height_m = std::max(0.01f, top_elev[i] - nearest_lower_top);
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
