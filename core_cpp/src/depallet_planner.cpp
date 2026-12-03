#include "depallet/depallet_planner.hpp"
#include <algorithm>
#include <cmath>

namespace depallet {

DepalletPlanner::DepalletPlanner(const PlannerConfig& config)
    : config_(config) {}

bool DepalletPlanner::checkSuctionCollision(
    const Eigen::Vector3f& grasp_pt,
    const Eigen::Vector3f& normal,
    int ignore_box_id,
    const std::vector<Box3D>& all_boxes,
    const cv::Mat& depth_m,
    const CameraIntrinsics& intr) const {
    (void)depth_m;
    (void)intr;

    const float safe_radius = config_.suction_cup_radius_m + config_.safety_margin_m;
    const Eigen::Vector3f axis = (-normal).normalized(); // Hướng ra phía camera

    // Kiểm tra va chạm hình trụ giác hút + cổ tay với các hộp cao hơn xung quanh
    for (const auto& other : all_boxes) {
        if (other.id == ignore_box_id) {
            continue;
        }
        const Eigen::Vector3f diff = other.top_center - grasp_pt;
        const float axial = diff.dot(axis);
        if (axial < -0.01f || axial > config_.wrist_cylinder_height_m) {
            continue;
        }
        const float radial = (diff - axial * axis).norm();
        const float other_half_diag =
            0.5f * std::sqrt(other.length_m * other.length_m + other.width_m * other.width_m);
        if (radial < safe_radius + other_half_diag) {
            return true;
        }
    }
    return false;
}

std::vector<SuctionTarget> DepalletPlanner::plan(
    const std::vector<Box3D>& boxes,
    const cv::Mat& depth_m,
    const CameraIntrinsics& intr) const {
    std::vector<SuctionTarget> targets;
    if (boxes.empty()) {
        return targets;
    }

    const size_t n = boxes.size();
    std::vector<int> in_degree(n, 0);

    // 1. Xây dựng Support & Occlusion Graph (trong hệ camera, Z nhỏ hơn = cao hơn)
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            if (i == j) {
                continue;
            }
            const float z_i = boxes[i].top_center.z();
            const float z_j = boxes[j].top_center.z();
            if (z_i + config_.layer_z_tolerance_m < z_j) {
                const float dx = boxes[i].top_center.x() - boxes[j].top_center.x();
                const float dy = boxes[i].top_center.y() - boxes[j].top_center.y();
                const float dist_xy = std::sqrt(dx * dx + dy * dy);
                const float overlap_thresh =
                    0.5f * (boxes[i].length_m + boxes[j].length_m);
                if (dist_xy < overlap_thresh) {
                    in_degree[j]++;
                }
            }
        }
    }

    // Tìm Z min/max để chuẩn hóa độ cao
    float z_min = boxes[0].top_center.z();
    float z_max = boxes[0].top_center.z();
    for (const auto& b : boxes) {
        z_min = std::min(z_min, b.top_center.z());
        z_max = std::max(z_max, b.top_center.z());
    }
    const float z_span = std::max(0.01f, z_max - z_min);

    // 2. Chấm điểm ưu tiên cho các hộp có in_degree == 0
    for (size_t i = 0; i < n; ++i) {
        if (in_degree[i] > 0) {
            continue;
        }

        const auto& b = boxes[i];
        const float norm_height = 1.0f - (b.top_center.z() - z_min) / z_span;
        const float area = b.length_m * b.width_m;
        const float norm_area = std::min(1.0f, area / 0.25f);
        const float cos_tilt = std::clamp(
            std::abs(b.top_plane.normal.dot(Eigen::Vector3f(0.0f, 0.0f, -1.0f))),
            0.0f, 1.0f);
        const float tilt_rad = std::acos(cos_tilt);

        SuctionTarget t;
        t.box_id = b.id;
        t.grasp_point = b.top_center;
        t.approach_normal = b.top_plane.normal;
        t.tool_orientation = b.orientation;
        t.is_collision_free = !checkSuctionCollision(
            t.grasp_point, t.approach_normal, b.id, boxes, depth_m, intr);
        t.priority_score = config_.w_height * norm_height +
                           config_.w_area * norm_area -
                           config_.w_tilt * tilt_rad;

        targets.push_back(t);
    }

    std::sort(targets.begin(), targets.end(),
              [](const SuctionTarget& a, const SuctionTarget& b) {
                  if (a.is_collision_free != b.is_collision_free) {
                      return a.is_collision_free > b.is_collision_free;
                  }
                  return a.priority_score > b.priority_score;
              });

    for (size_t i = 0; i < targets.size(); ++i) {
        targets[i].pick_order = static_cast<int>(i) + 1;
    }

    return targets;
}

} // namespace depallet
