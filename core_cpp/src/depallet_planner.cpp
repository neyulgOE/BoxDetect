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
    const float safe_radius = config_.suction_cup_radius_m + config_.safety_margin_m;
    // Trong hệ tọa độ Camera (+Z hướng ra xa camera), trục đầu hút hướng về phía camera luôn có z < 0.
    const Eigen::Vector3f axis = (normal.z() < 0.0f ? normal : -normal).normalized();

    // 1. Kiểm tra va chạm với các OBB hộp cao hơn xung quanh (gần camera hơn -> axial > 0)
    for (const auto& other : all_boxes) {
        if (other.id == ignore_box_id) continue;
        const Eigen::Vector3f diff = other.top_center - grasp_pt;
        const float axial = diff.dot(axis);
        if (axial < 0.015f || axial > config_.wrist_cylinder_height_m) continue;

        const float radial = (diff - axial * axis).norm();
        const float other_half_diag =
            0.5f * std::sqrt(other.length_m * other.length_m + other.width_m * other.width_m);
        if (radial < safe_radius + other_half_diag) {
            return true;
        }
    }

    // 2. Kiểm tra trực tiếp trên đám mây điểm Depth (bắt cả vật cản chưa được segment)
    if (!depth_m.empty() && depth_m.type() == CV_32FC1 && grasp_pt.z() > 0.1f) {
        const int uc = static_cast<int>(std::round(grasp_pt.x() * intr.fx / grasp_pt.z() + intr.cx));
        const int vc = static_cast<int>(std::round(grasp_pt.y() * intr.fy / grasp_pt.z() + intr.cy));
        const int rad_px = static_cast<int>(std::ceil(safe_radius * intr.fx / grasp_pt.z())) + 2;

        const int u0 = std::max(0, uc - rad_px);
        const int u1 = std::min(depth_m.cols - 1, uc + rad_px);
        const int v0 = std::max(0, vc - rad_px);
        const int v1 = std::min(depth_m.rows - 1, vc + rad_px);

        // Chống nhiễu Z^2 của D435if (~10-12 mm ở cự ly 1.2 m): bỏ qua điểm trong 15 mm sát mặt nắp
        // và yêu cầu ít nhất 6 điểm vượt ngưỡng mới kết luận có vật cản thực sự.
        constexpr float kNoiseMarginM = 0.015f;
        constexpr int kMinObstaclePts = 6;
        int obstacle_pts = 0;

        for (int v = v0; v <= v1; v += 2) {
            const float* z_row = depth_m.ptr<float>(v);
            for (int u = u0; u <= u1; u += 2) {
                const float z = z_row[u];
                if (z <= 0.1f || !std::isfinite(z)) continue;
                const Eigen::Vector3f pt(
                    (static_cast<float>(u) - intr.cx) * z / intr.fx,
                    (static_cast<float>(v) - intr.cy) * z / intr.fy,
                    z);
                const Eigen::Vector3f diff = pt - grasp_pt;
                const float axial = diff.dot(axis);
                if (axial <= kNoiseMarginM || axial > config_.wrist_cylinder_height_m) continue;
                const float radial = (diff - axial * axis).norm();
                if (radial <= safe_radius) {
                    if (++obstacle_pts >= kMinObstaclePts) {
                        return true;
                    }
                }
            }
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
    std::vector<float> neighbor_crowd(n, 0.0f);

    // 1. Xây dựng Support & Occlusion Graph (trong hệ camera, Z nhỏ hơn = cao hơn)
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            if (i == j) continue;
            const float z_i = boxes[i].top_center.z();
            const float z_j = boxes[j].top_center.z();
            const float dx = boxes[i].top_center.x() - boxes[j].top_center.x();
            const float dy = boxes[i].top_center.y() - boxes[j].top_center.y();
            const float dist_xy = std::sqrt(dx * dx + dy * dy);
            const float overlap_thresh = 0.5f * (boxes[i].length_m + boxes[j].length_m);

            if (z_i + config_.layer_z_tolerance_m < z_j) {
                if (dist_xy < overlap_thresh) {
                    in_degree[j]++;
                }
                if (dist_xy < overlap_thresh + 0.12f) {
                    neighbor_crowd[j] += 1.0f;
                }
            }
        }
    }

    float z_min = boxes[0].top_center.z();
    float z_max = boxes[0].top_center.z();
    for (const auto& b : boxes) {
        z_min = std::min(z_min, b.top_center.z());
        z_max = std::max(z_max, b.top_center.z());
    }
    const float z_span = std::max(0.01f, z_max - z_min);

    // 2. Chấm điểm ưu tiên cho các hộp có in_degree == 0 & tìm Offset Grasp né va chạm
    for (size_t i = 0; i < n; ++i) {
        if (in_degree[i] > 0) continue;

        const auto& b = boxes[i];
        const float norm_height = 1.0f - (b.top_center.z() - z_min) / z_span;
        const float area = b.length_m * b.width_m;
        const float norm_area = std::min(1.0f, area / 0.25f);
        const float cos_tilt = std::clamp(
            std::abs(b.top_plane.normal.dot(Eigen::Vector3f(0.0f, 0.0f, -1.0f))),
            0.0f, 1.0f);
        const float tilt_rad = std::acos(cos_tilt);
        const float c_neighbor = std::min(1.0f, neighbor_crowd[i] / 4.0f);

        SuctionTarget t;
        t.box_id = b.id;
        t.grasp_point = b.top_center;
        t.approach_normal = (b.top_plane.normal.z() < 0.0f)
            ? b.top_plane.normal.normalized()
            : (-b.top_plane.normal).normalized();
        t.tool_orientation = b.orientation;
        t.is_collision_free = !checkSuctionCollision(
            t.grasp_point, t.approach_normal, b.id, boxes, depth_m, intr);

        // Nếu tâm bị vướng hộp cao hơn kế bên -> quét Offset Grasp trong +-max_offset_ratio
        if (!t.is_collision_free && config_.max_offset_ratio > 0.0f) {
            const Eigen::Matrix3f R_box = b.orientation.toRotationMatrix();
            const Eigen::Vector3f ax_x = R_box.col(0);
            const Eigen::Vector3f ax_y = R_box.col(1);

            float best_dist2 = 1e9f;
            Eigen::Vector3f best_pt = t.grasp_point;
            bool found_offset = false;

            const float step_x = config_.max_offset_ratio * b.length_m * 0.5f;
            const float step_y = config_.max_offset_ratio * b.width_m * 0.5f;
            for (int ix = -2; ix <= 2; ++ix) {
                for (int iy = -2; iy <= 2; ++iy) {
                    if (ix == 0 && iy == 0) continue;
                    const float ox = static_cast<float>(ix) * step_x;
                    const float oy = static_cast<float>(iy) * step_y;
                    const Eigen::Vector3f cand = b.top_center + ox * ax_x + oy * ax_y;
                    if (!checkSuctionCollision(cand, t.approach_normal, b.id, boxes, depth_m, intr)) {
                        const float d2 = ox * ox + oy * oy;
                        if (d2 < best_dist2) {
                            best_dist2 = d2;
                            best_pt = cand;
                            found_offset = true;
                        }
                    }
                }
            }
            if (found_offset) {
                t.grasp_point = best_pt;
                t.is_collision_free = true;
                t.used_offset_grasp = true;
            }
        }

        t.priority_score = config_.w_height * norm_height +
                           config_.w_area * norm_area -
                           config_.w_tilt * tilt_rad -
                           config_.w_neighbor * c_neighbor;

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
