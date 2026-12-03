#pragma once

#include "depallet/types.hpp"
#include <vector>

namespace depallet {

struct PlannerConfig {
    float suction_cup_radius_m = 0.035f;   // Bán kính giác hút 35 mm
    float safety_margin_m = 0.015f;        // Lề an toàn va chạm 15 mm
    float wrist_cylinder_height_m = 0.15f; // Chiều cao vùng kiểm tra cổ tay robot
    float max_offset_ratio = 0.20f;        // Cho phép dời điểm hút tối đa 20% cạnh hộp
    float layer_z_tolerance_m = 0.025f;    // Độ chênh cao để xác định quan hệ đè/đỡ

    // Trọng số hàm chấm điểm ưu tiên S(i)
    float w_height = 0.45f;
    float w_area = 0.25f;
    float w_tilt = 0.15f;
    float w_neighbor = 0.15f;
};

class DepalletPlanner {
public:
    explicit DepalletPlanner(const PlannerConfig& config);

    // Xây Support Graph -> Chấm điểm -> Kiểm tra va chạm 3D -> Xuất thứ tự gắp
    std::vector<SuctionTarget> plan(const std::vector<Box3D>& boxes,
                                    const cv::Mat& depth_m,
                                    const CameraIntrinsics& intr) const;

private:
    PlannerConfig config_;

    bool checkSuctionCollision(const Eigen::Vector3f& grasp_pt,
                               const Eigen::Vector3f& normal,
                               int ignore_box_id,
                               const std::vector<Box3D>& all_boxes,
                               const cv::Mat& depth_m,
                               const CameraIntrinsics& intr) const;
};

} // namespace depallet
