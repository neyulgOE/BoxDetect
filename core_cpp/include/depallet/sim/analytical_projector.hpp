#pragma once

#include "depallet/sim/pallet_packer.hpp"
#include "depallet/types.hpp"
#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <vector>

namespace depallet::sim {

struct SettledBoxState {
    int id = -1;
    float length_m = 0.0f;
    float width_m = 0.0f;
    float height_m = 0.0f;
    Eigen::Vector3f pos_world = Eigen::Vector3f::Zero();
    Eigen::Quaternionf quat_world = Eigen::Quaternionf::Identity();
    bool has_shiny_tape = false;
};

struct ProjectorConfig {
    float bevel_radius_m = 0.0025f;   // Vát mép gấp bìa carton ~2.5 mm
    float lid_bulge_max_m = 0.0018f;  // Độ phồng/lõm nhẹ nắp hộp
    float pallet_length_m = 1.20f;
    float pallet_width_m = 1.00f;
    float pallet_top_z_m = 0.14f;
};

struct ProjectedFrame {
    cv::Mat depth_clean_m;   // CV_32FC1
    cv::Mat top_instance_id; // CV_16UC1 (chỉ gán ID cho mặt đỉnh hộp)
    cv::Mat tape_mask;       // CV_8UC1
    PlaneModel floor_plane_cam;
};

class AnalyticalProjector {
public:
    explicit AnalyticalProjector(const ProjectorConfig& config = ProjectorConfig{});

    // Chiếu hình học 3D giải tích (0 ms OpenGL) từ trạng thái hộp MuJoCo đã ổn định
    ProjectedFrame project(const std::vector<SettledBoxState>& boxes,
                           const Eigen::Vector3f& cam_pos_world,
                           const Eigen::Matrix3f& R_world_cam_cv,
                           const CameraIntrinsics& intr,
                           uint32_t seed) const;

private:
    ProjectorConfig config_;
};

} // namespace depallet::sim
