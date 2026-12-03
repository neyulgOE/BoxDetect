#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <opencv2/core.hpp>
#include <cstdint>
#include <vector>

namespace depallet {

enum class MaskSource {
    AI_FUSED = 0,          // AI + Hình học 3D đồng thuận
    AI_COPLANAR_SPLIT = 1, // Mảng đồng phẳng được AI chẻ bằng boundary + center offset
    GEOMETRY_FALLBACK = 2  // AI bỏ sót / tắt AI -> Nhánh Hình học 3D tự động vớt lại
};

struct CameraIntrinsics {
    float fx = 615.0f;
    float fy = 615.0f;
    float cx = 320.0f;
    float cy = 240.0f;
    float depth_scale = 0.001f; // 1 unit = 1 mm -> 0.001 m
    int width = 640;
    int height = 480;
};

struct RGBDFrame {
    uint64_t frame_id = 0;
    double timestamp_sec = 0.0;
    cv::Mat rgb;   // CV_8UC3 (BGR/RGB)
    cv::Mat depth; // CV_16UC1 (đơn vị mm) hoặc CV_32FC1 (đơn vị m)
    CameraIntrinsics intrinsics;
};

struct InstanceMask {
    int id = -1;
    int class_id = 0;
    float confidence = 0.0f;
    MaskSource source = MaskSource::AI_FUSED;
    cv::Rect bbox;
    cv::Mat mask; // CV_8UC1 (0 hoặc 255), cùng kích thước ảnh gốc
};

struct PlaneModel {
    Eigen::Vector3f normal = Eigen::Vector3f(0.0f, 0.0f, -1.0f); // Hướng về phía camera
    float d = 0.0f;                                              // ax + by + cz + d = 0
    float inlier_ratio = 0.0f;
};

struct Box3D {
    int id = -1;
    float confidence = 0.0f;
    MaskSource source = MaskSource::AI_FUSED;

    // Kích thước vật lý (mét): length >= width
    float length_m = 0.0f;
    float width_m = 0.0f;
    float height_m = 0.0f;
    bool height_is_exact = false; // true nếu chạm sàn/pallet hoặc đã xác nhận tầng dưới

    // Tư thế 6DoF của tâm mặt trên (hệ tọa độ Camera)
    Eigen::Vector3f top_center = Eigen::Vector3f::Zero();
    Eigen::Quaternionf orientation = Eigen::Quaternionf::Identity();
    PlaneModel top_plane;

    // 4 đỉnh của mặt trên trong không gian 3D (dùng vẽ OBB & kiểm tra chồng lấn)
    std::vector<Eigen::Vector3f> top_corners_3d;
};

struct SuctionTarget {
    int box_id = -1;
    int pick_order = -1; // Thứ tự bóc tách: 1, 2, 3...
    float priority_score = 0.0f;

    Eigen::Vector3f grasp_point = Eigen::Vector3f::Zero(); // Có thể lệch tâm nếu phải né va chạm
    Eigen::Vector3f approach_normal = Eigen::Vector3f(0.0f, 0.0f, -1.0f);
    Eigen::Quaternionf tool_orientation = Eigen::Quaternionf::Identity();

    bool is_collision_free = false;
    bool used_offset_grasp = false;
};

struct PipelineMetrics {
    double normal_ms = 0.0;
    double onnx_ms = 0.0;
    double geo_seg_ms = 0.0;
    double fusion_ms = 0.0;
    double obb_ransac_ms = 0.0;
    double planner_ms = 0.0;
    double total_ms = 0.0;
};

struct PipelineOutput {
    uint64_t frame_id = 0;
    std::vector<InstanceMask> masks;
    std::vector<Box3D> boxes;
    std::vector<SuctionTarget> plan; // Đã sắp xếp theo thứ tự ưu tiên bóc tách
    PipelineMetrics metrics;
};

} // namespace depallet
