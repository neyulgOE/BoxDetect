#pragma once

#include "depallet/sim/pallet_packer.hpp"
#include "depallet/types.hpp"
#include <opencv2/core.hpp>
#include <memory>
#include <string>
#include <vector>

namespace depallet::sim {

struct BoxGroundTruth {
    int id = 0;
    float length_m = 0.0f;
    float width_m = 0.0f;
    float height_m = 0.0f;
    Eigen::Vector3f pos_world = Eigen::Vector3f::Zero();
    Eigen::Quaternionf quat_world = Eigen::Quaternionf::Identity();
    Eigen::Vector3f pos_cam = Eigen::Vector3f::Zero();
    Eigen::Quaternionf quat_cam = Eigen::Quaternionf::Identity();
    int visible_pixels = 0;
};

struct RenderedScene {
    cv::Mat rgb;             // CV_8UC3 (BGR)
    cv::Mat depth_clean_m;   // CV_32FC1 (mét)
    cv::Mat instance_mask;   // CV_16UC1 (0 = nền/pallet, box.id = hộp tương ứng)
    cv::Mat tape_mask;       // CV_8UC1 (255 tại vùng băng keo bóng)
    CameraIntrinsics intrinsics;
    std::vector<BoxGroundTruth> ground_truth;
};

class MuJoCoSimEnv {
public:
    MuJoCoSimEnv(int width = 640, int height = 480);
    ~MuJoCoSimEnv();

    MuJoCoSimEnv(const MuJoCoSimEnv&) = delete;
    MuJoCoSimEnv& operator=(const MuJoCoSimEnv&) = delete;

    // Nạp cảnh từ chuỗi XML MJCF và thả rơi ổn định vật lý trong settle_time_sec giây
    bool loadSceneXml(const std::string& mjcf_xml,
                      const SceneLayout& layout,
                      double settle_time_sec = 0.6);

    // Render ảnh RGB, Depth sạch (mét), Instance Mask và xuất Ground Truth 6DoF
    RenderedScene renderTopDown(const std::string& camera_name = "d435if_cam");

    // Chế độ Closed-Loop: Di chuyển đầu giác hút tới điểm gắp (tọa độ Camera),
    // kiểm tra va chạm, nhấc hộp ra khỏi pallet. Trả về true nếu nhấc thành công không đổ hàng.
    bool executeSuctionPick(const SuctionTarget& target,
                            int& picked_box_id,
                            bool& had_collision);

    // Đếm số hộp còn lại trên pallet
    int countRemainingBoxesOnPallet(float pallet_top_z_m = 0.14f) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace depallet::sim
