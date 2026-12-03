#pragma once

#include "depallet/sim/analytical_projector.hpp"
#include "depallet/sim/pallet_packer.hpp"
#include "depallet/types.hpp"
#include <Eigen/Dense>
#include <memory>
#include <string>
#include <vector>

namespace depallet::sim {

class MuJoCoPhysicsEnv {
public:
    MuJoCoPhysicsEnv();
    ~MuJoCoPhysicsEnv();

    // Nạp XML MJCF từ RAM (mjVFS) và chạy mj_step cho các hộp ổn định (không cần OpenGL)
    bool loadAndSettle(const std::string& mjcf_xml,
                       const SceneLayout& layout,
                       double settle_time_sec = 0.50);

    // Lấy trạng thái 3D các hộp sau khi rơi ổn định
    std::vector<SettledBoxState> getSettledBoxes() const;

    // Lấy tư thế camera (pos_world, R_world_cam theo chuẩn OpenCV: +Z forward, +Y down)
    void getCameraPoseCV(const std::string& camera_name,
                         Eigen::Vector3f& cam_pos_world,
                         Eigen::Matrix3f& R_world_cam_cv) const;

    // Kiểm tra va chạm và thực thi gắp hộp bằng mocap suction_head trong vòng lặp kín
    bool executeSuctionPick(const SuctionTarget& target,
                            const std::string& camera_name,
                            int& picked_box_id,
                            bool& had_collision);

    int countRemainingBoxesOnPallet(float pallet_top_z_m = 0.14f) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace depallet::sim
