#include "depallet/sim/mujoco_physics_env.hpp"

#include <mujoco/mujoco.h>
#include <algorithm>
#include <cmath>
#include <iostream>

namespace depallet::sim {

struct MuJoCoPhysicsEnv::Impl {
    mjModel* m = nullptr;
    mjData* d = nullptr;
    SceneLayout layout;

    void freeModel() {
        if (d) { mj_deleteData(d); d = nullptr; }
        if (m) { mj_deleteModel(m); m = nullptr; }
    }

    ~Impl() { freeModel(); }
};

MuJoCoPhysicsEnv::MuJoCoPhysicsEnv() : impl_(std::make_unique<Impl>()) {}
MuJoCoPhysicsEnv::~MuJoCoPhysicsEnv() = default;

bool MuJoCoPhysicsEnv::loadAndSettle(const std::string& mjcf_xml,
                                     const SceneLayout& layout,
                                     double settle_time_sec) {
    impl_->freeModel();
    impl_->layout = layout;

    mjVFS vfs;
    mj_defaultVFS(&vfs);
    const char* fname = "scene.xml";
    mj_addBufferVFS(&vfs, fname, mjcf_xml.data(), static_cast<int>(mjcf_xml.size()));

    char err[1024] = {0};
    impl_->m = mj_loadXML(fname, &vfs, err, sizeof(err));
    mj_deleteVFS(&vfs);

    if (!impl_->m) {
        std::cerr << "[MuJoCoPhysicsEnv] mj_loadXML error: " << err << "\n";
        return false;
    }

    impl_->d = mj_makeData(impl_->m);
    const int steps = std::max(1, static_cast<int>(settle_time_sec / impl_->m->opt.timestep));
    for (int i = 0; i < steps; ++i) {
        mj_step(impl_->m, impl_->d);
    }
    mj_forward(impl_->m, impl_->d);
    return true;
}

std::vector<SettledBoxState> MuJoCoPhysicsEnv::getSettledBoxes() const {
    std::vector<SettledBoxState> out;
    if (!impl_->m || !impl_->d) return out;

    out.reserve(impl_->layout.boxes.size());
    for (const auto& b : impl_->layout.boxes) {
        const int bid = mj_name2id(impl_->m, mjOBJ_BODY, ("box_" + std::to_string(b.id)).c_str());
        if (bid < 0) continue;

        SettledBoxState st;
        st.id = b.id;
        st.length_m = b.length_m;
        st.width_m = b.width_m;
        st.height_m = b.height_m;
        st.has_shiny_tape = b.has_shiny_tape;
        st.pos_world = Eigen::Vector3f(static_cast<float>(impl_->d->xpos[3 * bid + 0]),
                                       static_cast<float>(impl_->d->xpos[3 * bid + 1]),
                                       static_cast<float>(impl_->d->xpos[3 * bid + 2]));
        st.quat_world = Eigen::Quaternionf(static_cast<float>(impl_->d->xquat[4 * bid + 0]),
                                           static_cast<float>(impl_->d->xquat[4 * bid + 1]),
                                           static_cast<float>(impl_->d->xquat[4 * bid + 2]),
                                           static_cast<float>(impl_->d->xquat[4 * bid + 3]));
        out.push_back(st);
    }
    return out;
}

void MuJoCoPhysicsEnv::getCameraPoseCV(const std::string& camera_name,
                                       Eigen::Vector3f& cam_pos_world,
                                       Eigen::Matrix3f& R_world_cam_cv) const {
    cam_pos_world = Eigen::Vector3f::Zero();
    R_world_cam_cv = Eigen::Matrix3f::Identity();
    if (!impl_->m || !impl_->d) return;

    const int cid = std::max(0, mj_name2id(impl_->m, mjOBJ_CAMERA, camera_name.c_str()));
    cam_pos_world = Eigen::Vector3f(static_cast<float>(impl_->d->cam_xpos[3 * cid + 0]),
                                    static_cast<float>(impl_->d->cam_xpos[3 * cid + 1]),
                                    static_cast<float>(impl_->d->cam_xpos[3 * cid + 2]));
    Eigen::Matrix3f R_gl;
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            R_gl(r, c) = static_cast<float>(impl_->d->cam_xmat[9 * cid + 3 * r + c]);
        }
    }
    Eigen::Matrix3f gl_to_cv = Eigen::Matrix3f::Identity();
    gl_to_cv(1, 1) = -1.0f;
    gl_to_cv(2, 2) = -1.0f;
    R_world_cam_cv = R_gl * gl_to_cv;
}

bool MuJoCoPhysicsEnv::executeSuctionPick(const SuctionTarget& target,
                                          const std::string& camera_name,
                                          int& picked_box_id,
                                          bool& had_collision) {
    picked_box_id = -1;
    had_collision = false;
    if (!impl_->m || !impl_->d) return false;

    Eigen::Vector3f cam_pos;
    Eigen::Matrix3f R_world_cam;
    getCameraPoseCV(camera_name, cam_pos, R_world_cam);
    const Eigen::Vector3f grasp_world = cam_pos + R_world_cam * target.grasp_point;

    float best_dist = 1e9f;
    int best_body_id = -1;
    for (const auto& b : impl_->layout.boxes) {
        const int bid = mj_name2id(impl_->m, mjOBJ_BODY, ("box_" + std::to_string(b.id)).c_str());
        if (bid < 0) continue;
        const Eigen::Vector3f b_pos(static_cast<float>(impl_->d->xpos[3 * bid + 0]),
                                    static_cast<float>(impl_->d->xpos[3 * bid + 1]),
                                    static_cast<float>(impl_->d->xpos[3 * bid + 2]));
        // Bỏ qua các hộp đã bị nhấc ra băng tải xả hàng
        if (std::abs(b_pos.x()) > 1.5f || std::abs(b_pos.y()) > 1.5f) continue;

        const Eigen::Quaternionf b_quat(static_cast<float>(impl_->d->xquat[4 * bid + 0]),
                                        static_cast<float>(impl_->d->xquat[4 * bid + 1]),
                                        static_cast<float>(impl_->d->xquat[4 * bid + 2]),
                                        static_cast<float>(impl_->d->xquat[4 * bid + 3]));
        const Eigen::Matrix3f R_box = b_quat.toRotationMatrix();
        const Eigen::Vector3f loc = R_box.transpose() * (grasp_world - b_pos);
        const Eigen::Vector3f half_ext(0.5f * b.length_m, 0.5f * b.width_m, 0.5f * b.height_m);

        // Tìm trục cục bộ hướng lên trên (+Z world) nhất để hỗ trợ hộp bị lật nghiêng / nằm ngang
        int up_axis = 2;
        float max_abs_z = std::abs(R_box(2, 2));
        for (int k = 0; k < 2; ++k) {
            const float az = std::abs(R_box(2, k));
            if (az > max_abs_z) {
                max_abs_z = az;
                up_axis = k;
            }
        }
        const float up_sign = (R_box(2, up_axis) >= 0.0f) ? 1.0f : -1.0f;
        const int a1 = (up_axis + 1) % 3;
        const int a2 = (up_axis + 2) % 3;

        const bool on_upward_face =
            (std::abs(loc[a1]) <= half_ext[a1] + 0.025f) &&
            (std::abs(loc[a2]) <= half_ext[a2] + 0.025f) &&
            (std::abs(loc[up_axis] - up_sign * half_ext[up_axis]) <= 0.045f);

        if (on_upward_face) {
            const float dist = std::hypot(loc[a1], loc[a2]);
            if (dist < best_dist) {
                best_dist = dist;
                picked_box_id = b.id;
                best_body_id = bid;
            }
        }
    }
    if (best_body_id < 0) return false;

    const int mocap_body = mj_name2id(impl_->m, mjOBJ_BODY, "suction_head");
    if (mocap_body >= 0 && impl_->m->body_mocapid[mocap_body] >= 0) {
        const int mid = impl_->m->body_mocapid[mocap_body];
        impl_->d->mocap_pos[3 * mid + 0] = grasp_world.x();
        impl_->d->mocap_pos[3 * mid + 1] = grasp_world.y();
        impl_->d->mocap_pos[3 * mid + 2] = grasp_world.z() + 0.020;
        mj_forward(impl_->m, impl_->d);

        for (int c = 0; c < impl_->d->ncon; ++c) {
            const mjContact& con = impl_->d->contact[c];
            const int b1 = impl_->m->geom_bodyid[con.geom1];
            const int b2 = impl_->m->geom_bodyid[con.geom2];
            if ((b1 == mocap_body && b2 != best_body_id) ||
                (b2 == mocap_body && b1 != best_body_id)) {
                had_collision = true;
                break;
            }
        }
        impl_->d->mocap_pos[3 * mid + 2] = 1.0;
    }
    if (had_collision) return false;

    const int jid = impl_->m->body_jntadr[best_body_id];
    const int qadr = impl_->m->jnt_qposadr[jid];
    impl_->d->qpos[qadr + 0] = 5.0 + 0.5 * picked_box_id;
    impl_->d->qpos[qadr + 1] = 0.0;
    impl_->d->qpos[qadr + 2] = 0.2;

    for (int i = 0; i < 120; ++i) {
        mj_step(impl_->m, impl_->d);
    }
    return true;
}

int MuJoCoPhysicsEnv::countRemainingBoxesOnPallet(float pallet_top_z_m) const {
    if (!impl_->m || !impl_->d) return 0;
    int count = 0;
    for (const auto& b : impl_->layout.boxes) {
        const int bid = mj_name2id(impl_->m, mjOBJ_BODY, ("box_" + std::to_string(b.id)).c_str());
        if (bid < 0) continue;
        const double x = impl_->d->xpos[3 * bid + 0];
        const double y = impl_->d->xpos[3 * bid + 1];
        const double z = impl_->d->xpos[3 * bid + 2];
        if (std::abs(x) < 0.8 && std::abs(y) < 0.7 && z > pallet_top_z_m * 0.5) {
            count++;
        }
    }
    return count;
}

} // namespace depallet::sim
