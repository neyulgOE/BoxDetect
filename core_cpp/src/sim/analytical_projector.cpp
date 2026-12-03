#include "depallet/sim/analytical_projector.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

namespace depallet::sim {

namespace {

constexpr float kPi = 3.14159265358979323846f;

bool intersectRayAABB(const Eigen::Vector3f& orig,
                      const Eigen::Vector3f& dir,
                      const Eigen::Vector3f& half_ext,
                      float& t_hit) {
    float t_min = 0.0f;
    float t_max = std::numeric_limits<float>::infinity();
    for (int a = 0; a < 3; ++a) {
        const float d = dir[a];
        if (std::abs(d) < 1e-8f) {
            if (orig[a] < -half_ext[a] || orig[a] > half_ext[a]) return false;
        } else {
            const float inv_d = 1.0f / d;
            float t1 = (-half_ext[a] - orig[a]) * inv_d;
            float t2 = (half_ext[a] - orig[a]) * inv_d;
            if (t1 > t2) std::swap(t1, t2);
            t_min = std::max(t_min, t1);
            t_max = std::min(t_max, t2);
            if (t_min > t_max) return false;
        }
    }
    t_hit = t_min;
    return t_hit > 0.05f;
}

} // namespace

AnalyticalProjector::AnalyticalProjector(const ProjectorConfig& config)
    : config_(config) {}

ProjectedFrame AnalyticalProjector::project(const std::vector<SettledBoxState>& boxes,
                                            const Eigen::Vector3f& cam_pos_world,
                                            const Eigen::Matrix3f& R_world_cam_cv,
                                            const CameraIntrinsics& intr,
                                            uint32_t seed) const {
    ProjectedFrame out;
    const int W = intr.width;
    const int H = intr.height;

    out.depth_clean_m = cv::Mat(H, W, CV_32FC1, cv::Scalar(0.0f));
    out.top_instance_id = cv::Mat(H, W, CV_16UC1, cv::Scalar(0));
    out.tape_mask = cv::Mat(H, W, CV_8UC1, cv::Scalar(0));

    const Eigen::Matrix3f R_cam_world = R_world_cam_cv.transpose();
    // Mặt phẳng pallet trong hệ tọa độ Camera: n_world = (0, 0, 1)
    const Eigen::Vector3f n_pallet_cam = (R_cam_world * Eigen::Vector3f(0.0f, 0.0f, 1.0f)).normalized();
    const Eigen::Vector3f p_pallet_cam =
        R_cam_world * (Eigen::Vector3f(0.0f, 0.0f, config_.pallet_top_z_m) - cam_pos_world);
    out.floor_plane_cam.normal = (n_pallet_cam.z() > 0.0f) ? -n_pallet_cam : n_pallet_cam;
    out.floor_plane_cam.d = -out.floor_plane_cam.normal.dot(p_pallet_cam);
    out.floor_plane_cam.inlier_ratio = 1.0f;

    const float inv_fx = 1.0f / intr.fx;
    const float inv_fy = 1.0f / intr.fy;
    const float half_pl = 0.5f * config_.pallet_length_m;
    const float half_pw = 0.5f * config_.pallet_width_m;

    // 1. Chiếu mặt sàn xưởng (z=0) và mặt pallet (z=pallet_top_z_m)
    for (int v = 0; v < H; ++v) {
        const float y_n = (static_cast<float>(v) - intr.cy) * inv_fy;
        float* d_row = out.depth_clean_m.ptr<float>(v);
        for (int u = 0; u < W; ++u) {
            const float x_n = (static_cast<float>(u) - intr.cx) * inv_fx;
            const Eigen::Vector3f dir_w = R_world_cam_cv * Eigen::Vector3f(x_n, y_n, 1.0f);
            if (std::abs(dir_w.z()) < 1e-6f) continue;

            // Sàn xưởng z = 0
            float best_z = (0.0f - cam_pos_world.z()) / dir_w.z();
            if (best_z <= 0.1f) best_z = 5.0f;

            // Mặt pallet z = pallet_top_z_m
            const float t_pal = (config_.pallet_top_z_m - cam_pos_world.z()) / dir_w.z();
            if (t_pal > 0.1f && t_pal < best_z) {
                const float wx = cam_pos_world.x() + t_pal * dir_w.x();
                const float wy = cam_pos_world.y() + t_pal * dir_w.y();
                if (std::abs(wx) <= half_pl && std::abs(wy) <= half_pw) {
                    best_z = t_pal;
                }
            }
            d_row[u] = best_z;
        }
    }

    // 2. Chiếu từng hộp 3D trong vùng bounding box 2D chặt (tight ROI)
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    for (const auto& box : boxes) {
        const Eigen::Matrix3f R_box = box.quat_world.toRotationMatrix();
        const Eigen::Matrix3f R_box_T = R_box.transpose();
        const Eigen::Vector3f half_ext(0.5f * box.length_m, 0.5f * box.width_m, 0.5f * box.height_m);

        // Chiếu 8 đỉnh hộp để lấy ROI 2D trên ảnh
        int u_min = W - 1, u_max = 0, v_min = H - 1, v_max = 0;
        bool any_in_front = false;
        for (int sx : {-1, 1}) {
            for (int sy : {-1, 1}) {
                for (int sz : {-1, 1}) {
                    const Eigen::Vector3f p_loc(sx * half_ext.x(), sy * half_ext.y(), sz * half_ext.z());
                    const Eigen::Vector3f p_w = box.pos_world + R_box * p_loc;
                    const Eigen::Vector3f p_c = R_cam_world * (p_w - cam_pos_world);
                    if (p_c.z() <= 0.10f) continue;
                    any_in_front = true;
                    const int pu = static_cast<int>(std::round(p_c.x() * intr.fx / p_c.z() + intr.cx));
                    const int pv = static_cast<int>(std::round(p_c.y() * intr.fy / p_c.z() + intr.cy));
                    u_min = std::min(u_min, pu);
                    u_max = std::max(u_max, pu);
                    v_min = std::min(v_min, pv);
                    v_max = std::max(v_max, pv);
                }
            }
        }
        if (!any_in_front) continue;

        u_min = std::max(0, u_min - 2);
        u_max = std::min(W - 1, u_max + 2);
        v_min = std::max(0, v_min - 2);
        v_max = std::min(H - 1, v_max + 2);
        if (u_min > u_max || v_min > v_max) continue;

        const Eigen::Vector3f orig_loc = R_box_T * (cam_pos_world - box.pos_world);
        const float r_bevel = config_.bevel_radius_m * (0.7f + 0.6f * u01(rng));
        const float bulge_amp = config_.lid_bulge_max_m * (u01(rng) * 2.0f - 1.0f);

        for (int v = v_min; v <= v_max; ++v) {
            const float y_n = (static_cast<float>(v) - intr.cy) * inv_fy;
            float* d_row = out.depth_clean_m.ptr<float>(v);
            uint16_t* m_row = out.top_instance_id.ptr<uint16_t>(v);
            uint8_t* t_row = out.tape_mask.ptr<uint8_t>(v);

            for (int u = u_min; u <= u_max; ++u) {
                const float x_n = (static_cast<float>(u) - intr.cx) * inv_fx;
                const Eigen::Vector3f dir_w = R_world_cam_cv * Eigen::Vector3f(x_n, y_n, 1.0f);
                const Eigen::Vector3f dir_loc = R_box_T * dir_w;

                float t_hit = 0.0f;
                if (!intersectRayAABB(orig_loc, dir_loc, half_ext, t_hit)) continue;
                if (t_hit >= d_row[u] && d_row[u] > 0.05f) continue;

                const Eigen::Vector3f q = orig_loc + t_hit * dir_loc;
                float z_final = t_hit;

                // Kiểm tra có phải mặt trên của hộp hay vách bên
                const bool is_top_face = (q.z() > half_ext.z() - 0.005f);
                if (is_top_face) {
                    // Mô hình hóa mép vát bìa carton (tạo rãnh chữ V khi 2 hộp xếp khít 0 mm)
                    const float dx_edge = half_ext.x() - std::abs(q.x());
                    const float dy_edge = half_ext.y() - std::abs(q.y());
                    const float d_edge = std::min(dx_edge, dy_edge);
                    if (d_edge < r_bevel) {
                        const float d = r_bevel - std::max(0.0f, d_edge);
                        const float drop = r_bevel - std::sqrt(std::max(0.0f, r_bevel * r_bevel - d * d));
                        z_final += drop;
                    }
                    // Độ phồng nhẹ nắp hộp
                    const float nx = q.x() / std::max(0.01f, half_ext.x());
                    const float ny = q.y() / std::max(0.01f, half_ext.y());
                    const float bulge = bulge_amp * std::cos(0.5f * kPi * nx) * std::cos(0.5f * kPi * ny);
                    z_final -= bulge;

                    m_row[u] = static_cast<uint16_t>(box.id);
                    if (box.has_shiny_tape && std::abs(q.y()) < 0.024f) {
                        t_row[u] = 255;
                    }
                } else {
                    // Vách đứng không gán làm top_instance_id
                    m_row[u] = 0;
                    t_row[u] = 0;
                }

                d_row[u] = z_final;
            }
        }
    }

    return out;
}

} // namespace depallet::sim
