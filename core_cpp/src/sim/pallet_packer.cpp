#include "depallet/sim/pallet_packer.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <random>
#include <sstream>

namespace depallet::sim {

namespace {
constexpr float kPi = 3.14159265358979323846f;

Eigen::Quaternionf yawQuat(float yaw_rad) {
    return Eigen::Quaternionf(Eigen::AngleAxisf(yaw_rad, Eigen::Vector3f::UnitZ()));
}

void assignCartonAppearance(SimBoxSpec& box, std::mt19937& rng) {
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    const float p = u01(rng);
    if (p < 0.65f) {
        // Bìa carton nâu kraft (phổ biến nhất)
        box.carton_rgb = {0.55f + 0.14f * u01(rng),
                          0.42f + 0.12f * u01(rng),
                          0.28f + 0.10f * u01(rng)};
    } else if (p < 0.85f) {
        // Bìa carton trắng / xám nhạt
        const float v = 0.78f + 0.16f * u01(rng);
        box.carton_rgb = {v, v - 0.02f * u01(rng), v - 0.04f * u01(rng)};
    } else {
        // Bìa carton vàng nhạt
        box.carton_rgb = {0.72f + 0.10f * u01(rng),
                          0.62f + 0.10f * u01(rng),
                          0.42f + 0.08f * u01(rng)};
    }
    box.roughness = 0.55f + 0.35f * u01(rng);
    box.has_shiny_tape = (u01(rng) < 0.85f);
    box.has_shipping_label = (u01(rng) < 0.75f);
    if (u01(rng) < 0.5f) {
        // Băng keo trong phản quang
        box.tape_rgb = {0.88f, 0.88f, 0.86f};
    } else {
        // Băng keo vàng đục
        box.tape_rgb = {0.80f, 0.66f, 0.32f};
    }
}
} // namespace

std::string toString(ScenarioType scenario) {
    switch (scenario) {
        case ScenarioType::HomogeneousZeroGap: return "homogeneous_zero_gap";
        case ScenarioType::MixedSkuLayered:    return "mixed_sku_layered";
        case ScenarioType::UnstructuredTilted: return "unstructured_tilted";
    }
    return "unknown";
}

PalletPacker::PalletPacker(const PalletConfig& config) : config_(config) {}

SceneLayout PalletPacker::generateLayout(ScenarioType scenario, int num_layers, uint32_t seed) const {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    SceneLayout layout;
    layout.scenario = scenario;
    layout.seed = seed;

    // Nhiễu vị trí & góc nghiêng nhẹ cho camera top-down
    const float cam_z = config_.camera_height_min_m +
                        u01(rng) * (config_.camera_height_max_m - config_.camera_height_min_m);
    layout.camera_pos_world = Eigen::Vector3f(
        (u01(rng) - 0.5f) * 0.08f,
        (u01(rng) - 0.5f) * 0.08f,
        cam_z
    );
    layout.camera_euler_deg = Eigen::Vector3f(
        (u01(rng) - 0.5f) * 2.0f * config_.camera_tilt_deg_max,
        (u01(rng) - 0.5f) * 2.0f * config_.camera_tilt_deg_max,
        (u01(rng) - 0.5f) * 6.0f
    );

    const float usable_x = config_.pallet_length_m * 0.90f;
    const float usable_y = config_.pallet_width_m * 0.90f;
    int next_id = 1;
    float current_z = config_.pallet_top_z_m;

    if (scenario == ScenarioType::HomogeneousZeroGap) {
        // 1. Các hộp đồng kích thước xếp khít 0 - 2 mm
        const float box_l = 0.24f + 0.14f * u01(rng);
        const float box_w = 0.18f + 0.10f * u01(rng);
        const float box_h = 0.12f + 0.08f * u01(rng);
        const float gap = 0.0005f + 0.0015f * u01(rng); // 0.5 - 2.0 mm

        const int nx = std::max(1, static_cast<int>(std::floor((usable_x + gap) / (box_l + gap))));
        const int ny = std::max(1, static_cast<int>(std::floor((usable_y + gap) / (box_w + gap))));
        const float grid_x = nx * box_l + (nx - 1) * gap;
        const float grid_y = ny * box_w + (ny - 1) * gap;

        for (int layer = 0; layer < num_layers; ++layer) {
            const float z_center = current_z + 0.5f * box_h + config_.drop_clearance_m;
            for (int ix = 0; ix < nx; ++ix) {
                for (int iy = 0; iy < ny; ++iy) {
                    // Tầng trên có thể bớt ngẫu nhiên 1 vài hộp để tạo bậc thang
                    if (layer == num_layers - 1 && u01(rng) < 0.20f) continue;

                    SimBoxSpec b;
                    b.id = next_id++;
                    b.length_m = box_l;
                    b.width_m = box_w;
                    b.height_m = box_h;
                    b.layer_index = layer;

                    const float cx = -0.5f * grid_x + (ix + 0.5f) * box_l + ix * gap;
                    const float cy = -0.5f * grid_y + (iy + 0.5f) * box_w + iy * gap;
                    b.init_pos_world = Eigen::Vector3f(cx, cy, z_center);
                    b.init_quat_world = yawQuat((u01(rng) - 0.5f) * 0.015f);
                    assignCartonAppearance(b, rng);
                    layout.boxes.push_back(b);
                }
            }
            current_z += box_h;
        }
    } else if (scenario == ScenarioType::MixedSkuLayered) {
        // 2. Xếp đa kích thước theo từng tầng (2D Shelf Bin Packing)
        for (int layer = 0; layer < num_layers; ++layer) {
            const float layer_h = 0.11f + 0.09f * u01(rng);
            const float z_center = current_z + 0.5f * layer_h + config_.drop_clearance_m;

            float cursor_y = -0.5f * usable_y;
            while (cursor_y + 0.18f <= 0.5f * usable_y) {
                const float row_depth = std::min(0.18f + 0.14f * u01(rng),
                                                 0.5f * usable_y - cursor_y);
                float cursor_x = -0.5f * usable_x;
                while (cursor_x + 0.18f <= 0.5f * usable_x) {
                    const float box_l = std::min(0.18f + 0.18f * u01(rng),
                                                 0.5f * usable_x - cursor_x);
                    const float box_w = row_depth * (0.88f + 0.10f * u01(rng));
                    const float gap_x = 0.002f + 0.010f * u01(rng);

                    if (layer > 0 && u01(rng) < 0.25f) {
                        cursor_x += box_l + gap_x;
                        continue;
                    }

                    SimBoxSpec b;
                    b.id = next_id++;
                    b.length_m = std::max(box_l, box_w);
                    b.width_m = std::min(box_l, box_w);
                    b.height_m = layer_h;
                    b.layer_index = layer;

                    const float yaw = (box_w > box_l) ? (0.5f * kPi) : 0.0f;
                    b.init_pos_world = Eigen::Vector3f(
                        cursor_x + 0.5f * box_l,
                        cursor_y + 0.5f * row_depth,
                        z_center
                    );
                    b.init_quat_world = yawQuat(yaw + (u01(rng) - 0.5f) * 0.03f);
                    assignCartonAppearance(b, rng);
                    layout.boxes.push_back(b);

                    cursor_x += box_l + gap_x;
                }
                cursor_y += row_depth + 0.003f + 0.008f * u01(rng);
            }
            current_z += layer_h;
        }
    } else {
        // 3. Unstructured / Tilted: xếp so le, xoay lệch góc tự do
        for (int layer = 0; layer < num_layers; ++layer) {
            const float layer_h = 0.12f + 0.07f * u01(rng);
            const float z_center = current_z + 0.5f * layer_h + config_.drop_clearance_m;
            const int target_boxes = (layer == 0) ? 6 : 4;

            std::vector<std::pair<Eigen::Vector2f, float>> placed_circles;
            for (int attempt = 0; attempt < 80 && static_cast<int>(placed_circles.size()) < target_boxes; ++attempt) {
                const float bl = 0.20f + 0.14f * u01(rng);
                const float bw = 0.16f + 0.10f * u01(rng);
                const float radius = 0.5f * std::hypot(bl, bw) + 0.006f;

                const float cx = (u01(rng) - 0.5f) * (usable_x - 2.0f * radius);
                const float cy = (u01(rng) - 0.5f) * (usable_y - 2.0f * radius);
                const Eigen::Vector2f c(cx, cy);

                bool overlaps = false;
                for (const auto& [pc, pr] : placed_circles) {
                    if ((c - pc).norm() < (radius + pr)) {
                        overlaps = true;
                        break;
                    }
                }
                if (overlaps) continue;

                placed_circles.emplace_back(c, radius);

                SimBoxSpec b;
                b.id = next_id++;
                b.length_m = std::max(bl, bw);
                b.width_m = std::min(bl, bw);
                b.height_m = layer_h;
                b.layer_index = layer;
                b.init_pos_world = Eigen::Vector3f(cx, cy, z_center);

                // Xoay tự do trong mặt phẳng XY + nghiêng nhẹ roll/pitch
                const float yaw = (u01(rng) - 0.5f) * kPi;
                const float roll = (u01(rng) - 0.5f) * 0.04f;
                const float pitch = (u01(rng) - 0.5f) * 0.04f;
                b.init_quat_world =
                    Eigen::AngleAxisf(yaw, Eigen::Vector3f::UnitZ()) *
                    Eigen::AngleAxisf(pitch, Eigen::Vector3f::UnitY()) *
                    Eigen::AngleAxisf(roll, Eigen::Vector3f::UnitX());
                assignCartonAppearance(b, rng);
                layout.boxes.push_back(b);
            }
            current_z += layer_h;
        }
    }

    return layout;
}

std::string PalletPacker::buildMjcfXml(const SceneLayout& layout, bool include_suction_rig) const {
    std::mt19937 rng(layout.seed ^ 0x9e3779b9u);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);

    std::ostringstream xml;
    xml << std::fixed << std::setprecision(4);

    xml << "<mujoco model=\"depalletizing_scene\">\n";
    xml << "  <compiler angle=\"degree\" coordinate=\"local\"/>\n";
    xml << "  <option timestep=\"0.002\" gravity=\"0 0 -9.81\" integrator=\"implicitfast\"/>\n";
    xml << "  <visual>\n";
    xml << "    <global offwidth=\"640\" offheight=\"480\"/>\n";
    xml << "    <map znear=\"0.10\" zfar=\"4.0\"/>\n";
    xml << "  </visual>\n";

    xml << "  <asset>\n";
    xml << "    <texture name=\"grid_tex\" type=\"2d\" builtin=\"checker\" rgb1=\"0.22 0.24 0.26\" "
           "rgb2=\"0.26 0.28 0.30\" width=\"512\" height=\"512\"/>\n";
    xml << "    <material name=\"floor_mat\" texture=\"grid_tex\" texrepeat=\"6 6\" reflectance=\"0.05\"/>\n";
    xml << "    <material name=\"pallet_mat\" rgba=\"0.46 0.34 0.22 1\" roughness=\"0.85\"/>\n";
    xml << "    <material name=\"label_mat\" rgba=\"0.95 0.95 0.94 1\" roughness=\"0.4\"/>\n";
    for (const auto& b : layout.boxes) {
        xml << "    <material name=\"box_mat_" << b.id << "\" rgba=\""
            << b.carton_rgb[0] << " " << b.carton_rgb[1] << " " << b.carton_rgb[2]
            << " 1\" roughness=\"" << b.roughness << "\" specular=\"0.12\"/>\n";
        if (b.has_shiny_tape) {
            xml << "    <material name=\"tape_mat_" << b.id << "\" rgba=\""
                << b.tape_rgb[0] << " " << b.tape_rgb[1] << " " << b.tape_rgb[2]
                << " 0.85\" roughness=\"0.08\" specular=\"0.85\" shininess=\"0.9\"/>\n";
        }
    }
    xml << "  </asset>\n";

    xml << "  <worldbody>\n";
    // Ánh sáng ngẫu nhiên (mô phỏng đèn xưởng gây chói trên băng keo)
    const float lx1 = (u01(rng) - 0.5f) * 1.4f;
    const float ly1 = (u01(rng) - 0.5f) * 1.4f;
    const float diff = 0.65f + 0.30f * u01(rng);
    xml << "    <light name=\"overhead_main\" pos=\"" << lx1 << " " << ly1 << " 2.6\" "
        << "dir=\"" << (-lx1 * 0.25f) << " " << (-ly1 * 0.25f) << " -1\" "
        << "diffuse=\"" << diff << " " << diff << " " << diff << "\" specular=\"0.45 0.45 0.45\"/>\n";
    xml << "    <light name=\"ambient_fill\" pos=\"-0.8 0.9 2.2\" dir=\"0.3 -0.3 -1\" "
        << "diffuse=\"0.35 0.35 0.38\" specular=\"0.15 0.15 0.15\"/>\n";

    // Camera top-down giả lập D435if thực tế (FOV dọc 43.04 deg tương ứng 640x480, fy=608.13)
    xml << "    <camera name=\"d435if_cam\" pos=\""
        << layout.camera_pos_world.x() << " "
        << layout.camera_pos_world.y() << " "
        << layout.camera_pos_world.z() << "\" euler=\""
        << layout.camera_euler_deg.x() << " "
        << layout.camera_euler_deg.y() << " "
        << layout.camera_euler_deg.z() << "\" fovy=\"43.04\"/>\n";

    // Sàn xưởng và mặt pallet
    xml << "    <geom name=\"workshop_floor\" type=\"plane\" size=\"3 3 0.05\" material=\"floor_mat\"/>\n";
    xml << "    <body name=\"pallet\" pos=\"0 0 " << (0.5f * config_.pallet_top_z_m) << "\">\n";
    xml << "      <geom name=\"pallet_geom\" type=\"box\" size=\""
        << (0.5f * config_.pallet_length_m) << " "
        << (0.5f * config_.pallet_width_m) << " "
        << (0.5f * config_.pallet_top_z_m)
        << "\" material=\"pallet_mat\" friction=\"0.9 0.005 0.0001\"/>\n";
    xml << "    </body>\n";

    // Sinh danh sách hộp carton (freejoint + băng keo + tem vận đơn)
    for (const auto& b : layout.boxes) {
        const float hx = 0.5f * b.length_m;
        const float hy = 0.5f * b.width_m;
        const float hz = 0.5f * b.height_m;
        const float friction = 0.65f + 0.35f * u01(rng);

        xml << "    <body name=\"box_" << b.id << "\" pos=\""
            << b.init_pos_world.x() << " "
            << b.init_pos_world.y() << " "
            << b.init_pos_world.z() << "\" quat=\""
            << b.init_quat_world.w() << " "
            << b.init_quat_world.x() << " "
            << b.init_quat_world.y() << " "
            << b.init_quat_world.z() << "\">\n";
        xml << "      <freejoint name=\"box_joint_" << b.id << "\"/>\n";
        xml << "      <geom name=\"box_geom_" << b.id << "\" type=\"box\" size=\""
            << hx << " " << hy << " " << hz << "\" mass=\"" << (1.5f + 2.5f * u01(rng))
            << "\" material=\"box_mat_" << b.id << "\" friction=\"" << friction << " 0.005 0.0001\"/>\n";

        // Dải băng keo bóng chạy dọc giữa mặt nắp hộp (visual-only, contype=0)
        if (b.has_shiny_tape) {
            xml << "      <geom name=\"tape_geom_" << b.id << "\" type=\"box\" pos=\"0 0 "
                << (hz + 0.0004f) << "\" size=\"" << (hx * 0.98f) << " 0.024 0.0003\" "
                << "material=\"tape_mat_" << b.id << "\" contype=\"0\" conaffinity=\"0\"/>\n";
        }

        // Tem vận đơn trắng lệch góc
        if (b.has_shipping_label) {
            const float lx = (u01(rng) > 0.5f ? 0.35f : -0.35f) * hx;
            const float ly = (u01(rng) > 0.5f ? 0.35f : -0.35f) * hy;
            xml << "      <geom name=\"label_geom_" << b.id << "\" type=\"box\" pos=\""
                << lx << " " << ly << " " << (hz + 0.0005f) << "\" size=\""
                << std::min(0.05f, hx * 0.35f) << " " << std::min(0.035f, hy * 0.35f)
                << " 0.0002\" material=\"label_mat\" contype=\"0\" conaffinity=\"0\"/>\n";
        }
        xml << "    </body>\n";
    }

    // Đầu giác hút chân không (mocap body dùng trong chế độ kiểm thử vòng lặp kín)
    if (include_suction_rig) {
        xml << "    <body name=\"suction_head\" mocap=\"true\" pos=\"0 0 1.0\">\n";
        xml << "      <geom name=\"suction_cup_geom\" type=\"cylinder\" size=\"0.035 0.015\" "
               "rgba=\"0.15 0.55 0.90 0.85\" contype=\"1\" conaffinity=\"1\"/>\n";
        xml << "      <geom name=\"wrist_cyl_geom\" type=\"cylinder\" pos=\"0 0 0.08\" size=\"0.045 0.075\" "
               "rgba=\"0.35 0.35 0.40 0.85\" contype=\"1\" conaffinity=\"1\"/>\n";
        xml << "    </body>\n";
    }

    xml << "  </worldbody>\n";
    xml << "</mujoco>\n";
    return xml.str();
}

} // namespace depallet::sim
