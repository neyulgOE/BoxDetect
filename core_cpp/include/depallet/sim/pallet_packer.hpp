#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace depallet::sim {

enum class ScenarioType {
    HomogeneousZeroGap, // Các thùng đồng kích thước xếp khít 0 - 2 mm
    MixedSkuLayered,    // Thùng đa kích thước xếp theo từng tầng (2D shelf/guillotine packing)
    UnstructuredTilted  // Thùng xếp so le, xoay lệch góc, độ nghiêng nhẹ
};

std::string toString(ScenarioType scenario);

struct SimBoxSpec {
    int id = 0;
    float length_m = 0.30f; // X size (full extent)
    float width_m = 0.20f;  // Y size (full extent)
    float height_m = 0.15f; // Z size (full extent)

    Eigen::Vector3f init_pos_world = Eigen::Vector3f::Zero();
    Eigen::Quaternionf init_quat_world = Eigen::Quaternionf::Identity();

    // Domain randomization attributes
    std::array<float, 3> carton_rgb = {0.62f, 0.48f, 0.34f};
    float roughness = 0.75f;
    bool has_shiny_tape = true;
    std::array<float, 3> tape_rgb = {0.82f, 0.72f, 0.45f};
    bool has_shipping_label = true;
    int layer_index = 0;
};

struct PalletConfig {
    float pallet_length_m = 1.20f;
    float pallet_width_m = 1.00f;
    float pallet_top_z_m = 0.14f;
    float drop_clearance_m = 0.008f; // Thả rơi nhẹ 8 mm để MuJoCo ổn định vật lý

    // Tham số camera top-down giả lập D435if
    float camera_height_min_m = 1.05f;
    float camera_height_max_m = 1.45f;
    float camera_tilt_deg_max = 4.0f;
};

struct SceneLayout {
    ScenarioType scenario = ScenarioType::MixedSkuLayered;
    uint32_t seed = 42;
    Eigen::Vector3f camera_pos_world = Eigen::Vector3f(0.0f, 0.0f, 1.35f);
    Eigen::Vector3f camera_euler_deg = Eigen::Vector3f::Zero();
    std::vector<SimBoxSpec> boxes;
};

class PalletPacker {
public:
    explicit PalletPacker(const PalletConfig& config = PalletConfig{});

    // Sinh cấu hình xếp hộp 3D theo 1 trong 3 kịch bản kho vận
    SceneLayout generateLayout(ScenarioType scenario, int num_layers, uint32_t seed) const;

    // Sinh chuỗi MJCF XML hoàn chỉnh (nạp thẳng từ RAM qua mj_loadXML / mjVFS)
    std::string buildMjcfXml(const SceneLayout& layout, bool include_suction_rig = false) const;

private:
    PalletConfig config_;
};

} // namespace depallet::sim
