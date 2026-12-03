#include "depallet/geo_feature_extractor.hpp"
#include "depallet/sim/analytical_projector.hpp"
#include "depallet/sim/d435_noise_model.hpp"
#include "depallet/sim/mujoco_physics_env.hpp"
#include "depallet/sim/pallet_packer.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

extern "C" {

// Sinh 1 cảnh vật lý MuJoCo 3D trực tiếp trong RAM (0 MB lưu đĩa).
// out_input_6ch  : float[6 * H * W] (NCHW)
// out_target_4ch : float[4 * H * W] (NCHW: top_gt, boundary_gt, offset_dx, offset_dy)
// Trả về 0 nếu thành công, != 0 nếu lỗi.
int generate_mujoco_3d_sample(uint32_t seed,
                              int width,
                              int height,
                              int apply_noise,
                              float* out_input_6ch,
                              float* out_target_4ch) {
    if (!out_input_6ch || !out_target_4ch || width <= 0 || height <= 0) {
        return -1;
    }

    depallet::CameraIntrinsics intr;
    intr.width = width;
    intr.height = height;
    intr.fx = 608.215f * (static_cast<float>(width) / 640.0f);
    intr.fy = 608.128f * (static_cast<float>(height) / 480.0f);
    intr.cx = 341.473f * (static_cast<float>(width) / 640.0f);
    intr.cy = 228.438f * (static_cast<float>(height) / 480.0f);

    const std::array<depallet::sim::ScenarioType, 3> scenarios = {
        depallet::sim::ScenarioType::HomogeneousZeroGap,
        depallet::sim::ScenarioType::MixedSkuLayered,
        depallet::sim::ScenarioType::UnstructuredTilted
    };
    const auto scenario = scenarios[static_cast<size_t>(seed % 3u)];
    const int layers = 1 + static_cast<int>((seed / 3u) % 3u);

    depallet::sim::PalletPacker packer;
    auto layout = packer.generateLayout(scenario, layers, seed);
    auto xml = packer.buildMjcfXml(layout, false);

    // Dùng thread_local để PyTorch DataLoader num_workers >= 1 chạy an toàn song song
    thread_local depallet::sim::MuJoCoPhysicsEnv env;
    if (!env.loadAndSettle(xml, layout, 0.50)) {
        return -2;
    }

    Eigen::Vector3f cam_pos;
    Eigen::Matrix3f R_world_cam;
    env.getCameraPoseCV("d435if_cam", cam_pos, R_world_cam);
    auto settled = env.getSettledBoxes();

    depallet::sim::AnalyticalProjector projector;
    auto proj = projector.project(settled, cam_pos, R_world_cam, intr, seed + 1u);

    cv::Mat depth_m = proj.depth_clean_m;
    if (apply_noise) {
        depallet::sim::D435NoiseModel noise;
        depth_m = noise.apply(proj.depth_clean_m, intr, seed + 2u, proj.tape_mask);
    }

    // Trích xuất đúng 6 kênh Hình học 3D dùng chung với lúc suy luận thực tế
    cv::Mat feat6 = depallet::GeoFeatureExtractor::extract6Ch(
        depth_m, intr, proj.floor_plane_cam, nullptr, 3);

    const size_t plane_sz = static_cast<size_t>(width * height);
    for (int r = 0; r < height; ++r) {
        const auto* row = feat6.ptr<cv::Vec<float, 6>>(r);
        for (int c = 0; c < width; ++c) {
            const size_t idx = static_cast<size_t>(r * width + c);
            for (int ch = 0; ch < 6; ++ch) {
                out_input_6ch[static_cast<size_t>(ch) * plane_sz + idx] = row[c][ch];
            }
        }
    }

    // Tính target 4 kênh: [top_gt, boundary_gt, offset_dx, offset_dy] trực tiếp từ top_instance_id
    std::fill(out_target_4ch, out_target_4ch + 4 * plane_sz, 0.0f);

    struct Accum {
        double sx = 0.0, sy = 0.0;
        int cnt = 0;
    };
    std::unordered_map<uint16_t, Accum> centroids;
    for (int r = 0; r < height; ++r) {
        const uint16_t* id_row = proj.top_instance_id.ptr<uint16_t>(r);
        for (int c = 0; c < width; ++c) {
            const uint16_t bid = id_row[c];
            if (bid > 0) {
                auto& a = centroids[bid];
                a.sx += c;
                a.sy += r;
                a.cnt++;
            }
        }
    }

    const float inv_w = 1.0f / static_cast<float>(width);
    const float inv_h = 1.0f / static_cast<float>(height);

    for (int r = 0; r < height; ++r) {
        const uint16_t* id_row = proj.top_instance_id.ptr<uint16_t>(r);
        for (int c = 0; c < width; ++c) {
            const uint16_t bid = id_row[c];
            if (bid == 0) continue;
            const auto& acc = centroids[bid];
            if (acc.cnt < 20) continue;

            const size_t idx = static_cast<size_t>(r * width + c);
            out_target_4ch[0 * plane_sz + idx] = 1.0f;

            // Kiểm tra biên 4-lân cận dày ~2px (kể cả khe hở 0 mm giữa 2 ID khác nhau)
            bool is_edge = false;
            const int dr[4] = {-1, 1, 0, 0};
            const int dc[4] = {0, 0, -1, 1};
            for (int k = 0; k < 4; ++k) {
                const int nr = r + dr[k];
                const int nc = c + dc[k];
                if (nr < 0 || nr >= height || nc < 0 || nc >= width ||
                    proj.top_instance_id.at<uint16_t>(nr, nc) != bid) {
                    is_edge = true;
                    break;
                }
            }
            if (is_edge) {
                out_target_4ch[1 * plane_sz + idx] = 1.0f;
            }

            const float cx = static_cast<float>(acc.sx / acc.cnt);
            const float cy = static_cast<float>(acc.sy / acc.cnt);
            out_target_4ch[2 * plane_sz + idx] = (cx - static_cast<float>(c)) * inv_w;
            out_target_4ch[3 * plane_sz + idx] = (cy - static_cast<float>(r)) * inv_h;
        }
    }

    return 0;
}

} // extern "C"
