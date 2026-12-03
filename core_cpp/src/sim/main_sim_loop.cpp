#include "depallet/pipeline.hpp"
#include "depallet/sim/analytical_projector.hpp"
#include "depallet/sim/d435_noise_model.hpp"
#include "depallet/sim/mujoco_physics_env.hpp"
#include "depallet/sim/pallet_packer.hpp"

#include <fstream>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    const std::string config_path = (argc > 1) ? argv[1] : "../configs/planner_params.yaml";
    const int num_episodes = (argc > 2) ? std::stoi(argv[2]) : 100;
    const std::string csv_path = (argc > 3) ? argv[3] : "benchmark_results.csv";

    depallet::DepalletPipeline pipeline(config_path);
    depallet::sim::PalletPacker packer;
    depallet::sim::D435NoiseModel noise_model;
    depallet::sim::AnalyticalProjector projector;
    depallet::sim::MuJoCoPhysicsEnv sim_env;

    depallet::CameraIntrinsics intr;
    intr.width = 640;
    intr.height = 480;
    intr.fx = 608.215f;
    intr.fy = 608.128f;
    intr.cx = 341.473f;
    intr.cy = 228.438f;
    intr.depth_scale = 0.001f;

    std::ofstream csv(csv_path);
    csv << "episode,scenario,initial_boxes,picked_boxes,collisions,cleared,avg_fps\n";

    const std::array<depallet::sim::ScenarioType, 3> scenarios = {
        depallet::sim::ScenarioType::HomogeneousZeroGap,
        depallet::sim::ScenarioType::MixedSkuLayered,
        depallet::sim::ScenarioType::UnstructuredTilted
    };

    int cleared_episodes = 0;
    for (int ep = 0; ep < num_episodes; ++ep) {
        const auto scenario = scenarios[static_cast<size_t>(ep % 3)];
        const uint32_t seed = 1000u + static_cast<uint32_t>(ep) * 31u;

        auto layout = packer.generateLayout(scenario, 2 + (ep % 2), seed);
        auto xml = packer.buildMjcfXml(layout, true);
        if (!sim_env.loadAndSettle(xml, layout, 0.55)) continue;

        const int initial_boxes = sim_env.countRemainingBoxesOnPallet();
        int picked_boxes = 0;
        int collisions = 0;
        double total_ms = 0.0;
        int steps = 0;

        for (int step = 0; step < initial_boxes + 5; ++step) {
            if (sim_env.countRemainingBoxesOnPallet() == 0) break;

            Eigen::Vector3f cam_pos;
            Eigen::Matrix3f R_world_cam;
            sim_env.getCameraPoseCV("d435if_cam", cam_pos, R_world_cam);
            auto settled = sim_env.getSettledBoxes();
            auto proj = projector.project(settled, cam_pos, R_world_cam, intr,
                                          seed + static_cast<uint32_t>(step));
            pipeline.setFloorPlane(proj.floor_plane_cam);

            cv::Mat depth_noisy_m = noise_model.apply(
                proj.depth_clean_m, intr, seed + static_cast<uint32_t>(step) + 1u, proj.tape_mask);

            depallet::RGBDFrame frame;
            frame.frame_id = static_cast<uint64_t>(step);
            frame.rgb = cv::Mat(intr.height, intr.width, CV_8UC3, cv::Scalar(180, 150, 120));
            frame.depth = depth_noisy_m;
            frame.intrinsics = intr;

            auto out = pipeline.process(frame);
            total_ms += out.metrics.total_ms;
            steps++;

            if (out.plan.empty()) break;

            // Duyệt lần lượt các ứng viên theo thứ tự ưu tiên (tránh dừng cả màn nếu #1 hụt điểm gắp)
            bool picked_this_step = false;
            bool aborted_on_collision = false;
            for (const auto& cand : out.plan) {
                if (!cand.is_collision_free && picked_this_step) continue;
                int picked_id = -1;
                bool had_collision = false;
                if (sim_env.executeSuctionPick(cand, "d435if_cam", picked_id, had_collision)) {
                    picked_boxes++;
                    picked_this_step = true;
                    break;
                }
                if (had_collision) {
                    collisions++;
                    aborted_on_collision = true;
                    break;
                }
            }
            if (!picked_this_step || aborted_on_collision) break;
        }

        const bool cleared = (sim_env.countRemainingBoxesOnPallet() == 0 && collisions == 0);
        if (cleared) cleared_episodes++;
        const double avg_fps = (total_ms > 0.0) ? (1000.0 * steps / total_ms) : 0.0;

        csv << ep << "," << depallet::sim::toString(scenario) << ","
            << initial_boxes << "," << picked_boxes << "," << collisions << ","
            << (cleared ? 1 : 0) << "," << avg_fps << "\n";
    }

    const double clearance_rate = (num_episodes > 0)
        ? (100.0 * cleared_episodes / num_episodes) : 0.0;
    std::cout << "[depallet_sim_loop] Completed " << num_episodes
              << " episodes. Clearance Rate = " << clearance_rate << "%\n";
    return 0;
}
