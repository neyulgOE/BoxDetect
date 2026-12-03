#include "depallet/frame_source.hpp"
#include "depallet/pipeline.hpp"
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cout << "Usage: " << argv[0] << " <planner_params.yaml> <dataset_dir>\n";
        return 1;
    }

    const std::string config_path = argv[1];
    const std::string dataset_dir = argv[2];

    depallet::DepalletPipeline pipeline(config_path);
    depallet::CameraIntrinsics intr;
    depallet::DiskDatasetSource source(dataset_dir, intr);

    if (!source.open()) {
        std::cerr << "Failed to open dataset directory: " << dataset_dir << "\n";
        return 1;
    }

    while (auto frame = source.nextFrame()) {
        const auto out = pipeline.process(*frame);
        std::cout << "Frame " << out.frame_id
                  << " | Boxes: " << out.boxes.size()
                  << " | Plan targets: " << out.plan.size()
                  << " | Total: " << out.metrics.total_ms << " ms\n";
    }

    source.close();
    return 0;
}
