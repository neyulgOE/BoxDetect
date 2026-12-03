#pragma once

#include "depallet/depallet_planner.hpp"
#include "depallet/hybrid_segmenter.hpp"
#include "depallet/obb_ransac.hpp"
#include "depallet/types.hpp"
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace depallet {

class DepalletPipeline {
public:
    // Khởi tạo toàn bộ module từ file YAML cấu hình
    explicit DepalletPipeline(const std::string& config_yaml_path);

    // Hiệu chuẩn mặt phẳng sàn/pallet trước khi vận hành
    PlaneModel calibrateFloor(const std::vector<RGBDFrame>& empty_frames);
    void setFloorPlane(const PlaneModel& floor_plane);

    // Chạy toàn bộ pipeline: Depth -> Normal -> Hybrid (AI + 3D Geo) -> RANSAC OBB -> Height -> Planner
    PipelineOutput process(const RGBDFrame& frame);

private:
    std::unique_ptr<HybridSegmenter> hybrid_segmenter_;
    std::unique_ptr<ObbRansacEstimator> obb_estimator_;
    std::unique_ptr<HeightTracker> height_tracker_;
    std::unique_ptr<DepalletPlanner> planner_;
    std::optional<PlaneModel> floor_plane_;
};

} // namespace depallet
