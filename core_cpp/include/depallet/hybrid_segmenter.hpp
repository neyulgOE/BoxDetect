#pragma once

#include "depallet/geometric_segmenter.hpp"
#include "depallet/onnx_segmenter.hpp"
#include "depallet/types.hpp"
#include <memory>
#include <optional>
#include <vector>

namespace depallet {

struct HybridConfig {
    bool enable_ai = true;
    bool enable_geo_fallback = true;
    float ai_top_threshold = 0.50f;
    float ai_boundary_threshold = 0.45f;
    int min_seed_pixels = 200;
    float min_ai_overlap_ratio = 0.25f; // Tỷ lệ phủ tối thiểu để xác nhận AI nhìn thấy cụm 3D
    float min_fallback_area_m2 = 0.008f; // ~9x9 cm mới vớt ở chế độ fallback
};

struct HybridOutput {
    std::vector<InstanceMask> masks;
    double onnx_ms = 0.0;
    double geo_seg_ms = 0.0;
    double fusion_ms = 0.0;
};

class HybridSegmenter {
public:
    HybridSegmenter(const SegmenterConfig& ai_cfg,
                    const GeometricSegConfig& geo_cfg,
                    const HybridConfig& hybrid_cfg);

    void setFloorPlane(const PlaneModel& floor_plane);

    // Chạy đồng thời nhánh AI (Geo3DCenterBoundaryNet trên 6ch Hình học) + Hình học 3D rồi hợp nhất
    HybridOutput segment(const cv::Mat& feat6,
                         const cv::Mat& depth_m,
                         const cv::Mat& normal_map,
                         const CameraIntrinsics& intr) const;

    // Hàm hợp nhất thuần túy (tách riêng để dễ viết Unit Test kiểm chứng 3 cơ chế)
    std::vector<InstanceMask> fuse(const CenterBoundaryOutput& ai_dense,
                                   const GeoSegResult& geo,
                                   const cv::Mat& depth_m,
                                   const CameraIntrinsics& intr) const;

private:
    std::unique_ptr<OnnxSegmenter> ai_segmenter_;
    std::unique_ptr<GeometricSegmenter> geo_segmenter_;
    HybridConfig config_;
    std::optional<PlaneModel> floor_plane_;
};

} // namespace depallet
