#include "depallet/pipeline.hpp"
#include "depallet/geo_feature_extractor.hpp"
#include <yaml-cpp/yaml.h>
#include <chrono>
#include <filesystem>

namespace depallet {

namespace {

cv::Mat toDepthMeters(const cv::Mat& depth, float depth_scale) {
    if (depth.type() == CV_32FC1) {
        return depth;
    }
    cv::Mat depth_m;
    depth.convertTo(depth_m, CV_32FC1, depth_scale);
    return depth_m;
}

} // namespace

DepalletPipeline::DepalletPipeline(const std::string& config_yaml_path) {
    const YAML::Node root = YAML::LoadFile(config_yaml_path);

    SegmenterConfig seg_cfg;
    if (const auto seg = root["segmenter"]) {
        seg_cfg.model_path = seg["model_path"].as<std::string>(seg_cfg.model_path);
        if (!seg_cfg.model_path.empty() && !std::filesystem::exists(seg_cfg.model_path)) {
            const auto repo_root = std::filesystem::path(config_yaml_path).parent_path().parent_path();
            const auto alt_model = repo_root / seg_cfg.model_path;
            if (std::filesystem::exists(alt_model)) {
                seg_cfg.model_path = alt_model.string();
            }
        }
        seg_cfg.input_width = seg["input_width"].as<int>(seg_cfg.input_width);
        seg_cfg.input_height = seg["input_height"].as<int>(seg_cfg.input_height);
        seg_cfg.input_channels = seg["input_channels"].as<int>(seg_cfg.input_channels);
        seg_cfg.top_threshold = seg["top_threshold"].as<float>(seg_cfg.top_threshold);
        seg_cfg.boundary_threshold = seg["boundary_threshold"].as<float>(seg_cfg.boundary_threshold);
        seg_cfg.min_instance_pixels = seg["min_instance_pixels"].as<int>(seg_cfg.min_instance_pixels);
        seg_cfg.use_cuda = seg["use_cuda"].as<bool>(seg_cfg.use_cuda);
        seg_cfg.intra_op_threads = seg["intra_op_threads"].as<int>(seg_cfg.intra_op_threads);
    }

    GeometricSegConfig geo_cfg;
    if (const auto geo = root["geometric_segmenter"]) {
        geo_cfg.min_elevated_height_m = geo["min_elevated_height_m"].as<float>(geo_cfg.min_elevated_height_m);
        geo_cfg.depth_jump_thresh_m = geo["depth_jump_thresh_m"].as<float>(geo_cfg.depth_jump_thresh_m);
        geo_cfg.normal_angle_thresh_deg = geo["normal_angle_thresh_deg"].as<float>(geo_cfg.normal_angle_thresh_deg);
        geo_cfg.max_tilt_from_cam_deg = geo["max_tilt_from_cam_deg"].as<float>(geo_cfg.max_tilt_from_cam_deg);
        geo_cfg.min_cluster_pixels = geo["min_cluster_pixels"].as<int>(geo_cfg.min_cluster_pixels);
    }

    HybridConfig hyb_cfg;
    if (const auto hyb = root["hybrid"]) {
        hyb_cfg.enable_ai = hyb["enable_ai"].as<bool>(hyb_cfg.enable_ai);
        hyb_cfg.enable_geo_fallback = hyb["enable_geo_fallback"].as<bool>(hyb_cfg.enable_geo_fallback);
        hyb_cfg.ai_top_threshold = hyb["ai_top_threshold"].as<float>(seg_cfg.top_threshold);
        hyb_cfg.ai_boundary_threshold = hyb["ai_boundary_threshold"].as<float>(seg_cfg.boundary_threshold);
        hyb_cfg.min_seed_pixels = hyb["min_seed_pixels"].as<int>(hyb_cfg.min_seed_pixels);
        hyb_cfg.min_ai_overlap_ratio = hyb["min_ai_overlap_ratio"].as<float>(hyb_cfg.min_ai_overlap_ratio);
        hyb_cfg.min_fallback_area_m2 = hyb["min_fallback_area_m2"].as<float>(hyb_cfg.min_fallback_area_m2);
    }

    ObbConfig obb_cfg;
    if (const auto obb = root["obb_ransac"]) {
        obb_cfg.mask_erode_px = obb["mask_erode_px"].as<int>(obb_cfg.mask_erode_px);
        obb_cfg.ransac_max_iters = obb["ransac_max_iters"].as<int>(obb_cfg.ransac_max_iters);
        obb_cfg.ransac_inlier_thresh_m =
            obb["ransac_inlier_thresh_m"].as<float>(obb_cfg.ransac_inlier_thresh_m);
        obb_cfg.min_valid_points = obb["min_valid_points"].as<int>(obb_cfg.min_valid_points);
        obb_cfg.trim_outlier_ratio =
            obb["trim_outlier_ratio"].as<float>(obb_cfg.trim_outlier_ratio);
    }

    PlannerConfig plan_cfg;
    if (const auto pl = root["planner"]) {
        plan_cfg.suction_cup_radius_m =
            pl["suction_cup_radius_m"].as<float>(plan_cfg.suction_cup_radius_m);
        plan_cfg.safety_margin_m =
            pl["safety_margin_m"].as<float>(plan_cfg.safety_margin_m);
        plan_cfg.wrist_cylinder_height_m =
            pl["wrist_cylinder_height_m"].as<float>(plan_cfg.wrist_cylinder_height_m);
        plan_cfg.max_offset_ratio =
            pl["max_offset_ratio"].as<float>(plan_cfg.max_offset_ratio);
        plan_cfg.layer_z_tolerance_m =
            pl["layer_z_tolerance_m"].as<float>(plan_cfg.layer_z_tolerance_m);
        if (const auto w = pl["weights"]) {
            plan_cfg.w_height = w["height"].as<float>(plan_cfg.w_height);
            plan_cfg.w_area = w["area"].as<float>(plan_cfg.w_area);
            plan_cfg.w_tilt = w["tilt"].as<float>(plan_cfg.w_tilt);
            plan_cfg.w_neighbor = w["neighbor"].as<float>(plan_cfg.w_neighbor);
        }
    }

    hybrid_segmenter_ = std::make_unique<HybridSegmenter>(seg_cfg, geo_cfg, hyb_cfg);
    obb_estimator_ = std::make_unique<ObbRansacEstimator>(obb_cfg);
    height_tracker_ = std::make_unique<HeightTracker>();
    planner_ = std::make_unique<DepalletPlanner>(plan_cfg);
}

PlaneModel DepalletPipeline::calibrateFloor(const std::vector<RGBDFrame>& empty_frames) {
    std::vector<cv::Mat> depths_m;
    depths_m.reserve(empty_frames.size());
    CameraIntrinsics intr;
    for (const auto& f : empty_frames) {
        intr = f.intrinsics;
        depths_m.push_back(toDepthMeters(f.depth, f.intrinsics.depth_scale));
    }
    const PlaneModel floor = obb_estimator_->calibrateFloorPlane(depths_m, intr);
    setFloorPlane(floor);
    return floor;
}

void DepalletPipeline::setFloorPlane(const PlaneModel& floor_plane) {
    floor_plane_ = floor_plane;
    height_tracker_->setFloorPlane(floor_plane);
    hybrid_segmenter_->setFloorPlane(floor_plane);
}

PipelineOutput DepalletPipeline::process(const RGBDFrame& frame) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    PipelineOutput out;
    out.frame_id = frame.frame_id;

    const cv::Mat depth_m = toDepthMeters(frame.depth, frame.intrinsics.depth_scale);

    // 1. Trích xuất 6 kênh Hình học 3D + bản đồ Normal
    const auto t_norm0 = Clock::now();
    cv::Mat normal_map;
    const cv::Mat feat6 = GeoFeatureExtractor::extract6Ch(
        depth_m, frame.intrinsics, floor_plane_, &normal_map, 3);
    const auto t_norm1 = Clock::now();
    out.metrics.normal_ms =
        std::chrono::duration<double, std::milli>(t_norm1 - t_norm0).count();

    // 2. Hybrid Segmentation (Geo3D Center-Boundary AI + 3D Geometry Fusion & Fallback)
    auto hyb_out = hybrid_segmenter_->segment(feat6, depth_m, normal_map, frame.intrinsics);
    out.masks = std::move(hyb_out.masks);
    out.metrics.onnx_ms = hyb_out.onnx_ms;
    out.metrics.geo_seg_ms = hyb_out.geo_seg_ms;
    out.metrics.fusion_ms = hyb_out.fusion_ms;

    // 3. RANSAC Plane + OBB 3D + Height
    const auto t_obb0 = Clock::now();
    for (const auto& m : out.masks) {
        if (auto box = obb_estimator_->estimateBox(m, depth_m, frame.intrinsics)) {
            box->source = m.source;
            out.boxes.push_back(*box);
        }
    }
    height_tracker_->updateHeights(out.boxes, depth_m, frame.intrinsics);
    const auto t_obb1 = Clock::now();
    out.metrics.obb_ransac_ms =
        std::chrono::duration<double, std::milli>(t_obb1 - t_obb0).count();

    // 4. Depalletizing Planner
    const auto t_plan0 = Clock::now();
    out.plan = planner_->plan(out.boxes, depth_m, frame.intrinsics);
    const auto t_plan1 = Clock::now();
    out.metrics.planner_ms =
        std::chrono::duration<double, std::milli>(t_plan1 - t_plan0).count();

    out.metrics.total_ms =
        std::chrono::duration<double, std::milli>(t_plan1 - t0).count();

    return out;
}

} // namespace depallet
