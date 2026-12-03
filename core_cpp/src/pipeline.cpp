#include "depallet/pipeline.hpp"
#include <yaml-cpp/yaml.h>
#include <chrono>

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
        seg_cfg.input_width = seg["input_width"].as<int>(seg_cfg.input_width);
        seg_cfg.input_height = seg["input_height"].as<int>(seg_cfg.input_height);
        seg_cfg.input_channels = seg["input_channels"].as<int>(seg_cfg.input_channels);
        seg_cfg.conf_threshold = seg["conf_threshold"].as<float>(seg_cfg.conf_threshold);
        seg_cfg.iou_threshold = seg["iou_threshold"].as<float>(seg_cfg.iou_threshold);
        seg_cfg.use_cuda = seg["use_cuda"].as<bool>(seg_cfg.use_cuda);
        seg_cfg.intra_op_threads = seg["intra_op_threads"].as<int>(seg_cfg.intra_op_threads);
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

    segmenter_ = std::make_unique<OnnxSegmenter>(seg_cfg);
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
    height_tracker_->setFloorPlane(floor);
    return floor;
}

PipelineOutput DepalletPipeline::process(const RGBDFrame& frame) {
    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();

    PipelineOutput out;
    out.frame_id = frame.frame_id;

    const cv::Mat depth_m = toDepthMeters(frame.depth, frame.intrinsics.depth_scale);

    // 1. Surface Normal
    const auto t_norm0 = Clock::now();
    const cv::Mat normal_map = NormalEstimator::computeSurfaceNormal(depth_m, frame.intrinsics);
    const auto t_norm1 = Clock::now();
    out.metrics.normal_ms =
        std::chrono::duration<double, std::milli>(t_norm1 - t_norm0).count();

    // 2. ONNX Segmentation
    const auto t_onnx0 = Clock::now();
    out.masks = segmenter_->infer(frame.rgb, normal_map);
    const auto t_onnx1 = Clock::now();
    out.metrics.onnx_ms =
        std::chrono::duration<double, std::milli>(t_onnx1 - t_onnx0).count();

    // 3. RANSAC Plane + OBB 3D + Height
    const auto t_obb0 = Clock::now();
    for (const auto& m : out.masks) {
        if (auto box = obb_estimator_->estimateBox(m, depth_m, frame.intrinsics)) {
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
