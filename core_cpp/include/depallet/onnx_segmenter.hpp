#pragma once

#include "depallet/types.hpp"
#include <memory>
#include <string>
#include <vector>

namespace depallet {

class NormalEstimator {
public:
    // Tính bản đồ pháp tuyến 3 kênh (CV_8UC3) từ ảnh Depth (CV_32FC1, đơn vị mét)
    static cv::Mat computeSurfaceNormal(const cv::Mat& depth_m,
                                        const CameraIntrinsics& intr,
                                        int sobel_ksize = 3);
};

struct SegmenterConfig {
    std::string model_path;
    int input_width = 640;
    int input_height = 640;
    int input_channels = 6; // 3 (RGB) + 3 (Normal) hoặc 4 (RGB-D)
    float conf_threshold = 0.45f;
    float iou_threshold = 0.50f;
    bool use_cuda = false;
    int intra_op_threads = 4;
};

class OnnxSegmenter {
public:
    explicit OnnxSegmenter(const SegmenterConfig& config);
    ~OnnxSegmenter();

    // Nhận ảnh RGB và ảnh Normal (hoặc Depth) -> trả về danh sách InstanceMask
    std::vector<InstanceMask> infer(const cv::Mat& rgb, const cv::Mat& aux_geo);

private:
    struct Impl; // Ẩn Ort::Env, Ort::Session để tối ưu thời gian biên dịch
    std::unique_ptr<Impl> impl_;
};

} // namespace depallet
