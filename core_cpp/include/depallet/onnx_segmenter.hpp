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

// Đầu ra dạng dense map của mạng Center-Boundary Net [1, 4, H, W]
struct CenterBoundaryOutput {
    cv::Mat top_prob;      // CV_32FC1 [0..1]: xác suất mặt trên của hộp
    cv::Mat boundary_prob; // CV_32FC1 [0..1]: xác suất khe hở / biên hộp
    cv::Mat offset_dx;     // CV_32FC1 (pixel): vector X trỏ về tâm hộp
    cv::Mat offset_dy;     // CV_32FC1 (pixel): vector Y trỏ về tâm hộp
    bool valid = false;
};

struct SegmenterConfig {
    std::string model_path;
    int input_width = 640;
    int input_height = 480;
    int input_channels = 6; // 3 (RGB) + 3 (Surface Normal)
    float top_threshold = 0.50f;
    float boundary_threshold = 0.45f;
    int min_instance_pixels = 300;
    bool use_cuda = false;
    int intra_op_threads = 4;
};

class OnnxSegmenter {
public:
    explicit OnnxSegmenter(const SegmenterConfig& config);
    ~OnnxSegmenter();

    bool isReady() const;

    // Suy luận mạng Geo3DCenterBoundaryNet từ tensor 6 kênh Hình học 3D (CV_32FC(6))
    CenterBoundaryOutput inferDense(const cv::Mat& feat6) const;

    // Giải mã trực tiếp Center-Boundary maps thành danh sách InstanceMask (chế độ chỉ dùng AI)
    std::vector<InstanceMask> infer(const cv::Mat& feat6) const;

    static std::vector<InstanceMask> decodeDenseMaps(const CenterBoundaryOutput& dense,
                                                     float top_thresh,
                                                     float boundary_thresh,
                                                     int min_pixels);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace depallet
