#include "depallet/onnx_segmenter.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>

#ifdef WITH_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace depallet {

struct OnnxSegmenter::Impl {
    SegmenterConfig config;
    bool ready = false;
#ifdef WITH_ONNXRUNTIME
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "CenterBoundaryNet"};
    std::unique_ptr<Ort::Session> session;
    std::string input_name = "input";
    std::string output_name = "output";
#endif
};

OnnxSegmenter::OnnxSegmenter(const SegmenterConfig& config)
    : impl_(std::make_unique<Impl>()) {
    impl_->config = config;

#ifdef WITH_ONNXRUNTIME
    if (config.model_path.empty() || !std::filesystem::exists(config.model_path)) {
        std::cerr << "[OnnxSegmenter] Model file not found (" << config.model_path
                  << "). Running in Fail-Safe Zero-AI mode.\n";
        return;
    }
    try {
        Ort::SessionOptions opts;
        opts.SetIntraOpNumThreads(std::max(1, config.intra_op_threads));
        opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        impl_->session = std::make_unique<Ort::Session>(
            impl_->env, config.model_path.c_str(), opts);

        Ort::AllocatorWithDefaultOptions allocator;
        auto in_name = impl_->session->GetInputNameAllocated(0, allocator);
        auto out_name = impl_->session->GetOutputNameAllocated(0, allocator);
        impl_->input_name = in_name.get();
        impl_->output_name = out_name.get();
        impl_->ready = true;
    } catch (const std::exception& e) {
        std::cerr << "[OnnxSegmenter] Failed to load ONNX model: " << e.what()
                  << ". Falling back to Geometry-Only mode.\n";
        impl_->ready = false;
    }
#endif
}

OnnxSegmenter::~OnnxSegmenter() = default;

bool OnnxSegmenter::isReady() const {
    return impl_->ready;
}

CenterBoundaryOutput OnnxSegmenter::inferDense(const cv::Mat& feat6) const {
    CenterBoundaryOutput out;
    if (!impl_->ready || feat6.empty() || feat6.type() != CV_32FC(6)) {
        return out;
    }

#ifdef WITH_ONNXRUNTIME
    const int orig_h = feat6.rows;
    const int orig_w = feat6.cols;
    const int in_h = impl_->config.input_height;
    const int in_w = impl_->config.input_width;
    const int in_c = impl_->config.input_channels;

    cv::Mat feat_resized;
    if (orig_h == in_h && orig_w == in_w) {
        feat_resized = feat6;
    } else {
        cv::resize(feat6, feat_resized, cv::Size(in_w, in_h), 0, 0, cv::INTER_LINEAR);
    }

    // Đóng gói tensor NCHW float32 [1, 6, H, W] (khớp 100% với GeoFeatureExtractor::extract6Ch)
    const size_t plane_sz = static_cast<size_t>(in_h * in_w);
    std::vector<float> input_tensor(static_cast<size_t>(in_c) * plane_sz, 0.0f);

    for (int r = 0; r < in_h; ++r) {
        const auto* row = feat_resized.ptr<cv::Vec<float, 6>>(r);
        for (int c = 0; c < in_w; ++c) {
            const size_t idx = static_cast<size_t>(r * in_w + c);
            for (int ch = 0; ch < std::min(in_c, 6); ++ch) {
                input_tensor[static_cast<size_t>(ch) * plane_sz + idx] = row[c][ch];
            }
        }
    }

    const std::array<int64_t, 4> input_shape = {1, in_c, in_h, in_w};
    auto mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value ort_in = Ort::Value::CreateTensor<float>(
        mem_info, input_tensor.data(), input_tensor.size(),
        input_shape.data(), input_shape.size());

    const char* in_names[] = {impl_->input_name.c_str()};
    const char* out_names[] = {impl_->output_name.c_str()};

    auto ort_outs = impl_->session->Run(
        Ort::RunOptions{nullptr}, in_names, &ort_in, 1, out_names, 1);
    if (ort_outs.empty()) return out;

    const auto& tensor = ort_outs[0];
    const auto shape = tensor.GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 4 || shape[1] < 4) return out;

    const int out_h = static_cast<int>(shape[2]);
    const int out_w = static_cast<int>(shape[3]);
    const size_t out_plane = static_cast<size_t>(out_h * out_w);
    const float* raw = tensor.GetTensorData<float>();

    cv::Mat top_small(out_h, out_w, CV_32FC1, const_cast<float*>(raw + 0 * out_plane));
    cv::Mat bnd_small(out_h, out_w, CV_32FC1, const_cast<float*>(raw + 1 * out_plane));
    cv::Mat dx_small(out_h, out_w, CV_32FC1, const_cast<float*>(raw + 2 * out_plane));
    cv::Mat dy_small(out_h, out_w, CV_32FC1, const_cast<float*>(raw + 3 * out_plane));

    cv::resize(top_small, out.top_prob, cv::Size(orig_w, orig_h), 0, 0, cv::INTER_LINEAR);
    cv::resize(bnd_small, out.boundary_prob, cv::Size(orig_w, orig_h), 0, 0, cv::INTER_LINEAR);
    cv::resize(dx_small, out.offset_dx, cv::Size(orig_w, orig_h), 0, 0, cv::INTER_LINEAR);
    cv::resize(dy_small, out.offset_dy, cv::Size(orig_w, orig_h), 0, 0, cv::INTER_LINEAR);

    // Chuyển offset chuẩn hóa [-1, 1] theo kích thước ảnh sang đơn vị pixel
    out.offset_dx *= static_cast<float>(orig_w);
    out.offset_dy *= static_cast<float>(orig_h);
    out.valid = true;
#else
    (void)feat6;
#endif
    return out;
}

std::vector<InstanceMask> OnnxSegmenter::decodeDenseMaps(const CenterBoundaryOutput& dense,
                                                         float top_thresh,
                                                         float boundary_thresh,
                                                         int min_pixels) {
    std::vector<InstanceMask> results;
    if (!dense.valid || dense.top_prob.empty() || dense.boundary_prob.empty()) {
        return results;
    }

    const int rows = dense.top_prob.rows;
    const int cols = dense.top_prob.cols;

    // 1. Tạo bản đồ nhân (core seeds) = vùng thuộc mặt hộp VÀ không nằm trên biên khe hở
    cv::Mat seed_mask(rows, cols, CV_8UC1, cv::Scalar(0));
    cv::Mat fg_mask(rows, cols, CV_8UC1, cv::Scalar(0));
    for (int r = 0; r < rows; ++r) {
        const float* tp = dense.top_prob.ptr<float>(r);
        const float* bp = dense.boundary_prob.ptr<float>(r);
        uint8_t* sm = seed_mask.ptr<uint8_t>(r);
        uint8_t* fm = fg_mask.ptr<uint8_t>(r);
        for (int c = 0; c < cols; ++c) {
            if (tp[c] >= top_thresh) {
                fm[c] = 255;
                if (bp[c] < boundary_thresh) {
                    sm[c] = 255;
                }
            }
        }
    }

    // 2. Connected components trên seed_mask để tìm các hộp tách rời
    cv::Mat labels, stats, centroids;
    const int num_labels = cv::connectedComponentsWithStats(seed_mask, labels, stats, centroids, 4, CV_32S);
    if (num_labels <= 1) return results;

    std::vector<int> valid_labels;
    std::vector<cv::Point2f> seed_centers;
    for (int l = 1; l < num_labels; ++l) {
        if (stats.at<int>(l, cv::CC_STAT_AREA) >= min_pixels) {
            valid_labels.push_back(l);
            seed_centers.emplace_back(
                static_cast<float>(centroids.at<double>(l, 0)),
                static_cast<float>(centroids.at<double>(l, 1)));
        }
    }
    if (valid_labels.empty()) return results;

    // 3. Gán các pixel nằm ở vùng biên (fg_mask \ seed_mask) về hộp có tâm gần nhất theo (u+dx, v+dy)
    cv::Mat final_labels = cv::Mat::zeros(rows, cols, CV_32SC1);
    std::vector<int> remap(static_cast<size_t>(num_labels), 0);
    for (size_t i = 0; i < valid_labels.size(); ++i) {
        remap[static_cast<size_t>(valid_labels[i])] = static_cast<int>(i + 1);
    }

    const bool has_offsets = !dense.offset_dx.empty() && !dense.offset_dy.empty();
    for (int r = 0; r < rows; ++r) {
        const uint8_t* fm = fg_mask.ptr<uint8_t>(r);
        const int* lb = labels.ptr<int>(r);
        const float* dx = has_offsets ? dense.offset_dx.ptr<float>(r) : nullptr;
        const float* dy = has_offsets ? dense.offset_dy.ptr<float>(r) : nullptr;
        int* out_lb = final_labels.ptr<int>(r);

        for (int c = 0; c < cols; ++c) {
            if (fm[c] == 0) continue;
            const int mapped = remap[static_cast<size_t>(lb[c])];
            if (mapped > 0) {
                out_lb[c] = mapped;
            } else {
                const float vx = static_cast<float>(c) + (has_offsets ? dx[c] : 0.0f);
                const float vy = static_cast<float>(r) + (has_offsets ? dy[c] : 0.0f);
                int best_k = 1;
                float best_d2 = 1e18f;
                for (size_t k = 0; k < seed_centers.size(); ++k) {
                    const float ddx = vx - seed_centers[k].x;
                    const float ddy = vy - seed_centers[k].y;
                    const float d2 = ddx * ddx + ddy * ddy;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_k = static_cast<int>(k + 1);
                    }
                }
                out_lb[c] = best_k;
            }
        }
    }

    // 4. Đóng gói từng InstanceMask
    for (size_t k = 0; k < valid_labels.size(); ++k) {
        const int lid = static_cast<int>(k + 1);
        cv::Mat inst_mask = (final_labels == lid);
        const int area = cv::countNonZero(inst_mask);
        if (area < min_pixels) continue;

        InstanceMask im;
        im.id = lid;
        im.class_id = 0;
        im.source = MaskSource::AI_FUSED;
        im.confidence = static_cast<float>(cv::mean(dense.top_prob, inst_mask)[0]);
        im.bbox = cv::boundingRect(inst_mask);
        im.mask = inst_mask;
        results.push_back(std::move(im));
    }

    return results;
}

std::vector<InstanceMask> OnnxSegmenter::infer(const cv::Mat& feat6) const {
    const auto dense = inferDense(feat6);
    return decodeDenseMaps(dense,
                           impl_->config.top_threshold,
                           impl_->config.boundary_threshold,
                           impl_->config.min_instance_pixels);
}

} // namespace depallet
