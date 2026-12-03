#include "depallet/onnx_segmenter.hpp"
#include <stdexcept>

#ifdef WITH_ONNXRUNTIME
#include <onnxruntime_cxx_api.h>
#endif

namespace depallet {

struct OnnxSegmenter::Impl {
    SegmenterConfig config;
#ifdef WITH_ONNXRUNTIME
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "DepalletSegmenter"};
    std::unique_ptr<Ort::Session> session;
#endif
};

OnnxSegmenter::OnnxSegmenter(const SegmenterConfig& config)
    : impl_(std::make_unique<Impl>()) {
    impl_->config = config;

#ifdef WITH_ONNXRUNTIME
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(config.intra_op_threads);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (!config.model_path.empty()) {
        impl_->session = std::make_unique<Ort::Session>(
            impl_->env, config.model_path.c_str(), opts);
    }
#endif
}

OnnxSegmenter::~OnnxSegmenter() = default;

std::vector<InstanceMask> OnnxSegmenter::infer(const cv::Mat& rgb,
                                               const cv::Mat& aux_geo) {
    (void)rgb;
    (void)aux_geo;
    std::vector<InstanceMask> masks;
    // TODO: Resize/letterbox 6-channel (RGB + Normal) -> NCHW float32 tensor ->
    //       Ort::Session::Run -> NMS + mask prototype decoding.
    return masks;
}

} // namespace depallet
