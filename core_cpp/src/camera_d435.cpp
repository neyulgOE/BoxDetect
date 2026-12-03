#include "depallet/frame_source.hpp"

#ifdef WITH_REALSENSE
#include <librealsense2/rs.hpp>

namespace depallet {

struct RealSenseD435Source::Impl {
    bool enable_spatial = true;
    bool enable_temporal = true;
    rs2::pipeline pipe;
    rs2::align align_to_color{RS2_STREAM_COLOR};
    rs2::spatial_filter spatial;
    rs2::temporal_filter temporal;
    CameraIntrinsics intrinsics;
    uint64_t frame_counter = 0;
    bool opened = false;
};

RealSenseD435Source::RealSenseD435Source(bool enable_spatial_filter,
                                         bool enable_temporal_filter)
    : impl_(std::make_unique<Impl>()) {
    impl_->enable_spatial = enable_spatial_filter;
    impl_->enable_temporal = enable_temporal_filter;
}

RealSenseD435Source::~RealSenseD435Source() {
    close();
}

bool RealSenseD435Source::open() {
    rs2::config cfg;
    cfg.enable_stream(RS2_STREAM_COLOR, 640, 480, RS2_FORMAT_BGR8, 30);
    cfg.enable_stream(RS2_STREAM_DEPTH, 640, 480, RS2_FORMAT_Z16, 30);
    auto profile = impl_->pipe.start(cfg);
    auto stream = profile.get_stream(RS2_STREAM_COLOR).as<rs2::video_stream_profile>();
    auto intr = stream.get_intrinsics();
    impl_->intrinsics.fx = intr.fx;
    impl_->intrinsics.fy = intr.fy;
    impl_->intrinsics.cx = intr.ppx;
    impl_->intrinsics.cy = intr.ppy;
    impl_->intrinsics.width = intr.width;
    impl_->intrinsics.height = intr.height;
    impl_->opened = true;
    return true;
}

std::optional<RGBDFrame> RealSenseD435Source::nextFrame() {
    if (!impl_->opened) {
        return std::nullopt;
    }
    rs2::frameset fs = impl_->pipe.wait_for_frames();
    fs = impl_->align_to_color.process(fs);
    rs2::video_frame color = fs.get_color_frame();
    rs2::depth_frame depth = fs.get_depth_frame();
    if (!color || !depth) {
        return std::nullopt;
    }
    if (impl_->enable_spatial) {
        depth = impl_->spatial.process(depth);
    }
    if (impl_->enable_temporal) {
        depth = impl_->temporal.process(depth);
    }

    RGBDFrame out;
    out.frame_id = impl_->frame_counter++;
    out.timestamp_sec = depth.get_timestamp() * 1e-3;
    out.intrinsics = impl_->intrinsics;
    out.rgb = cv::Mat(cv::Size(impl_->intrinsics.width, impl_->intrinsics.height),
                      CV_8UC3, const_cast<void*>(color.get_data())).clone();
    out.depth = cv::Mat(cv::Size(impl_->intrinsics.width, impl_->intrinsics.height),
                        CV_16UC1, const_cast<void*>(depth.get_data())).clone();
    return out;
}

void RealSenseD435Source::close() {
    if (impl_->opened) {
        impl_->pipe.stop();
        impl_->opened = false;
    }
}

} // namespace depallet
#endif
