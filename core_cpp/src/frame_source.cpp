#include "depallet/frame_source.hpp"
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <filesystem>

namespace fs = std::filesystem;

namespace depallet {

DiskDatasetSource::DiskDatasetSource(std::string dataset_dir,
                                     const CameraIntrinsics& intr)
    : dataset_dir_(std::move(dataset_dir)), intrinsics_(intr) {}

bool DiskDatasetSource::open() {
    rgb_files_.clear();
    depth_files_.clear();
    current_idx_ = 0;

    const fs::path rgb_dir = fs::path(dataset_dir_) / "rgb";
    fs::path depth_dir = fs::path(dataset_dir_) / "depth_mm";
    if (!fs::exists(depth_dir)) {
        depth_dir = fs::path(dataset_dir_) / "depth";
    }
    if (!fs::exists(rgb_dir) || !fs::exists(depth_dir)) {
        return false;
    }

    for (const auto& entry : fs::directory_iterator(rgb_dir)) {
        if (entry.is_regular_file()) {
            rgb_files_.push_back(entry.path().string());
        }
    }
    std::sort(rgb_files_.begin(), rgb_files_.end());

    for (const auto& rgb_path : rgb_files_) {
        const fs::path filename = fs::path(rgb_path).filename();
        const fs::path depth_path = depth_dir / filename;
        if (fs::exists(depth_path)) {
            depth_files_.push_back(depth_path.string());
        }
    }

    return !rgb_files_.empty() && rgb_files_.size() == depth_files_.size();
}

std::optional<RGBDFrame> DiskDatasetSource::nextFrame() {
    if (current_idx_ >= rgb_files_.size()) {
        return std::nullopt;
    }

    RGBDFrame frame;
    frame.frame_id = static_cast<uint64_t>(current_idx_);
    frame.rgb = cv::imread(rgb_files_[current_idx_], cv::IMREAD_COLOR);
    frame.depth = cv::imread(depth_files_[current_idx_], cv::IMREAD_UNCHANGED);
    frame.intrinsics = intrinsics_;
    ++current_idx_;

    if (frame.rgb.empty() || frame.depth.empty()) {
        return std::nullopt;
    }
    return frame;
}

void DiskDatasetSource::close() {
    rgb_files_.clear();
    depth_files_.clear();
    current_idx_ = 0;
}

} // namespace depallet
