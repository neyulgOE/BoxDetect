#pragma once

#include "depallet/types.hpp"
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace depallet {

class IFrameSource {
public:
    virtual ~IFrameSource() = default;
    virtual bool open() = 0;
    virtual std::optional<RGBDFrame> nextFrame() = 0;
    virtual void close() = 0;
};

// Đọc tập ảnh RGB-D sinh từ MuJoCo hoặc đã quay sẵn
class DiskDatasetSource : public IFrameSource {
public:
    explicit DiskDatasetSource(std::string dataset_dir, const CameraIntrinsics& intr);
    bool open() override;
    std::optional<RGBDFrame> nextFrame() override;
    void close() override;

private:
    std::string dataset_dir_;
    CameraIntrinsics intrinsics_;
    std::vector<std::string> rgb_files_;
    std::vector<std::string> depth_files_;
    size_t current_idx_ = 0;
};

#ifdef WITH_REALSENSE
class RealSenseD435Source : public IFrameSource {
public:
    explicit RealSenseD435Source(bool enable_spatial_filter = true,
                                 bool enable_temporal_filter = true);
    ~RealSenseD435Source() override;
    bool open() override;
    std::optional<RGBDFrame> nextFrame() override;
    void close() override;

private:
    struct Impl; // Pimpl idiom để ẩn header librealsense2 khỏi phần còn lại
    std::unique_ptr<Impl> impl_;
};

class RealSenseBagSource : public IFrameSource {
public:
    explicit RealSenseBagSource(std::string bag_path,
                                bool enable_spatial_filter = true,
                                bool enable_temporal_filter = false);
    ~RealSenseBagSource() override;
    bool open() override;
    std::optional<RGBDFrame> nextFrame() override;
    void close() override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
#endif

} // namespace depallet
