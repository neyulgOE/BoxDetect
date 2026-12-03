#include "depallet/hybrid_segmenter.hpp"

#include <opencv2/imgproc.hpp>
#include <chrono>
#include <cmath>

namespace depallet {

namespace {
// Ước lượng diện tích vật lý (m^2) của một mask trên ảnh Depth
float estimatePhysicalAreaM2(const cv::Mat& mask,
                             const cv::Mat& depth_m,
                             const CameraIntrinsics& intr) {
    double z_sum = 0.0;
    int count = 0;
    for (int r = 0; r < mask.rows; ++r) {
        const uint8_t* mp = mask.ptr<uint8_t>(r);
        const float* zp = depth_m.ptr<float>(r);
        for (int c = 0; c < mask.cols; ++c) {
            if (mp[c] > 0 && zp[c] > 0.1f) {
                z_sum += zp[c];
                count++;
            }
        }
    }
    if (count == 0) return 0.0f;
    const float z_mean = static_cast<float>(z_sum / count);
    const float px_area_m2 = (z_mean / intr.fx) * (z_mean / intr.fy);
    return static_cast<float>(count) * px_area_m2;
}
} // namespace

HybridSegmenter::HybridSegmenter(const SegmenterConfig& ai_cfg,
                                 const GeometricSegConfig& geo_cfg,
                                 const HybridConfig& hybrid_cfg)
    : geo_segmenter_(std::make_unique<GeometricSegmenter>(geo_cfg)),
      config_(hybrid_cfg) {
    if (config_.enable_ai) {
        ai_segmenter_ = std::make_unique<OnnxSegmenter>(ai_cfg);
    }
}

void HybridSegmenter::setFloorPlane(const PlaneModel& floor_plane) {
    floor_plane_ = floor_plane;
}

HybridOutput HybridSegmenter::segment(const cv::Mat& feat6,
                                      const cv::Mat& depth_m,
                                      const cv::Mat& normal_map,
                                      const CameraIntrinsics& intr) const {
    using Clock = std::chrono::steady_clock;
    HybridOutput out;

    // 1. Nhánh Hình học 3D (luôn chạy để giám sát & làm lưới an toàn)
    const auto t_g0 = Clock::now();
    const GeoSegResult geo = geo_segmenter_->segment(depth_m, normal_map, intr, floor_plane_);
    const auto t_g1 = Clock::now();
    out.geo_seg_ms = std::chrono::duration<double, std::milli>(t_g1 - t_g0).count();

    // 2. Nhánh AI Geo3DCenterBoundaryNet (nếu bật và model sẵn sàng)
    CenterBoundaryOutput ai_dense;
    const auto t_a0 = Clock::now();
    if (config_.enable_ai && ai_segmenter_ && ai_segmenter_->isReady()) {
        ai_dense = ai_segmenter_->inferDense(feat6);
    }
    const auto t_a1 = Clock::now();
    out.onnx_ms = std::chrono::duration<double, std::milli>(t_a1 - t_a0).count();

    // 3. Hợp nhất 3 cơ chế (Geo-Verification + AI Coplanar Split + Fail-Safe Fallback)
    const auto t_f0 = Clock::now();
    out.masks = fuse(ai_dense, geo, depth_m, intr);
    const auto t_f1 = Clock::now();
    out.fusion_ms = std::chrono::duration<double, std::milli>(t_f1 - t_f0).count();

    return out;
}

std::vector<InstanceMask> HybridSegmenter::fuse(const CenterBoundaryOutput& ai_dense,
                                                const GeoSegResult& geo,
                                                const cv::Mat& depth_m,
                                                const CameraIntrinsics& intr) const {
    std::vector<InstanceMask> fused;
    int next_id = 1;

    // Trường hợp 1: Global Fail-Safe (tắt AI hoặc model không sẵn sàng -> 100% nhánh Hình học 3D)
    if (!ai_dense.valid) {
        if (!config_.enable_geo_fallback) return fused;
        for (const auto& reg : geo.regions) {
            if (estimatePhysicalAreaM2(reg.mask, depth_m, intr) < config_.min_fallback_area_m2) {
                continue;
            }
            InstanceMask im = reg;
            im.id = next_id++;
            im.source = MaskSource::GEOMETRY_FALLBACK;
            fused.push_back(std::move(im));
        }
        return fused;
    }

    const int rows = depth_m.rows;
    const int cols = depth_m.cols;
    const bool has_offsets = !ai_dense.offset_dx.empty() && !ai_dense.offset_dy.empty();

    // Duyệt từng mặt phẳng nhô cao do Hình học 3D phát hiện:
    // - Tự động triệt tiêu ảo giác AI trên mặt sàn (vì sàn không nằm trong geo.regions)
    // - Tự động cắt lỗi dính khác tầng (vì geo.regions đã cắt theo bước nhảy Z và Normal)
    for (const auto& reg : geo.regions) {
        const cv::Rect& roi = reg.bbox;
        const cv::Mat reg_roi = reg.mask(roi);
        const cv::Mat top_roi = ai_dense.top_prob(roi);
        const cv::Mat bnd_roi = ai_dense.boundary_prob(roi);

        // Tính tỷ lệ chồng lấn của AI trên cụm mặt phẳng 3D này
        cv::Mat seed_roi(roi.height, roi.width, CV_8UC1, cv::Scalar(0));
        int reg_px = 0;
        int ai_fg_px = 0;

        for (int r = 0; r < roi.height; ++r) {
            const uint8_t* rm = reg_roi.ptr<uint8_t>(r);
            const float* tp = top_roi.ptr<float>(r);
            const float* bp = bnd_roi.ptr<float>(r);
            uint8_t* sm = seed_roi.ptr<uint8_t>(r);
            for (int c = 0; c < roi.width; ++c) {
                if (rm[c] == 0) continue;
                reg_px++;
                if (tp[c] >= config_.ai_top_threshold) {
                    ai_fg_px++;
                    if (bp[c] < config_.ai_boundary_threshold) {
                        sm[c] = 255;
                    }
                }
            }
        }

        const float overlap = (reg_px > 0) ? (static_cast<float>(ai_fg_px) / reg_px) : 0.0f;

        // Cơ chế 3: Per-Region Fail-Safe Fallback (AI bỏ sót hộp OOD / bọc nilong lạ)
        if (overlap < config_.min_ai_overlap_ratio) {
            if (config_.enable_geo_fallback &&
                estimatePhysicalAreaM2(reg.mask, depth_m, intr) >= config_.min_fallback_area_m2) {
                InstanceMask fb = reg;
                fb.id = next_id++;
                fb.source = MaskSource::GEOMETRY_FALLBACK;
                fused.push_back(std::move(fb));
            }
            continue;
        }

        // Tìm số lượng nhân (seeds) độc lập mà AI nhìn thấy bên trong cùng mặt phẳng 3D này
        cv::Mat labels, stats, centroids;
        const int n_cc = cv::connectedComponentsWithStats(seed_roi, labels, stats, centroids, 4, CV_32S);

        std::vector<int> valid_seeds;
        std::vector<cv::Point2f> seed_centers;
        for (int l = 1; l < n_cc; ++l) {
            if (stats.at<int>(l, cv::CC_STAT_AREA) >= config_.min_seed_pixels) {
                valid_seeds.push_back(l);
                seed_centers.emplace_back(
                    static_cast<float>(centroids.at<double>(l, 0)),
                    static_cast<float>(centroids.at<double>(l, 1)));
            }
        }

        // Nếu AI xác nhận đúng 1 hộp (hoặc 0 seed do boundary hơi dày nhưng overlap cao) -> AI_FUSED
        if (valid_seeds.size() <= 1) {
            InstanceMask ok = reg;
            ok.id = next_id++;
            ok.source = MaskSource::AI_FUSED;
            ok.confidence = static_cast<float>(cv::mean(ai_dense.top_prob, reg.mask)[0]);
            fused.push_back(std::move(ok));
            continue;
        }

        // Cơ chế 2: AI-Guided Coplanar Split — chẻ mảng đồng phẳng thành K hộp độc lập
        std::vector<int> remap(static_cast<size_t>(n_cc), 0);
        for (size_t i = 0; i < valid_seeds.size(); ++i) {
            remap[static_cast<size_t>(valid_seeds[i])] = static_cast<int>(i + 1);
        }

        cv::Mat split_roi = cv::Mat::zeros(roi.height, roi.width, CV_32SC1);
        const cv::Mat dx_roi = has_offsets ? ai_dense.offset_dx(roi) : cv::Mat();
        const cv::Mat dy_roi = has_offsets ? ai_dense.offset_dy(roi) : cv::Mat();

        for (int r = 0; r < roi.height; ++r) {
            const uint8_t* rm = reg_roi.ptr<uint8_t>(r);
            const int* lb = labels.ptr<int>(r);
            const float* dx = has_offsets ? dx_roi.ptr<float>(r) : nullptr;
            const float* dy = has_offsets ? dy_roi.ptr<float>(r) : nullptr;
            int* out_lb = split_roi.ptr<int>(r);

            for (int c = 0; c < roi.width; ++c) {
                if (rm[c] == 0) continue;
                const int mapped = remap[static_cast<size_t>(lb[c])];
                if (mapped > 0) {
                    out_lb[c] = mapped;
                } else {
                    // Gán pixel vùng khe hở bằng vector hướng tâm (c + dx, r + dy)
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

        for (size_t k = 0; k < valid_seeds.size(); ++k) {
            const int kid = static_cast<int>(k + 1);
            cv::Mat sub_mask = cv::Mat::zeros(rows, cols, CV_8UC1);
            cv::Mat sub_roi = (split_roi == kid);
            sub_roi.copyTo(sub_mask(roi));

            if (cv::countNonZero(sub_mask) < config_.min_seed_pixels) continue;

            InstanceMask im;
            im.id = next_id++;
            im.class_id = 0;
            im.source = MaskSource::AI_COPLANAR_SPLIT;
            im.confidence = static_cast<float>(cv::mean(ai_dense.top_prob, sub_mask)[0]);
            im.bbox = cv::boundingRect(sub_mask);
            im.mask = std::move(sub_mask);
            fused.push_back(std::move(im));
        }
    }

    return fused;
}

} // namespace depallet
