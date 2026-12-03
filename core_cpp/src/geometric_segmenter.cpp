#include "depallet/geometric_segmenter.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <queue>

namespace depallet {

namespace {
constexpr float kDegToRad = 3.14159265358979323846f / 180.0f;

// Giải mã pixel CV_8UC3 từ NormalEstimator ([0..255]) về vector đơn vị [-1..1]
inline Eigen::Vector3f decodeNormal(const cv::Vec3b& px) {
    Eigen::Vector3f n(
        (static_cast<float>(px[0]) / 127.5f) - 1.0f,
        (static_cast<float>(px[1]) / 127.5f) - 1.0f,
        (static_cast<float>(px[2]) / 127.5f) - 1.0f
    );
    const float norm = n.norm();
    return (norm > 1e-4f) ? (n / norm) : Eigen::Vector3f(0.0f, 0.0f, -1.0f);
}

// Ước lượng nhanh độ cao sàn Z (phân vị 95% của ảnh Depth) nếu chưa hiệu chuẩn floor_plane
float estimateFallbackFloorZ(const cv::Mat& depth_m, float min_z, float max_z) {
    std::vector<float> samples;
    samples.reserve(static_cast<size_t>((depth_m.rows / 4) * (depth_m.cols / 4)));
    for (int r = 0; r < depth_m.rows; r += 4) {
        const float* p = depth_m.ptr<float>(r);
        for (int c = 0; c < depth_m.cols; c += 4) {
            if (p[c] >= min_z && p[c] <= max_z) {
                samples.push_back(p[c]);
            }
        }
    }
    if (samples.empty()) return 1.5f;
    const size_t idx = static_cast<size_t>(0.95 * static_cast<double>(samples.size() - 1));
    std::nth_element(samples.begin(), samples.begin() + static_cast<ptrdiff_t>(idx), samples.end());
    return samples[idx];
}
} // namespace

GeometricSegmenter::GeometricSegmenter(const GeometricSegConfig& config)
    : config_(config) {}

GeoSegResult GeometricSegmenter::segment(const cv::Mat& depth_m,
                                         const cv::Mat& normal_map_bgr,
                                         const CameraIntrinsics& intr,
                                         const std::optional<PlaneModel>& floor_plane) const {
    CV_Assert(!depth_m.empty() && depth_m.type() == CV_32FC1);
    CV_Assert(!normal_map_bgr.empty() && normal_map_bgr.type() == CV_8UC3);

    const int rows = depth_m.rows;
    const int cols = depth_m.cols;

    // Lọc làm mịn giữ cạnh (Edge-Preserving 5x5) để triệt tiêu nhiễu Z^2 của D435if trước khi tính pháp tuyến
    cv::Mat depth_smooth = depth_m.clone();
    for (int v = 2; v < rows - 2; ++v) {
        const float* z_row = depth_m.ptr<float>(v);
        float* out_row = depth_smooth.ptr<float>(v);
        for (int u = 2; u < cols - 2; ++u) {
            const float zc = z_row[u];
            if (zc < config_.min_valid_depth_m || zc > config_.max_valid_depth_m) continue;
            float sum = 0.0f;
            int cnt = 0;
            for (int dv = -2; dv <= 2; ++dv) {
                const float* nr = depth_m.ptr<float>(v + dv);
                for (int du = -2; du <= 2; ++du) {
                    const float zn = nr[u + du];
                    if (zn >= config_.min_valid_depth_m && std::abs(zn - zc) <= 0.020f) {
                        sum += zn;
                        cnt++;
                    }
                }
            }
            if (cnt > 0) out_row[u] = sum / static_cast<float>(cnt);
        }
    }

    // Tính lại pháp tuyến mượt từ depth_smooth
    cv::Mat smooth_normal_bgr = normal_map_bgr;
    {
        cv::Mat X(rows, cols, CV_32FC1, cv::Scalar(0.0f));
        cv::Mat Y(rows, cols, CV_32FC1, cv::Scalar(0.0f));
        const float inv_fx_l = 1.0f / intr.fx;
        const float inv_fy_l = 1.0f / intr.fy;
        for (int v = 0; v < rows; ++v) {
            const float* zp = depth_smooth.ptr<float>(v);
            float* xp = X.ptr<float>(v);
            float* yp = Y.ptr<float>(v);
            const float dy = (static_cast<float>(v) - intr.cy) * inv_fy_l;
            for (int u = 0; u < cols; ++u) {
                if (zp[u] > 0.05f) {
                    xp[u] = (static_cast<float>(u) - intr.cx) * inv_fx_l * zp[u];
                    yp[u] = dy * zp[u];
                }
            }
        }
        cv::Mat dXdu, dYdu, dZdu, dXdv, dYdv, dZdv;
        cv::Sobel(X, dXdu, CV_32F, 1, 0, 3);
        cv::Sobel(Y, dYdu, CV_32F, 1, 0, 3);
        cv::Sobel(depth_smooth, dZdu, CV_32F, 1, 0, 3);
        cv::Sobel(X, dXdv, CV_32F, 0, 1, 3);
        cv::Sobel(Y, dYdv, CV_32F, 0, 1, 3);
        cv::Sobel(depth_smooth, dZdv, CV_32F, 0, 1, 3);

        smooth_normal_bgr = cv::Mat(rows, cols, CV_8UC3, cv::Scalar(0, 0, 0));
        for (int v = 0; v < rows; ++v) {
            const float* zp = depth_smooth.ptr<float>(v);
            const float* dxu = dXdu.ptr<float>(v); const float* dyu = dYdu.ptr<float>(v); const float* dzu = dZdu.ptr<float>(v);
            const float* dxv = dXdv.ptr<float>(v); const float* dyv = dYdv.ptr<float>(v); const float* dzv = dZdv.ptr<float>(v);
            cv::Vec3b* bgr = smooth_normal_bgr.ptr<cv::Vec3b>(v);
            for (int u = 0; u < cols; ++u) {
                if (zp[u] <= 0.05f) continue;
                float nx = dyu[u] * dzv[u] - dzu[u] * dyv[u];
                float ny = dzu[u] * dxv[u] - dxu[u] * dzv[u];
                float nz = dxu[u] * dyv[u] - dyu[u] * dxv[u];
                const float norm = std::sqrt(nx * nx + ny * ny + nz * nz);
                if (norm < 1e-6f) continue;
                if (nz > 0.0f) { nx = -nx; ny = -ny; nz = -nz; }
                const float inv_n = 1.0f / norm;
                bgr[u][0] = static_cast<uint8_t>(std::clamp((nx * inv_n * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
                bgr[u][1] = static_cast<uint8_t>(std::clamp((ny * inv_n * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
                bgr[u][2] = static_cast<uint8_t>(std::clamp((nz * inv_n * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            }
        }
    }

    GeoSegResult out;
    out.label_map = cv::Mat::zeros(rows, cols, CV_32SC1);

    const float fallback_floor_z = floor_plane.has_value()
        ? 0.0f
        : estimateFallbackFloorZ(depth_m, config_.min_valid_depth_m, config_.max_valid_depth_m);

    const float cos_max_tilt = std::cos(config_.max_tilt_from_cam_deg * kDegToRad);
    const float cos_neighbor_thresh = std::cos(config_.normal_angle_thresh_deg * kDegToRad);
    const float inv_fx = 1.0f / intr.fx;
    const float inv_fy = 1.0f / intr.fy;

    // 1. Lọc mặt nạ các pixel hợp lệ: nhô cao hơn sàn & có pháp tuyến hướng về camera (mặt đỉnh)
    cv::Mat candidate_mask(rows, cols, CV_8UC1, cv::Scalar(0));
    for (int v = 0; v < rows; ++v) {
        const float* z_row = depth_smooth.ptr<float>(v);
        const cv::Vec3b* n_row = smooth_normal_bgr.ptr<cv::Vec3b>(v);
        uint8_t* c_row = candidate_mask.ptr<uint8_t>(v);

        for (int u = 0; u < cols; ++u) {
            const float z = z_row[u];
            if (z < config_.min_valid_depth_m || z > config_.max_valid_depth_m) continue;

            // Kiểm tra độ cao so với mặt sàn/pallet
            float height_above_floor = 0.0f;
            if (floor_plane.has_value()) {
                const float x = (static_cast<float>(u) - intr.cx) * inv_fx * z;
                const float y = (static_cast<float>(v) - intr.cy) * inv_fy * z;
                const Eigen::Vector3f pt(x, y, z);
                // floor_plane.normal hướng về camera (-Z) -> điểm nhô cao hơn sàn có (n.dot(pt) + d) > 0
                height_above_floor = floor_plane->normal.dot(pt) + floor_plane->d;
            } else {
                height_above_floor = fallback_floor_z - z;
            }
            if (height_above_floor < config_.min_elevated_height_m) continue;

            // Loại bỏ mặt vách dựng đứng (chỉ giữ mặt trên hộp có |nz| >= cos(max_tilt))
            const Eigen::Vector3f n = decodeNormal(n_row[u]);
            if (std::abs(n.z()) < cos_max_tilt) continue;

            c_row[u] = 255;
        }
    }

    // 2. Region Growing 3D (BFS 4-lân cận) dựa trên tính liên tục độ sâu & pháp tuyến
    cv::Mat visited(rows, cols, CV_8UC1, cv::Scalar(0));
    std::queue<cv::Point> q;
    const int du[4] = {-1, 1, 0, 0};
    const int dv[4] = {0, 0, -1, 1};
    int next_label = 1;

    for (int v = 0; v < rows; ++v) {
        const uint8_t* c_row = candidate_mask.ptr<uint8_t>(v);
        const uint8_t* vis_row = visited.ptr<uint8_t>(v);
        for (int u = 0; u < cols; ++u) {
            if (c_row[u] == 0 || vis_row[u] != 0) continue;

            std::vector<cv::Point> cluster;
            visited.at<uint8_t>(v, u) = 1;
            q.emplace(u, v);

            while (!q.empty()) {
                const cv::Point p = q.front();
                q.pop();
                cluster.push_back(p);

                const float z_p = depth_smooth.at<float>(p.y, p.x);
                const Eigen::Vector3f n_p = decodeNormal(smooth_normal_bgr.at<cv::Vec3b>(p.y, p.x));

                for (int k = 0; k < 4; ++k) {
                    const int nu = p.x + du[k];
                    const int nv = p.y + dv[k];
                    if (nu < 0 || nu >= cols || nv < 0 || nv >= rows) continue;
                    if (visited.at<uint8_t>(nv, nu) != 0) continue;
                    if (candidate_mask.at<uint8_t>(nv, nu) == 0) continue;

                    const float z_n = depth_smooth.at<float>(nv, nu);
                    if (std::abs(z_n - z_p) > config_.depth_jump_thresh_m) continue;

                    const Eigen::Vector3f n_n = decodeNormal(smooth_normal_bgr.at<cv::Vec3b>(nv, nu));
                    if (std::abs(n_p.dot(n_n)) < cos_neighbor_thresh) continue;

                    visited.at<uint8_t>(nv, nu) = 1;
                    q.emplace(nu, nv);
                }
            }

            if (static_cast<int>(cluster.size()) < config_.min_cluster_pixels) {
                continue;
            }

            // Ghi nhãn cụm hợp lệ
            const int cur_label = next_label++;
            cv::Mat mask(rows, cols, CV_8UC1, cv::Scalar(0));
            int min_x = cols, min_y = rows, max_x = 0, max_y = 0;
            for (const auto& pt : cluster) {
                out.label_map.at<int>(pt.y, pt.x) = cur_label;
                mask.at<uint8_t>(pt.y, pt.x) = 255;
                min_x = std::min(min_x, pt.x);
                min_y = std::min(min_y, pt.y);
                max_x = std::max(max_x, pt.x);
                max_y = std::max(max_y, pt.y);
            }

            InstanceMask im;
            im.id = cur_label;
            im.class_id = 0;
            im.confidence = 0.75f; // Độ tin cậy cơ sở của nhánh hình học 3D
            im.source = MaskSource::GEOMETRY_FALLBACK;
            im.bbox = cv::Rect(min_x, min_y, max_x - min_x + 1, max_y - min_y + 1);
            im.mask = std::move(mask);
            out.regions.push_back(std::move(im));
        }
    }

    return out;
}

} // namespace depallet
