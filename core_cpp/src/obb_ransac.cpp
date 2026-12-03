#include "depallet/obb_ransac.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <random>

namespace depallet {

namespace {

inline Eigen::Vector3f backproject(int u, int v, float z_m, const CameraIntrinsics& intr) {
    const float x = (static_cast<float>(u) - intr.cx) * z_m / intr.fx;
    const float y = (static_cast<float>(v) - intr.cy) * z_m / intr.fy;
    return Eigen::Vector3f(x, y, z_m);
}

void buildLocalPlaneAxes(const Eigen::Vector3f& normal,
                         Eigen::Vector3f& u_axis,
                         Eigen::Vector3f& v_axis) {
    const Eigen::Vector3f ref = (std::abs(normal.x()) < 0.9f)
                                    ? Eigen::Vector3f::UnitX()
                                    : Eigen::Vector3f::UnitY();
    u_axis = (ref - ref.dot(normal) * normal).normalized();
    v_axis = normal.cross(u_axis).normalized();
}

} // namespace

ObbRansacEstimator::ObbRansacEstimator(const ObbConfig& config)
    : config_(config) {}

PlaneModel ObbRansacEstimator::fitPlaneRansac(
    const std::vector<Eigen::Vector3f>& points,
    std::vector<int>& inlier_indices) const {
    PlaneModel best_plane;
    inlier_indices.clear();

    if (points.size() < 3) {
        return best_plane;
    }

    std::mt19937 rng(42);
    std::uniform_int_distribution<size_t> dist(0, points.size() - 1);

    size_t best_count = 0;
    for (int iter = 0; iter < config_.ransac_max_iters; ++iter) {
        const size_t i0 = dist(rng);
        const size_t i1 = dist(rng);
        const size_t i2 = dist(rng);
        if (i0 == i1 || i1 == i2 || i0 == i2) {
            continue;
        }

        const Eigen::Vector3f v1 = points[i1] - points[i0];
        const Eigen::Vector3f v2 = points[i2] - points[i0];
        Eigen::Vector3f n = v1.cross(v2);
        const float norm = n.norm();
        if (norm < 1e-6f) {
            continue;
        }
        n /= norm;
        if (n.z() > 0.0f) {
            n = -n; // Hướng về phía camera
        }
        const float d = -n.dot(points[i0]);

        size_t count = 0;
        for (const auto& p : points) {
            if (std::abs(n.dot(p) + d) <= config_.ransac_inlier_thresh_m) {
                ++count;
            }
        }

        if (count > best_count) {
            best_count = count;
            best_plane.normal = n;
            best_plane.d = d;
        }
    }

    if (best_count == 0) {
        return best_plane;
    }

    inlier_indices.reserve(best_count);
    for (size_t i = 0; i < points.size(); ++i) {
        if (std::abs(best_plane.normal.dot(points[i]) + best_plane.d) <=
            config_.ransac_inlier_thresh_m) {
            inlier_indices.push_back(static_cast<int>(i));
        }
    }

    // Tinh chỉnh lại mặt phẳng bằng SVD trên tập inliers
    if (inlier_indices.size() >= 3) {
        Eigen::Vector3f centroid = Eigen::Vector3f::Zero();
        for (int idx : inlier_indices) {
            centroid += points[idx];
        }
        centroid /= static_cast<float>(inlier_indices.size());

        Eigen::MatrixXf centered(inlier_indices.size(), 3);
        for (size_t i = 0; i < inlier_indices.size(); ++i) {
            centered.row(static_cast<Eigen::Index>(i)) =
                (points[inlier_indices[i]] - centroid).transpose();
        }
        Eigen::JacobiSVD<Eigen::MatrixXf> svd(centered, Eigen::ComputeThinV);
        Eigen::Vector3f n = svd.matrixV().col(2).normalized();
        if (n.z() > 0.0f) {
            n = -n;
        }
        best_plane.normal = n;
        best_plane.d = -n.dot(centroid);
    }

    best_plane.inlier_ratio =
        static_cast<float>(inlier_indices.size()) / static_cast<float>(points.size());
    return best_plane;
}

std::optional<Box3D> ObbRansacEstimator::estimateBox(
    const InstanceMask& mask,
    const cv::Mat& depth_m,
    const CameraIntrinsics& intr) const {
    if (mask.mask.empty() || depth_m.empty()) {
        return std::nullopt;
    }

    cv::Mat eroded_mask;
    if (config_.mask_erode_px > 0) {
        const int k = 2 * config_.mask_erode_px + 1;
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(k, k));
        cv::erode(mask.mask, eroded_mask, kernel);
    } else {
        eroded_mask = mask.mask;
    }

    std::vector<Eigen::Vector3f> pts_eroded;
    const cv::Rect roi = mask.bbox & cv::Rect(0, 0, depth_m.cols, depth_m.rows);
    for (int v = roi.y; v < roi.y + roi.height; ++v) {
        const uint8_t* m_ptr = eroded_mask.ptr<uint8_t>(v);
        const float* d_ptr = depth_m.ptr<float>(v);
        for (int u = roi.x; u < roi.x + roi.width; ++u) {
            if (m_ptr[u] > 0 && d_ptr[u] > 0.05f && std::isfinite(d_ptr[u])) {
                pts_eroded.push_back(backproject(u, v, d_ptr[u], intr));
            }
        }
    }

    if (static_cast<int>(pts_eroded.size()) < config_.min_valid_points) {
        return std::nullopt;
    }

    std::vector<int> inlier_indices;
    PlaneModel plane = fitPlaneRansac(pts_eroded, inlier_indices);
    if (static_cast<int>(inlier_indices.size()) < config_.min_valid_points) {
        return std::nullopt;
    }

    // Thu thập tất cả điểm thuộc mặt phẳng trên mask gốc (bao gồm viền sát mép hộp)
    std::vector<Eigen::Vector3f> plane_pts;
    for (int v = roi.y; v < roi.y + roi.height; ++v) {
        const uint8_t* m_ptr = mask.mask.ptr<uint8_t>(v);
        const float* d_ptr = depth_m.ptr<float>(v);
        for (int u = roi.x; u < roi.x + roi.width; ++u) {
            if (m_ptr[u] > 0 && d_ptr[u] > 0.05f && std::isfinite(d_ptr[u])) {
                const Eigen::Vector3f p = backproject(u, v, d_ptr[u], intr);
                if (std::abs(plane.normal.dot(p) + plane.d) <=
                    config_.ransac_inlier_thresh_m * 1.5f) {
                    plane_pts.push_back(p);
                }
            }
        }
    }

    if (plane_pts.size() < 10) {
        return std::nullopt;
    }

    Eigen::Vector3f u_axis, v_axis;
    buildLocalPlaneAxes(plane.normal, u_axis, v_axis);
    const Eigen::Vector3f origin = -plane.d * plane.normal;

    std::vector<cv::Point2f> pts_2d;
    pts_2d.reserve(plane_pts.size());
    cv::Point2f mean_2d(0.0f, 0.0f);
    for (const auto& p : plane_pts) {
        const Eigen::Vector3f rel = p - origin;
        const cv::Point2f pt(rel.dot(u_axis), rel.dot(v_axis));
        pts_2d.push_back(pt);
        mean_2d += pt;
    }
    mean_2d *= (1.0f / static_cast<float>(pts_2d.size()));

    // Lọc bỏ trim_outlier_ratio (mặc định 2%) điểm ngoại lai xa tâm nhất để chống móp góc hộp
    if (config_.trim_outlier_ratio > 0.0f && pts_2d.size() > 50) {
        std::vector<std::pair<float, size_t>> dist_idx;
        dist_idx.reserve(pts_2d.size());
        for (size_t i = 0; i < pts_2d.size(); ++i) {
            const float dx = pts_2d[i].x - mean_2d.x;
            const float dy = pts_2d[i].y - mean_2d.y;
            dist_idx.emplace_back(dx * dx + dy * dy, i);
        }
        const size_t keep_count = std::max<size_t>(
            20, static_cast<size_t>(std::floor(
                    static_cast<float>(pts_2d.size()) * (1.0f - config_.trim_outlier_ratio))));
        std::nth_element(dist_idx.begin(),
                         dist_idx.begin() + static_cast<ptrdiff_t>(keep_count - 1),
                         dist_idx.end(),
                         [](const auto& a, const auto& b) { return a.first < b.first; });
        std::vector<cv::Point2f> trimmed;
        trimmed.reserve(keep_count);
        for (size_t i = 0; i < keep_count; ++i) {
            trimmed.push_back(pts_2d[dist_idx[i].second]);
        }
        pts_2d = std::move(trimmed);
    }

    std::vector<cv::Point2f> hull;
    cv::convexHull(pts_2d, hull);
    if (hull.size() < 3) {
        return std::nullopt;
    }

    const cv::RotatedRect rect = cv::minAreaRect(hull);
    cv::Point2f rect_pts[4];
    rect.points(rect_pts);

    // Xác định cạnh dài (Length) và cạnh ngắn (Width)
    const float w = rect.size.width;
    const float h = rect.size.height;
    const bool w_is_length = (w >= h);
    const float length_m = w_is_length ? w : h;
    const float width_m = w_is_length ? h : w;

    const float angle_rad = rect.angle * static_cast<float>(CV_PI) / 180.0f;
    Eigen::Vector2f dir_2d(std::cos(angle_rad), std::sin(angle_rad));
    if (!w_is_length) {
        dir_2d = Eigen::Vector2f(-dir_2d.y(), dir_2d.x());
    }

    const Eigen::Vector3f box_x = (dir_2d.x() * u_axis + dir_2d.y() * v_axis).normalized();
    const Eigen::Vector3f box_z = plane.normal.normalized();
    const Eigen::Vector3f box_y = box_z.cross(box_x).normalized();

    Eigen::Matrix3f rot;
    rot.col(0) = box_x;
    rot.col(1) = box_y;
    rot.col(2) = box_z;

    Box3D box;
    box.id = mask.id;
    box.confidence = mask.confidence;
    box.length_m = length_m;
    box.width_m = width_m;
    box.top_plane = plane;
    box.top_center = origin + rect.center.x * u_axis + rect.center.y * v_axis;
    box.orientation = Eigen::Quaternionf(rot).normalized();
    box.top_corners_3d.reserve(4);
    for (int i = 0; i < 4; ++i) {
        box.top_corners_3d.push_back(
            origin + rect_pts[i].x * u_axis + rect_pts[i].y * v_axis);
    }

    return box;
}

PlaneModel ObbRansacEstimator::calibrateFloorPlane(
    const std::vector<cv::Mat>& empty_depth_frames,
    const CameraIntrinsics& intr) const {
    std::vector<Eigen::Vector3f> sampled_points;
    for (const auto& depth_m : empty_depth_frames) {
        if (depth_m.empty() || depth_m.type() != CV_32FC1) {
            continue;
        }
        // Lấy mẫu thưa bước 4 pixel để tăng tốc hiệu chuẩn
        for (int v = 0; v < depth_m.rows; v += 4) {
            const float* d_ptr = depth_m.ptr<float>(v);
            for (int u = 0; u < depth_m.cols; u += 4) {
                if (d_ptr[u] > 0.1f && std::isfinite(d_ptr[u])) {
                    sampled_points.push_back(backproject(u, v, d_ptr[u], intr));
                }
            }
        }
    }

    std::vector<int> inliers;
    return fitPlaneRansac(sampled_points, inliers);
}

} // namespace depallet
