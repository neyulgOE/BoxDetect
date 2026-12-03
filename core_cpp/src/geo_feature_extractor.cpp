#include "depallet/geo_feature_extractor.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

namespace depallet {

namespace {

float estimateFloorZFallback(const cv::Mat& depth_m) {
    std::vector<float> samples;
    samples.reserve(static_cast<size_t>((depth_m.rows / 4) * (depth_m.cols / 4)));
    for (int r = 0; r < depth_m.rows; r += 4) {
        const float* p = depth_m.ptr<float>(r);
        for (int c = 0; c < depth_m.cols; c += 4) {
            if (p[c] > 0.15f && p[c] < 3.5f && std::isfinite(p[c])) {
                samples.push_back(p[c]);
            }
        }
    }
    if (samples.empty()) return 1.25f;
    const size_t idx = static_cast<size_t>(0.95 * static_cast<double>(samples.size() - 1));
    std::nth_element(samples.begin(), samples.begin() + static_cast<ptrdiff_t>(idx), samples.end());
    return samples[idx];
}

} // namespace

cv::Mat GeoFeatureExtractor::extract6Ch(const cv::Mat& depth_m,
                                        const CameraIntrinsics& intr,
                                        const std::optional<PlaneModel>& floor_plane,
                                        cv::Mat* normal_bgr_out,
                                        int sobel_ksize) {
    CV_Assert(!depth_m.empty() && depth_m.type() == CV_32FC1);

    const int rows = depth_m.rows;
    const int cols = depth_m.cols;

    cv::Mat X(rows, cols, CV_32FC1);
    cv::Mat Y(rows, cols, CV_32FC1);
    const cv::Mat& Z = depth_m;

    const float inv_fx = 1.0f / intr.fx;
    const float inv_fy = 1.0f / intr.fy;

    for (int v = 0; v < rows; ++v) {
        const float* z_ptr = Z.ptr<float>(v);
        float* x_ptr = X.ptr<float>(v);
        float* y_ptr = Y.ptr<float>(v);
        const float dy = (static_cast<float>(v) - intr.cy) * inv_fy;
        for (int u = 0; u < cols; ++u) {
            const float z = z_ptr[u];
            if (z > 0.05f && std::isfinite(z)) {
                x_ptr[u] = (static_cast<float>(u) - intr.cx) * inv_fx * z;
                y_ptr[u] = dy * z;
            } else {
                x_ptr[u] = 0.0f;
                y_ptr[u] = 0.0f;
            }
        }
    }

    cv::Mat dXdu, dYdu, dZdu, dXdv, dYdv, dZdv;
    cv::Sobel(X, dXdu, CV_32F, 1, 0, sobel_ksize);
    cv::Sobel(Y, dYdu, CV_32F, 1, 0, sobel_ksize);
    cv::Sobel(Z, dZdu, CV_32F, 1, 0, sobel_ksize);

    cv::Sobel(X, dXdv, CV_32F, 0, 1, sobel_ksize);
    cv::Sobel(Y, dYdv, CV_32F, 0, 1, sobel_ksize);
    cv::Sobel(Z, dZdv, CV_32F, 0, 1, sobel_ksize);

    cv::Mat nx_mat(rows, cols, CV_32FC1, cv::Scalar(0.0f));
    cv::Mat ny_mat(rows, cols, CV_32FC1, cv::Scalar(0.0f));
    cv::Mat nz_mat(rows, cols, CV_32FC1, cv::Scalar(-1.0f));

    if (normal_bgr_out) {
        *normal_bgr_out = cv::Mat(rows, cols, CV_8UC3, cv::Scalar(0, 0, 0));
    }

    for (int v = 0; v < rows; ++v) {
        const float* z_ptr = Z.ptr<float>(v);
        const float* dxu = dXdu.ptr<float>(v);
        const float* dyu = dYdu.ptr<float>(v);
        const float* dzu = dZdu.ptr<float>(v);
        const float* dxv = dXdv.ptr<float>(v);
        const float* dyv = dYdv.ptr<float>(v);
        const float* dzv = dZdv.ptr<float>(v);

        float* nxp = nx_mat.ptr<float>(v);
        float* nyp = ny_mat.ptr<float>(v);
        float* nzp = nz_mat.ptr<float>(v);
        cv::Vec3b* bgr = normal_bgr_out ? normal_bgr_out->ptr<cv::Vec3b>(v) : nullptr;

        for (int u = 0; u < cols; ++u) {
            if (z_ptr[u] <= 0.05f || !std::isfinite(z_ptr[u])) {
                continue;
            }
            float nx = dyu[u] * dzv[u] - dzu[u] * dyv[u];
            float ny = dzu[u] * dxv[u] - dxu[u] * dzv[u];
            float nz = dxu[u] * dyv[u] - dyu[u] * dxv[u];
            const float norm = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (norm < 1e-6f) {
                if (bgr) bgr[u] = cv::Vec3b(128, 128, 0);
                continue;
            }
            if (nz > 0.0f) {
                nx = -nx;
                ny = -ny;
                nz = -nz;
            }
            const float inv_n = 1.0f / norm;
            nx *= inv_n;
            ny *= inv_n;
            nz *= inv_n;

            nxp[u] = nx;
            nyp[u] = ny;
            nzp[u] = nz;

            if (bgr) {
                bgr[u][0] = static_cast<uint8_t>(std::clamp((nx * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
                bgr[u][1] = static_cast<uint8_t>(std::clamp((ny * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
                bgr[u][2] = static_cast<uint8_t>(std::clamp((nz * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            }
        }
    }

    const float fallback_floor_z = floor_plane.has_value() ? 0.0f : estimateFloorZFallback(Z);

    cv::Mat feat6(rows, cols, CV_32FC(6), cv::Scalar::all(0.0f));
    const int du[4] = {-1, 1, 0, 0};
    const int dv[4] = {0, 0, -1, 1};

    for (int v = 0; v < rows; ++v) {
        const float* zp = Z.ptr<float>(v);
        const float* xp = X.ptr<float>(v);
        const float* yp = Y.ptr<float>(v);
        const float* nxp = nx_mat.ptr<float>(v);
        const float* nyp = ny_mat.ptr<float>(v);
        const float* nzp = nz_mat.ptr<float>(v);
        cv::Vec<float, 6>* out = feat6.ptr<cv::Vec<float, 6>>(v);

        for (int u = 0; u < cols; ++u) {
            const float z = zp[u];
            if (z <= 0.05f || !std::isfinite(z)) continue;

            float h_elev = 0.0f;
            if (floor_plane.has_value()) {
                const Eigen::Vector3f pt(xp[u], yp[u], z);
                h_elev = floor_plane->normal.dot(pt) + floor_plane->d;
            } else {
                h_elev = fallback_floor_z - z;
            }

            // Độ gãy góc nhị diện (1 - |n_p . n_q|) + bậc độ sâu cục bộ
            float max_dihedral = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const int nu = u + du[k];
                const int nv = v + dv[k];
                if (nu < 0 || nu >= cols || nv < 0 || nv >= rows) continue;
                const float zn = Z.at<float>(nv, nu);
                if (zn <= 0.05f || !std::isfinite(zn)) {
                    max_dihedral = std::max(max_dihedral, 0.8f);
                    continue;
                }
                const float dot_n = std::abs(
                    nxp[u] * nx_mat.at<float>(nv, nu) +
                    nyp[u] * ny_mat.at<float>(nv, nu) +
                    nzp[u] * nz_mat.at<float>(nv, nu));
                const float dihedral = 1.0f - std::clamp(dot_n, 0.0f, 1.0f);
                const float step = 25.0f * std::abs(z - zn);
                max_dihedral = std::max(max_dihedral, dihedral + step);
            }

            out[u][0] = std::clamp(xp[u], -1.5f, 1.5f);
            out[u][1] = std::clamp(yp[u], -1.5f, 1.5f);
            out[u][2] = std::clamp(h_elev, 0.0f, 1.5f);
            out[u][3] = nxp[u];
            out[u][4] = nyp[u];
            out[u][5] = std::clamp(max_dihedral, 0.0f, 1.5f);
        }
    }

    return feat6;
}

} // namespace depallet
