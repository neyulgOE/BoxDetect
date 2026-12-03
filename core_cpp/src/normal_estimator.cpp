#include "depallet/onnx_segmenter.hpp"
#include <opencv2/imgproc.hpp>
#include <cmath>

namespace depallet {

cv::Mat NormalEstimator::computeSurfaceNormal(const cv::Mat& depth_m,
                                            const CameraIntrinsics& intr,
                                            int sobel_ksize) {
    CV_Assert(!depth_m.empty() && depth_m.type() == CV_32FC1);

    const int rows = depth_m.rows;
    const int cols = depth_m.cols;

    // Xây dựng 3 kênh tọa độ X, Y, Z trong không gian camera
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
            x_ptr[u] = (static_cast<float>(u) - intr.cx) * inv_fx * z;
            y_ptr[u] = dy * z;
        }
    }

    // Đạo hàm không gian theo u và v bằng Sobel
    cv::Mat dXdu, dYdu, dZdu;
    cv::Mat dXdv, dYdv, dZdv;
    cv::Sobel(X, dXdu, CV_32F, 1, 0, sobel_ksize);
    cv::Sobel(Y, dYdu, CV_32F, 1, 0, sobel_ksize);
    cv::Sobel(Z, dZdu, CV_32F, 1, 0, sobel_ksize);

    cv::Sobel(X, dXdv, CV_32F, 0, 1, sobel_ksize);
    cv::Sobel(Y, dYdv, CV_32F, 0, 1, sobel_ksize);
    cv::Sobel(Z, dZdv, CV_32F, 0, 1, sobel_ksize);

    cv::Mat normal_map(rows, cols, CV_8UC3, cv::Scalar(128, 128, 128));

    for (int v = 0; v < rows; ++v) {
        const float* z_ptr = Z.ptr<float>(v);
        const float* dxu = dXdu.ptr<float>(v);
        const float* dyu = dYdu.ptr<float>(v);
        const float* dzu = dZdu.ptr<float>(v);
        const float* dxv = dXdv.ptr<float>(v);
        const float* dyv = dYdv.ptr<float>(v);
        const float* dzv = dZdv.ptr<float>(v);
        cv::Vec3b* out = normal_map.ptr<cv::Vec3b>(v);

        for (int u = 0; u < cols; ++u) {
            if (z_ptr[u] <= 0.05f || !std::isfinite(z_ptr[u])) {
                out[u] = cv::Vec3b(0, 0, 0);
                continue;
            }

            // Tích có hướng: dP/du x dP/dv
            float nx = dyu[u] * dzv[u] - dzu[u] * dyv[u];
            float ny = dzu[u] * dxv[u] - dxu[u] * dzv[u];
            float nz = dxu[u] * dyv[u] - dyu[u] * dxv[u];

            const float norm = std::sqrt(nx * nx + ny * ny + nz * nz);
            if (norm < 1e-6f) {
                out[u] = cv::Vec3b(128, 128, 128);
                continue;
            }

            // Đảm bảo pháp tuyến hướng về phía camera (nz < 0)
            if (nz > 0.0f) {
                nx = -nx;
                ny = -ny;
                nz = -nz;
            }

            const float inv_n = 1.0f / norm;
            out[u][0] = static_cast<uint8_t>(std::clamp((nx * inv_n * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            out[u][1] = static_cast<uint8_t>(std::clamp((ny * inv_n * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
            out[u][2] = static_cast<uint8_t>(std::clamp((nz * inv_n * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f));
        }
    }

    return normal_map;
}

} // namespace depallet
