#include "depallet/obb_ransac.hpp"
#ifdef USE_MINI_GTEST
#define MINI_GTEST_MAIN
#include "mini_gtest.hpp"
#else
#include <gtest/gtest.h>
#endif
#include <opencv2/core.hpp>

TEST(ObbRansacTest, EstimatesBoxDimensionsOnFlatSyntheticTop) {
    depallet::CameraIntrinsics intr;
    intr.fx = 600.0f;
    intr.fy = 600.0f;
    intr.cx = 320.0f;
    intr.cy = 240.0f;
    intr.width = 640;
    intr.height = 480;

    // Tạo ảnh Depth phẳng Z = 1.0 m với mặt hộp kích thước 0.40 m x 0.30 m
    // ở tâm ảnh: 0.40 m -> 240 px, 0.30 m -> 180 px
    cv::Mat depth_m(480, 640, CV_32FC1, cv::Scalar(1.20f));
    cv::Mat mask_img(480, 640, CV_8UC1, cv::Scalar(0));

    const cv::Rect roi(200, 150, 240, 180);
    depth_m(roi).setTo(1.00f);
    mask_img(roi).setTo(255);

    depallet::InstanceMask inst;
    inst.id = 1;
    inst.confidence = 0.95f;
    inst.bbox = roi;
    inst.mask = mask_img;

    depallet::ObbConfig cfg;
    depallet::ObbRansacEstimator estimator(cfg);
    auto box = estimator.estimateBox(inst, depth_m, intr);

    ASSERT_TRUE(box.has_value());
    EXPECT_NEAR(box->length_m, 0.40f, 0.01f);
    EXPECT_NEAR(box->width_m, 0.30f, 0.01f);
    EXPECT_NEAR(box->top_center.z(), 1.00f, 0.005f);
}
