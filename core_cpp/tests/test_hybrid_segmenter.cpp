#include "depallet/hybrid_segmenter.hpp"
#include "depallet/onnx_segmenter.hpp"
#ifdef USE_MINI_GTEST
#include "mini_gtest.hpp"
#else
#include <gtest/gtest.h>
#endif
#include <opencv2/core.hpp>

TEST(HybridSegmenterTest, ZeroAiModeSeparatesBoxesAtDifferentHeights) {
    depallet::CameraIntrinsics intr;
    cv::Mat depth_m(480, 640, CV_32FC1, cv::Scalar(1.30f));

    // Hộp 1 ở độ sâu 1.10 m, Hộp 2 ở độ sâu 0.95 m (chạm biên nhau nhưng khác tầng)
    depth_m(cv::Rect(100, 140, 160, 160)).setTo(1.10f);
    depth_m(cv::Rect(260, 140, 160, 160)).setTo(0.95f);

    cv::Mat normal_map = depallet::NormalEstimator::computeSurfaceNormal(depth_m, intr, 3);

    depallet::PlaneModel floor;
    floor.normal = Eigen::Vector3f(0.0f, 0.0f, -1.0f);
    floor.d = 1.30f;

    depallet::GeometricSegmenter geo;
    auto res = geo.segment(depth_m, normal_map, intr, floor);
    EXPECT_EQ(res.regions.size(), 2u);
}

TEST(HybridSegmenterTest, CoplanarSplitAndOodFallbackWorkTogether) {
    depallet::CameraIntrinsics intr;
    cv::Mat depth_m(480, 640, CV_32FC1, cv::Scalar(1.30f));

    // Cụm A: 2 hộp ĐỒNG PHẲNG xếp khít 0 mm ở Z = 1.05 m (từ x=80..280)
    depth_m(cv::Rect(80, 120, 200, 140)).setTo(1.05f);
    // Cụm B: 1 hộp OOD (AI bỏ sót hoàn toàn) ở Z = 1.05 m (từ x=380..520)
    depth_m(cv::Rect(380, 120, 140, 140)).setTo(1.05f);

    cv::Mat normal_map = depallet::NormalEstimator::computeSurfaceNormal(depth_m, intr, 3);

    depallet::PlaneModel floor;
    floor.normal = Eigen::Vector3f(0.0f, 0.0f, -1.0f);
    floor.d = 1.30f;

    depallet::GeometricSegmenter geo_seg;
    auto geo_res = geo_seg.segment(depth_m, normal_map, intr, floor);
    ASSERT_EQ(geo_res.regions.size(), 2u); // Hình học thấy 1 mảng lớn (gộp 2 hộp) + 1 hộp OOD

    // Giả lập đầu ra Center-Boundary Net:
    // - Nhìn thấy Cụm A và kẻ ranh giới boundary ở x = 180 (chẻ đôi Cụm A)
    // - Hoàn toàn MÙ với Cụm B (top_prob = 0)
    depallet::CenterBoundaryOutput ai;
    ai.valid = true;
    ai.top_prob = cv::Mat::zeros(480, 640, CV_32FC1);
    ai.boundary_prob = cv::Mat::zeros(480, 640, CV_32FC1);
    ai.offset_dx = cv::Mat::zeros(480, 640, CV_32FC1);
    ai.offset_dy = cv::Mat::zeros(480, 640, CV_32FC1);

    ai.top_prob(cv::Rect(80, 120, 200, 140)).setTo(0.92f);
    ai.boundary_prob(cv::Rect(177, 120, 6, 140)).setTo(0.95f); // Khe hở giữa 2 hộp

    depallet::SegmenterConfig ai_cfg;
    depallet::GeometricSegConfig geo_cfg;
    depallet::HybridConfig hyb_cfg;
    hyb_cfg.enable_ai = false; // Không nạp file ONNX trong unit test, gọi thẳng fuse()
    hyb_cfg.enable_geo_fallback = true;

    depallet::HybridSegmenter hybrid(ai_cfg, geo_cfg, hyb_cfg);
    auto masks = hybrid.fuse(ai, geo_res, depth_m, intr);

    // Kết quả mong đợi: 2 hộp AI_COPLANAR_SPLIT + 1 hộp GEOMETRY_FALLBACK = 3 hộp
    ASSERT_EQ(masks.size(), 3u);
    int split_cnt = 0;
    int fb_cnt = 0;
    for (const auto& m : masks) {
        if (m.source == depallet::MaskSource::AI_COPLANAR_SPLIT) split_cnt++;
        if (m.source == depallet::MaskSource::GEOMETRY_FALLBACK) fb_cnt++;
    }
    EXPECT_EQ(split_cnt, 2);
    EXPECT_EQ(fb_cnt, 1);
}
