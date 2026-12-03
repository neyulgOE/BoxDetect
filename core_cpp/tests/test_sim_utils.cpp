#include "depallet/geo_feature_extractor.hpp"
#include "depallet/sim/analytical_projector.hpp"
#include "depallet/sim/d435_noise_model.hpp"
#include "depallet/sim/pallet_packer.hpp"
#ifdef USE_MINI_GTEST
#include "mini_gtest.hpp"
#else
#include <gtest/gtest.h>
#endif
#include <opencv2/core.hpp>

TEST(SimUtilsTest, PalletPackerGeneratesAllThreeScenariosAndValidXml) {
    depallet::sim::PalletPacker packer;
    for (auto sc : {depallet::sim::ScenarioType::HomogeneousZeroGap,
                    depallet::sim::ScenarioType::MixedSkuLayered,
                    depallet::sim::ScenarioType::UnstructuredTilted}) {
        auto layout = packer.generateLayout(sc, 2, 1234u);
        EXPECT_FALSE(layout.boxes.empty());
        for (const auto& b : layout.boxes) {
            EXPECT_GT(b.length_m, 0.05f);
            EXPECT_GT(b.width_m, 0.05f);
            EXPECT_GT(b.height_m, 0.05f);
            EXPECT_GE(b.length_m, b.width_m);
        }
        std::string xml = packer.buildMjcfXml(layout, true);
        EXPECT_NE(xml.find("<mujoco"), std::string::npos);
        EXPECT_NE(xml.find("d435if_cam"), std::string::npos);
        EXPECT_NE(xml.find("suction_head"), std::string::npos);
    }
}

TEST(SimUtilsTest, D435NoiseModelAddsZ2NoiseAndOcclusionShadow) {
    depallet::CameraIntrinsics intr;
    cv::Mat depth_clean(480, 640, CV_32FC1, cv::Scalar(1.20f));
    // Tạo 1 hộp cao hơn nền 0.20 m để sinh vùng khuất stereo ở mép phải
    depth_clean(cv::Rect(200, 150, 200, 180)).setTo(1.00f);

    depallet::sim::D435NoiseModel model;
    cv::Mat noisy = model.apply(depth_clean, intr, 42u);

    ASSERT_EQ(noisy.size(), depth_clean.size());
    ASSERT_EQ(noisy.type(), CV_32FC1);

    // Phải có một số pixel bị mất depth (0.0) do occlusion shadow / specular holes
    int zero_count = 0;
    for (int r = 0; r < noisy.rows; ++r) {
        const float* p = noisy.ptr<float>(r);
        for (int c = 0; c < noisy.cols; ++c) {
            if (p[c] == 0.0f) zero_count++;
        }
    }
    EXPECT_GT(zero_count, 50);
}

TEST(SimUtilsTest, AnalyticalProjectorAndGeoFeatureExtractorWorkInRam) {
    depallet::CameraIntrinsics intr;
    intr.fx = 608.215f;
    intr.fy = 608.128f;
    intr.cx = 341.473f;
    intr.cy = 228.438f;
    intr.width = 640;
    intr.height = 480;

    depallet::sim::SettledBoxState b1;
    b1.id = 1;
    b1.length_m = 0.30f;
    b1.width_m = 0.20f;
    b1.height_m = 0.15f;
    b1.pos_world = Eigen::Vector3f(-0.151f, 0.0f, 0.14f + 0.075f);

    depallet::sim::SettledBoxState b2 = b1;
    b2.id = 2;
    b2.pos_world = Eigen::Vector3f(0.151f, 0.0f, 0.14f + 0.075f); // Khe hở ~2 mm

    Eigen::Vector3f cam_pos(0.0f, 0.0f, 1.20f);
    // Camera nhìn thẳng xuống (-Z world -> +Z cam, +Y down -> -Y world)
    Eigen::Matrix3f R_world_cam = Eigen::Matrix3f::Identity();
    R_world_cam(1, 1) = -1.0f;
    R_world_cam(2, 2) = -1.0f;

    depallet::sim::AnalyticalProjector projector;
    auto proj = projector.project({b1, b2}, cam_pos, R_world_cam, intr, 77u);
    ASSERT_FALSE(proj.depth_clean_m.empty());
    EXPECT_GT(cv::countNonZero(proj.top_instance_id == 1), 500);
    EXPECT_GT(cv::countNonZero(proj.top_instance_id == 2), 500);

    cv::Mat normal_bgr;
    cv::Mat feat6 = depallet::GeoFeatureExtractor::extract6Ch(
        proj.depth_clean_m, intr, proj.floor_plane_cam, &normal_bgr, 3);
    ASSERT_EQ(feat6.type(), CV_32FC(6));
    ASSERT_EQ(normal_bgr.type(), CV_8UC3);
}
