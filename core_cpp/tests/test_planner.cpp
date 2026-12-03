#include "depallet/depallet_planner.hpp"
#ifdef USE_MINI_GTEST
#include "mini_gtest.hpp"
#else
#include <gtest/gtest.h>
#endif

TEST(DepalletPlannerTest, PrioritizesTopBoxOverLowerBox) {
    depallet::PlannerConfig cfg;
    depallet::DepalletPlanner planner(cfg);

    depallet::Box3D lower;
    lower.id = 1;
    lower.length_m = 0.40f;
    lower.width_m = 0.30f;
    lower.top_center = Eigen::Vector3f(0.0f, 0.0f, 1.10f);

    depallet::Box3D upper;
    upper.id = 2;
    upper.length_m = 0.30f;
    upper.width_m = 0.25f;
    upper.top_center = Eigen::Vector3f(0.02f, 0.01f, 0.90f); // Gần camera hơn -> cao hơn

    depallet::CameraIntrinsics intr;
    cv::Mat dummy_depth(480, 640, CV_32FC1, cv::Scalar(1.2f));

    const auto plan = planner.plan({lower, upper}, dummy_depth, intr);
    ASSERT_FALSE(plan.empty());
    EXPECT_EQ(plan.front().box_id, 2);
    EXPECT_EQ(plan.front().pick_order, 1);
    EXPECT_TRUE(plan.front().is_collision_free);
}

TEST(DepalletPlannerTest, CollisionAxisPointsTowardCameraNotFloor) {
    depallet::PlannerConfig cfg;
    cfg.max_offset_ratio = 0.0f; // Tắt offset để kiểm tra trực tiếp tại tâm hộp
    depallet::DepalletPlanner planner(cfg);

    depallet::Box3D top_box;
    top_box.id = 1;
    top_box.length_m = 0.30f;
    top_box.width_m = 0.25f;
    top_box.top_center = Eigen::Vector3f(0.0f, 0.0f, 1.00f);
    top_box.top_plane.normal = Eigen::Vector3f(0.0f, 0.0f, -1.0f); // Hướng về camera

    // Ảnh depth là mặt sàn xa hơn hộp (1.20 m) -> KHÔNG được báo va chạm
    depallet::CameraIntrinsics intr;
    cv::Mat floor_depth(480, 640, CV_32FC1, cv::Scalar(1.20f));
    const auto plan_clear = planner.plan({top_box}, floor_depth, intr);
    ASSERT_EQ(plan_clear.size(), 1u);
    EXPECT_TRUE(plan_clear.front().is_collision_free);

    // Đặt vật cản thực sự nhô cao hơn hộp (0.90 m) ngay trên đầu hút -> PHẢI báo va chạm
    cv::Mat blocked_depth = floor_depth.clone();
    blocked_depth(cv::Rect(300, 220, 40, 40)).setTo(0.90f);
    const auto plan_blocked = planner.plan({top_box}, blocked_depth, intr);
    ASSERT_EQ(plan_blocked.size(), 1u);
    EXPECT_FALSE(plan_blocked.front().is_collision_free);
}

TEST(DepalletPlannerTest, IgnoresSmallDepthNoiseOnTopFace) {
    depallet::PlannerConfig cfg;
    cfg.max_offset_ratio = 0.0f;
    depallet::DepalletPlanner planner(cfg);

    depallet::Box3D box;
    box.id = 1;
    box.length_m = 0.30f;
    box.width_m = 0.25f;
    box.top_center = Eigen::Vector3f(0.0f, 0.0f, 1.00f);
    box.top_plane.normal = Eigen::Vector3f(0.0f, 0.0f, -1.0f);

    depallet::CameraIntrinsics intr;
    // Giả lập nhiễu D435if nhô lên 10 mm trên mặt nắp hộp -> vẫn phải an toàn
    cv::Mat noisy_depth(480, 640, CV_32FC1, cv::Scalar(0.990f));
    const auto plan = planner.plan({box}, noisy_depth, intr);
    ASSERT_EQ(plan.size(), 1u);
    EXPECT_TRUE(plan.front().is_collision_free);
}
