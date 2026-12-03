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
}
