#include <gtest/gtest.h>
#include <vector>
#include "nms.hpp"

// A 10x10 box whose left edge is at x.
Detection make_detection(float x, float score, int class_id) {
    return Detection{cv::Rect2f(x, 0.0f, 10.0f, 10.0f), score, class_id};
}

TEST(Iou, IdenticalBoxesGiveOne) {
    const cv::Rect2f box(0.0f, 0.0f, 10.0f, 10.0f);
    EXPECT_FLOAT_EQ(iou(box, box), 1.0f);
}

TEST(Iou, SeparateBoxesGiveZero) {
    const cv::Rect2f a(0.0f, 0.0f, 10.0f, 10.0f);
    const cv::Rect2f b(50.0f, 50.0f, 10.0f, 10.0f);
    EXPECT_FLOAT_EQ(iou(a, b), 0.0f);
}

TEST(Iou, HalfShiftedBoxesGiveOneThird) {
    const cv::Rect2f a(0.0f, 0.0f, 10.0f, 10.0f);
    const cv::Rect2f b(5.0f, 0.0f, 10.0f, 10.0f);
    // shared = 50, union = 100 + 100 - 50 = 150
    EXPECT_FLOAT_EQ(iou(a, b), 1.0f / 3.0f);
}

TEST(Nms, KeepsTheBestOfTwoDuplicates) {
    // The weaker box comes first, so the test fails if nms doesn't sort.
    const auto kept = nms({make_detection(0.0f, 0.6f, 0), make_detection(1.0f, 0.9f, 0)}, 0.5f);
    ASSERT_EQ(kept.size(), 1u);
    EXPECT_FLOAT_EQ(kept[0].final_score, 0.9f);
}

TEST(Nms, KeepsOverlappingBoxesOfDifferentClasses) {
    const auto kept = nms({make_detection(0.0f, 0.6f, 0), make_detection(1.0f, 0.9f, 1)}, 0.5f);
    EXPECT_EQ(kept.size(), 2u);
}

TEST(Nms, KeepsSeparateBoxesOfTheSameClass) {
    const auto kept = nms({make_detection(0.0f, 0.6f, 0), make_detection(50.0f, 0.9f, 0)}, 0.5f);
    EXPECT_EQ(kept.size(), 2u);
}

TEST(Nms, RemovedBoxCannotRemoveAnother) {
    // A overlaps B, B overlaps C, but A and C don't overlap (IoU of neighbours: 1/3).
    const auto kept = nms({make_detection(0.0f, 0.9f, 0),    // A: kept
                           make_detection(5.0f, 0.8f, 0),    // B: removed by A
                           make_detection(10.0f, 0.7f, 0)},  // C: kept
                          0.3f);
    ASSERT_EQ(kept.size(), 2u);
    EXPECT_FLOAT_EQ(kept[0].final_score, 0.9f);
    EXPECT_FLOAT_EQ(kept[1].final_score, 0.7f);
}

TEST(Nms, EmptyInputGivesEmptyOutput) {
    EXPECT_TRUE(nms({}, 0.5f).empty());
}