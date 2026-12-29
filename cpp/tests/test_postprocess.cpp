#include <gtest/gtest.h>
#include <vector>
#include "postprocess.hpp"

// Same small model as in test_decode.cpp: 32x32 input, 2 classes, 21 boxes.
const DetectionConfig kConfig{
    2,       // num_classes
    32,      // input_size
    0.3f,    // detection_threshold
    0.45f    // nms_iou_threshold
};
constexpr int kNumValues = 21 * 7;

// Writes one 16x16 object of class 1 into the given box (stride 16 grid: boxes 16 to 19).
void add_object(std::vector<float>& output, int box, float dx, float dy, float objectness) {
    const int start = box * 7;
    output[start + 0] = dx;
    output[start + 1] = dy;
    output[start + 2] = 0.0f;         // width  = exp(0) * 16 = 16
    output[start + 3] = 0.0f;         // height = exp(0) * 16 = 16
    output[start + 4] = objectness;
    output[start + 6] = 1.0f;         // class 1
}

TEST(Postprocess, RemovesDuplicates) {
    std::vector<float> output(kNumValues, 0.0f);
    // Both centers are at x = 9.6: (0.6 + 0) * 16 and (-0.4 + 1) * 16.
    add_object(output, 18, 0.6f, 0.2f, 0.7f);     // row 1, column 0
    add_object(output, 19, -0.4f, 0.2f, 0.9f);    // row 1, column 1

    const auto detections = postprocess(output, 1.0f, cv::Size(32, 32), kConfig);
    ASSERT_EQ(detections.size(), 1u);
    EXPECT_FLOAT_EQ(detections[0].final_score, 0.9f);
    EXPECT_EQ(detections[0].class_id, 1);
}

TEST(Postprocess, ReturnsBoxesInOriginalImageCoordinates) {
    std::vector<float> output(kNumValues, 0.0f);
    add_object(output, 18, 0.6f, 0.2f, 0.9f);
    // In the 32x32 input, the box is (1.6, 11.2), 16 x 16.
    // The original is 64x64, so scale = 0.5 and everything doubles.
    const auto detections = postprocess(output, 0.5f, cv::Size(64, 64), kConfig);
    ASSERT_EQ(detections.size(), 1u);
    EXPECT_NEAR(detections[0].bbox.x, 3.2f, 1e-4);
    EXPECT_NEAR(detections[0].bbox.y, 22.4f, 1e-4);
    EXPECT_NEAR(detections[0].bbox.width, 32.0f, 1e-4);
    EXPECT_NEAR(detections[0].bbox.height, 32.0f, 1e-4);
}

TEST(Postprocess, TrimsBoxesAtTheImageEdge) {
    std::vector<float> output(kNumValues, 0.0f);
    add_object(output, 18, 0.6f, 0.2f, 0.9f);
    // The image is only 40 pixels tall: the box goes from y = 22.4 to 54.4, so it's cut at 40.
    const auto detections = postprocess(output, 0.5f, cv::Size(64, 40), kConfig);
    ASSERT_EQ(detections.size(), 1u);
    EXPECT_NEAR(detections[0].bbox.y, 22.4f, 1e-4);
    EXPECT_NEAR(detections[0].bbox.height, 17.6f, 1e-4);
}

TEST(Postprocess, DropsBoxesOutsideTheImage) {
    std::vector<float> output(kNumValues, 0.0f);
    add_object(output, 18, 0.6f, 0.2f, 0.9f);
    // The image is 16 pixels tall, and the box starts at y = 22.4, in the grey padding.
    EXPECT_TRUE(postprocess(output, 0.5f, cv::Size(64, 16), kConfig).empty());
}