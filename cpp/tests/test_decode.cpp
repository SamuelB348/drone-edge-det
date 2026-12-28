#include <gtest/gtest.h>
#include <cmath>
#include <vector>
#include "decode.hpp"

// A 32x32 input gives grids of 4x4, 2x2 and 1x1: 21 boxes.
// With 2 classes, each box has 7 values.
constexpr int kInputSize = 32;
constexpr int kNumClasses = 2;
constexpr int kValuesPerBox = 5 + kNumClasses;
constexpr int kNumBoxes = 21;

// All zeros, except one object in box 18: stride 16, row 1, column 0.
std::vector<float> make_output() {
    std::vector<float> output(kNumBoxes * kValuesPerBox, 0.0f);
    const int start = 18 * kValuesPerBox;
    output[start + 0] = 0.6f;             // dx
    output[start + 1] = 0.2f;             // dy
    output[start + 2] = 0.0f;             // dw
    output[start + 3] = std::log(2.0f);   // dh
    output[start + 4] = 0.8f;             // objectness
    output[start + 5] = 0.1f;             // class 0
    output[start + 6] = 0.5f;             // class 1
    return output;
}

TEST(Decode, ConvertsOneObjectToPixels) {
    const auto detections = decode(make_output(), kNumClasses, kInputSize, 0.3f);

    ASSERT_EQ(detections.size(), 1u);
    const Detection& d = detections[0];
    // center = ((0.6 + 0) * 16, (0.2 + 1) * 16) = (9.6, 19.2)
    // size   = (exp(0) * 16, exp(log 2) * 16)   = (16, 32)
    EXPECT_NEAR(d.bbox.x, 1.6f, 1e-4);
    EXPECT_NEAR(d.bbox.y, 3.2f, 1e-4);
    EXPECT_NEAR(d.bbox.width, 16.0f, 1e-4);
    EXPECT_NEAR(d.bbox.height, 32.0f, 1e-4);
    EXPECT_NEAR(d.final_score, 0.4f, 1e-6);   // 0.8 * 0.5
    EXPECT_EQ(d.class_id, 1);
}

TEST(Decode, DropsBoxesBelowThreshold) {
    EXPECT_TRUE(decode(make_output(), kNumClasses, kInputSize, 0.5f).empty());
}

TEST(Decode, ThrowsOnWrongOutputSize) {
    const std::vector<float> too_short(10, 0.0f);
    EXPECT_THROW(decode(too_short, kNumClasses, kInputSize, 0.3f), cv::Exception);
}