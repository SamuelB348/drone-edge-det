#include <gtest/gtest.h>
#include "letterbox.hpp"

TEST(Dummy, OnePlusOne) {
    EXPECT_EQ(letterbox(cv::Mat::zeros(532, 300, CV_8UC3), 640).image.rows, 640);
}