#include <gtest/gtest.h>
#include <vector>
#include "preprocess.hpp"

TEST(ProcessChannels, StoresChannelsOneAfterTheOther) {
    // 2 rows x 3 columns, each pixel is (B, G, R)
    cv::Mat img(2, 3, CV_8UC3);
    img.at<cv::Vec3b>(0, 0) = cv::Vec3b(1, 11, 21);
    img.at<cv::Vec3b>(0, 1) = cv::Vec3b(2, 12, 22);
    img.at<cv::Vec3b>(0, 2) = cv::Vec3b(3, 13, 23);
    img.at<cv::Vec3b>(1, 0) = cv::Vec3b(4, 14, 24);
    img.at<cv::Vec3b>(1, 1) = cv::Vec3b(5, 15, 25);
    img.at<cv::Vec3b>(1, 2) = cv::Vec3b(6, 16, 26);

    const std::vector<float> expected = {
        1, 2, 3, 4, 5, 6,          // all B, row by row
        11, 12, 13, 14, 15, 16,    // all G
        21, 22, 23, 24, 25, 26     // all R
    };
    EXPECT_EQ(hwc_to_chw(img), expected);
}

TEST(Preprocess, ThrowsOnGrayscaleImage) {
    const cv::Mat gray = cv::Mat::zeros(2, 3, CV_8UC1);
    EXPECT_THROW(hwc_to_chw(gray), cv::Exception);
}