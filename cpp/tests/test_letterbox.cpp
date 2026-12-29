#include <gtest/gtest.h>
#include "letterbox.hpp"

TEST(Letterbox, OutputIsSquare) {
    EXPECT_EQ(letterbox(cv::Mat::zeros(1920, 1080, CV_8UC3), 640).image.rows, 640);
    EXPECT_EQ(letterbox(cv::Mat::zeros(1920, 1080, CV_8UC3), 640).image.cols, 640);
}

TEST(Letterbox, ScaleIsCorrect) {
    EXPECT_NEAR(letterbox(cv::Mat::zeros(1920, 1080, CV_8UC3), 640).scale, 1.0f / 3.0f, 1e-6);
}

TEST(Letterbox, PortraitIsPaddedRight) {
    cv::Mat image = letterbox(cv::Mat::zeros(532, 300, CV_8UC3), 640).image;
    EXPECT_EQ(image.at<cv::Vec3b>(639, 0), cv::Vec3b(0, 0, 0));
    EXPECT_EQ(image.at<cv::Vec3b>(0, 359), cv::Vec3b(0, 0, 0));
    EXPECT_EQ(image.at<cv::Vec3b>(0, 360), cv::Vec3b(114, 114, 114));
}

TEST(Letterbox, LandscapeIsPaddedBelow) {
    const cv::Mat image = letterbox(cv::Mat::zeros(1080, 1920, CV_8UC3), 640).image;
    EXPECT_EQ(image.at<cv::Vec3b>(0, 639), cv::Vec3b(0, 0, 0));          // last column: image
    EXPECT_EQ(image.at<cv::Vec3b>(359, 0), cv::Vec3b(0, 0, 0));          // last image row
    EXPECT_EQ(image.at<cv::Vec3b>(360, 0), cv::Vec3b(114, 114, 114));    // first padding row
}

TEST(Letterbox, PaddedAreaIsGray) {
    cv::Mat image = letterbox(cv::Mat::zeros(532, 300, CV_8UC3), 640).image;
    EXPECT_EQ(image.at<cv::Vec3b>(639, 639), cv::Vec3b(114, 114, 114));
}

TEST(Letterbox, ThrowsOnEmptyImage) {
    EXPECT_THROW(letterbox(cv::Mat(), 640), cv::Exception);
}

TEST(UnscaleBbox, DividesCoordinatesByScale) {
    cv::Rect2f bbox(10.0f, 20.0f, 30.0f, 40.0f);
    float scale = 2.0f;
    cv::Rect2f unscaled_bbox = unscale_bbox(bbox, scale);
    EXPECT_FLOAT_EQ(unscaled_bbox.x, 5.0f);
    EXPECT_FLOAT_EQ(unscaled_bbox.y, 10.0f);
    EXPECT_FLOAT_EQ(unscaled_bbox.width, 15.0f);
    EXPECT_FLOAT_EQ(unscaled_bbox.height, 20.0f);
}

TEST(ClipBbox, CutsThePartOutsideTheImage) {
    const cv::Rect2f clipped = clip_bbox(cv::Rect2f(-2.0f, 10.0f, 20.0f, 10.0f), cv::Size(100, 50));
    EXPECT_FLOAT_EQ(clipped.x, 0.0f);
    EXPECT_FLOAT_EQ(clipped.y, 10.0f);
    EXPECT_FLOAT_EQ(clipped.width, 18.0f);
    EXPECT_FLOAT_EQ(clipped.height, 10.0f);
}

TEST(ClipBbox, BoxOutsideTheImageHasNoArea) {
    const cv::Rect2f clipped = clip_bbox(cv::Rect2f(200.0f, 200.0f, 10.0f, 10.0f), cv::Size(100, 50));
    EXPECT_FLOAT_EQ(clipped.area(), 0.0f);
}
