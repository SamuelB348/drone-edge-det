#pragma once
#include <opencv2/core.hpp>

struct Image_and_scale {
    cv::Mat image;
    float scale;
};

Image_and_scale letterbox(const cv::Mat& image, int target);

cv::Rect2f unscale_bbox(const cv::Rect2f& bbox, float scale);

cv::Rect2f clip_bbox(const cv::Rect2f& bbox, const cv::Size& image_size);
