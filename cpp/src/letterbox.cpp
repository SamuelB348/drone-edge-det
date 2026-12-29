#include "letterbox.hpp"
#include <algorithm>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>


Image_and_scale letterbox(const cv::Mat& image, int target) {
    CV_Assert(!image.empty() && target > 0);

    cv::Mat resized_image;
    const int image_width = image.cols;
    const int image_height = image.rows;
    const int longest_side = std::max(image_width, image_height);
    const float scale = static_cast<float>(target) / longest_side;
    const int new_width = target * image_width / longest_side;
    const int new_height = target * image_height / longest_side;

    cv::resize(image, resized_image, cv::Size(new_width, new_height));

    cv::Mat padded_image(target, target, image.type(), cv::Scalar(114, 114, 114));
    cv::Rect roi(0, 0, new_width, new_height);
    resized_image.copyTo(padded_image(roi));
    return Image_and_scale{padded_image, scale};
}


cv::Rect2f unscale_bbox(const cv::Rect2f& bbox, float scale) {
    return cv::Rect2f(bbox.x / scale, bbox.y / scale, bbox.width / scale, bbox.height / scale);
}

cv::Rect2f clip_bbox(const cv::Rect2f& bbox, const cv::Size& image_size) {
    const cv::Rect2f image_rect(0.0f, 0.0f, static_cast<float>(image_size.width), static_cast<float>(image_size.height));
    return bbox & image_rect;
}
