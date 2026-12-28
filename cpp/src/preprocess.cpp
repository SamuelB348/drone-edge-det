#include "preprocess.hpp"
#include <opencv2/core.hpp>


std::vector<float> hwc_to_chw(const cv::Mat& img) {
    CV_Assert(img.type() == CV_8UC3);
    const int channel_size = img.rows * img.cols;
    std::vector<float> result(3 * channel_size);

    for (int r = 0; r < img.rows; ++r) {
        for (int c = 0; c < img.cols; ++c) {
            const int position = r * img.cols + c;
            const cv::Vec3b& pixel = img.at<cv::Vec3b>(r, c);
            result[position] = pixel[0];
            result[position + channel_size] = pixel[1];
            result[position + 2 * channel_size] = pixel[2];
        }
    }

    return result;
}
