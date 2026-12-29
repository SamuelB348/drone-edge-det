#include "preprocess.hpp"
#include "letterbox.hpp"
#include "channels.hpp"
#include <opencv2/core.hpp>
#include <vector>


PreprocessResult preprocess(const cv::Mat& input_image, const DetectionConfig& config) {
    const Image_and_scale resized_image = letterbox(input_image, config.input_size);
    std::vector<float> channels = hwc_to_chw(resized_image.image);
    return PreprocessResult{channels, resized_image.scale};
}