#pragma once
#include <opencv2/core.hpp>
#include <vector>
#include "config.hpp"

struct PreprocessResult {
    std::vector<float> channels;
    float scale;
};

PreprocessResult preprocess(const cv::Mat& input_image, const DetectionConfig& config);