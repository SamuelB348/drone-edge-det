#pragma once
#include <vector>
#include "config.hpp"
#include "decode.hpp"


std::vector<Detection> postprocess(const std::vector<float>& output, float scale, const cv::Size& image_size, const DetectionConfig& config);