#pragma once
#include <opencv2/core.hpp>
#include <vector>

std::vector<float> hwc_to_chw(const cv::Mat& img);