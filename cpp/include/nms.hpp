#pragma once
#include "decode.hpp"
#include <opencv2/core.hpp>
#include <vector>

float iou(const cv::Rect2f& a, const cv::Rect2f& b);

std::vector<Detection> nms(std::vector<Detection> detections, float iou_threshold);