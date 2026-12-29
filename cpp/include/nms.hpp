#pragma once
#include "decode.hpp"
#include <opencv2/core.hpp>
#include <vector>

float iou(const cv::Rect2f& a, const cv::Rect2f& b);

cv::Rect2f clip_bbox(const cv::Rect2f& bbox, const cv::Size& image_size);

std::vector<Detection> nms(std::vector<Detection> detections, float iou_threshold);