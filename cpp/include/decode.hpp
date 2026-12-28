#pragma once
#include <vector>
#include <opencv2/core.hpp>

struct Detection {
    cv::Rect2f bbox;
    float final_score;
    int class_id;
};

std::vector<Detection> decode(
    const std::vector<float>& output, 
    int num_classes, 
    int input_size, 
    float detection_threshold
);