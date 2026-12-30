#include "decode.hpp"
#include <vector>
#include <algorithm>
#include <cmath>


std::vector<Detection> decode(
    const std::vector<float>& output, 
    int num_classes, 
    int input_size, 
    float detection_threshold
) {
    std::vector<Detection> detections;
    const int values_per_box = 5 + num_classes;
    size_t i = 0;

    // Size check: 3 levels (P3, P4, P5), or 4 with P2
    size_t expected_boxes_3strides = 0;
    for (const int stride : {8, 16, 32}) {
        const size_t grid_size = input_size / stride;
        expected_boxes_3strides += grid_size * grid_size;
    }
    const size_t p2_grid_size = input_size / 4;
    const size_t expected_boxes_4strides = expected_boxes_3strides + p2_grid_size * p2_grid_size;

    // Same order as the model's outputs: P2 comes last
    std::vector<int> strides = {8, 16, 32};
    if (output.size() == expected_boxes_4strides * values_per_box) {
        strides.push_back(4);
    } else {
        CV_Assert(output.size() == expected_boxes_3strides * values_per_box);
    }

    for (const int stride : strides) {
        const int grid_size = input_size / stride;   // 80, 40, 20
        for (int row = 0; row < grid_size; ++row) {
            for (int col = 0; col < grid_size; ++col) {
                Detection detection;
                cv::Rect2f bbox;
                const float center_x= (output[i] + static_cast<float>(col)) * stride;
                const float center_y = (output[i + 1] + static_cast<float>(row)) * stride;
                bbox.width = std::exp(output[i + 2]) * stride;
                bbox.height = std::exp(output[i + 3]) * stride;
                bbox.x = center_x - bbox.width / 2.0f;
                bbox.y = center_y - bbox.height / 2.0f;
                detection.bbox = bbox;
                const float objectness_score = output[i + 4];
                const auto best_class = std::max_element(output.begin() + i + 5, output.begin() + i + 5 + num_classes);
                const float best_class_score = *best_class;
                detection.final_score = objectness_score * best_class_score;
                detection.class_id = static_cast<int>(std::distance(output.begin() + i + 5, best_class));
                if (detection.final_score >= detection_threshold)
                    detections.push_back(detection);
                i += values_per_box;
            }
        }
    }

    return detections;
}