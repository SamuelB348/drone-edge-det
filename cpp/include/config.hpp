#pragma once

struct DetectionConfig {
    int num_classes;
    int input_size;
    float detection_threshold;
    float nms_iou_threshold;
};