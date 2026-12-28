#include "nms.hpp"
#include <algorithm>


float iou(const cv::Rect2f& a, const cv::Rect2f& b) {
    const float area_a = a.area();
    const float area_b = b.area();
    const float shared_area = (a & b).area();
    const float union_area = area_a + area_b - shared_area;
    if (union_area <= 0.0f) {
        return 0.0f;
    }
    return shared_area / union_area;
}

std::vector<Detection> nms(std::vector<Detection> detections, float iou_threshold) {
    std::sort(detections.begin(), detections.end(),
          [](const Detection& a, const Detection& b) {
              return a.final_score > b.final_score;
          });

    std::vector<Detection> result;
    for (const auto& detection : detections) {
        bool keep = true;
        for (const auto& kept_detection : result) {
            if (detection.class_id == kept_detection.class_id && iou(detection.bbox, kept_detection.bbox) > iou_threshold) {
                keep = false;
                break;
            }
        }
        if (keep) {
            result.push_back(detection);
        }
    }
    return result;
}