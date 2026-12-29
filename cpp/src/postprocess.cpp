#include "postprocess.hpp"
#include "decode.hpp"
#include "nms.hpp"
#include "letterbox.hpp"
#include <vector>

std::vector<Detection> postprocess(
    const std::vector<float>& output, 
    float scale, 
    const cv::Size& image_size, 
    const DetectionConfig& config
) {
    const std::vector<Detection> detections = decode(output, config.num_classes, config.input_size, config.detection_threshold);
    const std::vector<Detection> final_detections = nms(detections, config.nms_iou_threshold);
    std::vector<Detection> postprocessed_detections;

    for (const auto& detection : final_detections) {
        cv::Rect2f unscaled_bbox = unscale_bbox(detection.bbox, scale);
        cv::Rect2f clipped_bbox = clip_bbox(unscaled_bbox, image_size);
        if (clipped_bbox.area() <= 0.0f) {
            continue; // Skip boxes that are completely outside the image
        }
        postprocessed_detections.push_back(Detection{clipped_bbox, detection.final_score, detection.class_id});
    }
    return postprocessed_detections;
}