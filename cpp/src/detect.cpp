#include <iostream>
#include <vector>
#include <onnxruntime_cxx_api.h>
#include <opencv2/imgcodecs.hpp>   // cv::imread, cv::imwrite
#include <opencv2/imgproc.hpp>     // cv::rectangle
#include "config.hpp"
#include "preprocess.hpp"
#include "postprocess.hpp"
#include "run_model.hpp"


int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <model.onnx> <input.jpg> <output.jpg>\n";
        return 1;
    }
    const char* model_path = argv[1];
    const char* input_path = argv[2];
    const char* output_path = argv[3];

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "run_model");
    Ort::SessionOptions session_options;
    Ort::Session session(env, model_path, session_options);

    const cv::Mat input_image = cv::imread(input_path, cv::IMREAD_COLOR);
    if (input_image.empty()) {
        std::cerr << "Could not read " << input_path << "\n";
        return 1;
    }
    const auto output_shape = session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    const int num_classes = static_cast<int>(output_shape[2]) - 5;   // 85 -> 80, 15 -> 10

    const DetectionConfig config = {
        num_classes,
        640,     // input_size
        0.3f,    // detection_threshold
        0.45f    // nms_iou_threshold
    };
    PreprocessResult input = preprocess(input_image, config);
    std::vector<float> output = run_model(session, input.channels);
    std::vector<Detection> detections = postprocess(output, input.scale, input_image.size(), config);

    cv::Mat output_image = input_image.clone();
    for (const auto& detection : detections) {
        cv::rectangle(output_image, detection.bbox, cv::Scalar(0, 0, 255), 2);
    }

    if (!cv::imwrite(output_path, output_image)) {
        std::cerr << "Could not write " << output_path << "\n";
        return 1;
    }

    return 0;
}