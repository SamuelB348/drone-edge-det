#include <filesystem>
#include <iostream>
#include <fstream>
#include <vector>
#include <onnxruntime_cxx_api.h>
#include <opencv2/imgcodecs.hpp>   // cv::imread, cv::imwrite
#include "config.hpp"
#include "preprocess.hpp"
#include "postprocess.hpp"
#include "run_model.hpp"


int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cerr << "Usage: " << argv[0] << " <model.onnx> <input_folder> <output.json>\n";
        return 1;
    }
    const char* model_path = argv[1];
    const std::filesystem::path input_folder = argv[2];
    const char* output_path = argv[3];

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "run_model");
    Ort::SessionOptions session_options;
    Ort::Session session(env, model_path, session_options);

    const auto output_shape = session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    const int num_classes = static_cast<int>(output_shape[2]) - 5;   // 85 -> 80, 15 -> 10

    const DetectionConfig config = {
        num_classes,
        640,     // input_size
        0.01f,    // detection_threshold
        0.65f    // nms_iou_threshold
    };

    std::ofstream file(output_path);
    if (!file) {
        std::cerr << "Could not write " << output_path << "\n";
        return 1;
    }
    file << "[\n";
    bool first = true;

    for (const auto& entry : std::filesystem::directory_iterator(input_folder)) {
        const std::filesystem::path image_path = entry.path();
        if (image_path.extension() != ".jpg" && image_path.extension() != ".png") {
            continue;
        }
        std::cout << image_path.string() << "\n";
        const cv::Mat input_image = cv::imread(image_path.string(), cv::IMREAD_COLOR);
        if (input_image.empty()) {
            std::cerr << "Could not read " << image_path << "\n";
            return 1;
        }
        PreprocessResult input = preprocess(input_image, config);
        std::vector<float> output = run_model(session, input.channels);
        std::vector<Detection> detections = postprocess(output, input.scale, input_image.size(), config);

        for (const auto& d : detections) {
            if (!first) {
                file << ",\n";
            }
            first = false;
            file << "{\"file_name\": \"" << image_path.filename().string() << "\", \"class_id\": " << d.class_id
                << ", \"bbox\": [" << d.bbox.x << ", " << d.bbox.y << ", "
                << d.bbox.width << ", " << d.bbox.height << "], \"score\": " << d.final_score << "}";
        }
    }
    file << "\n]\n";

    return 0;
}