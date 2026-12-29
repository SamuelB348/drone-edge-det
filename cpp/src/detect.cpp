#include <iostream>
#include <vector>
#include <onnxruntime_cxx_api.h>
#include <opencv2/imgcodecs.hpp>   // cv::imread, cv::imwrite
#include <opencv2/imgproc.hpp>     // cv::rectangle
#include "letterbox.hpp"
#include "preprocess.hpp"
#include "decode.hpp"
#include "nms.hpp"  

std::vector<float> run_model(Ort::Session& session, std::vector<float>& channels) {
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const std::vector<int64_t> input_shape = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, 
        channels.data(), 
        channels.size(), 
        input_shape.data(), 
        input_shape.size()
    );

    const char* input_names[] = {"images"}; 
    const char* output_names[] = {"output"};
    std::vector<Ort::Value> output_tensors = session.Run(
        Ort::RunOptions{nullptr}, 
        input_names,               
        &input_tensor, 
        1, 
        output_names,
        1
    );

    const float* output_data = output_tensors[0].GetTensorData<float>();
    const size_t output_size = output_tensors[0].GetTensorTypeAndShapeInfo().GetElementCount();

    return std::vector<float>(output_data, output_data + output_size);
}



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
    const Image_and_scale resized_image = letterbox(input_image, 640);
    std::vector<float> channels = hwc_to_chw(resized_image.image);
    std::vector<float> output = run_model(session, channels);
    std::vector<Detection> detections = decode(output, 80, 640, 0.3f);
    std::vector<Detection> final_detections = nms(detections, 0.45f);

    cv::Mat output_image = input_image.clone();
    for (const auto& detection : final_detections) {
        cv::Rect2f unscaled_bbox = unscale_bbox(detection.bbox, resized_image.scale);
        cv::Rect2f clipped_bbox = clip_bbox(unscaled_bbox, input_image.size());
        if (clipped_bbox.area() <= 0.0f) {
            continue; // Skip boxes that are completely outside the image
        }
        cv::rectangle(output_image, clipped_bbox, cv::Scalar(0, 0, 255), 2);
    }
    std::cout << detections.size() << " boxes before NMS, " << final_detections.size() << " after\n";
    if (!cv::imwrite(output_path, output_image)) {
        std::cerr << "Could not write " << output_path << "\n";
        return 1;
    }

    return 0;
}