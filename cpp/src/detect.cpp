#include <iostream>
#include <vector>
#include <onnxruntime_cxx_api.h>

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
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model.onnx>\n";
        return 1;
    }
    const char* model_path = argv[1];

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "run_model");
    Ort::SessionOptions session_options;
    Ort::Session session(env, model_path, session_options);

    std::vector<float> channels(3 * 640 * 640, 114.0f); // Gray input
    std::vector<float> output = run_model(session, channels);

    std::cout << "Output size: " << output.size() << std::endl;
    for (size_t i = 0; i < 5 && i < output.size(); ++i) {
        std::cout << output[i] << " ";
    }
    std::cout << std::endl;

    return 0;
}