#include "run_model.hpp"
#include <onnxruntime_cxx_api.h>
#include <vector>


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