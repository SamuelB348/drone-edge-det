#include <iostream>
#include <vector>
#include <onnxruntime_cxx_api.h>


void print_shape(const std::string& name, const std::vector<int64_t>& shape) {
    std::cout << name << " shape: ";
    for (const auto dim : shape) {
        std::cout << dim << " ";
    }
    std::cout << std::endl;
}

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model.onnx>\n";
        return 1;
    }
    const char* model_path = argv[1];

    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "inspect_model");
    Ort::SessionOptions session_options;
    Ort::Session session(env, model_path, session_options);
    std::vector<int64_t> input_shape = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    std::vector<int64_t> output_shape = session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();

    print_shape("Input", input_shape);
    print_shape("Output", output_shape);

    return 0;
}