#pragma once
#include <onnxruntime_cxx_api.h>
#include <vector>


std::vector<float> run_model(Ort::Session& session, std::vector<float>& channels);