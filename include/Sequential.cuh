#ifndef SEQUENTIAL_CUH
#define SEQUENTIAL_CUH

#pragma once

#include "Layer.cuh"
#include <string>
#include <vector>

namespace cnn
{
    class Sequential
    {
    private:
        std::vector<LayerPtr> layers_;
        std::vector<std::string> layer_names_;

    public:
        Sequential() = default;

        void add(LayerPtr layer, const std::string& name = "");

        Tensor forward(const Tensor& input);
        Tensor backward(const Tensor& grad_output, float lr);

        // Profiled variants recording exact GPU kernel time per layer (in ms)
        Tensor forwardProfiled(const Tensor& input, std::vector<double>& layer_times_ms);
        Tensor backwardProfiled(const Tensor& grad_output, float lr, std::vector<double>& layer_times_ms);

        size_t size() const { return layers_.size(); }
        const std::vector<std::string>& layerNames() const { return layer_names_; }
    };
}

#endif // SEQUENTIAL_CUH
