#ifndef RELU_CUH
#define RELU_CUH

#pragma once

#include "Layer.cuh"

namespace cnn
{
    class ReLU : public Layer
    {
    private:
        Tensor input_cache_;

    public:
        ReLU() = default;
        Tensor forward(const Tensor& input) override;
        Tensor backward(const Tensor& input_gradient, float lr) override;
    };
}

#endif // RELU_CUH
