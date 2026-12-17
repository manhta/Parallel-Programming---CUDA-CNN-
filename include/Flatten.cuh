#ifndef FLATTEN_CUH
#define FLATTEN_CUH

#pragma once

#include "Layer.cuh"

namespace cnn
{
    class Flatten : public Layer
    {
    private:
        unsigned int cached_c_ = 0;
        unsigned int cached_h_ = 0;
        unsigned int cached_w_ = 0;

    public:
        Flatten() = default;
        Tensor forward(const Tensor& input) override;
        Tensor backward(const Tensor& input_gradient, float lr) override;
    };
}

#endif // FLATTEN_CUH
