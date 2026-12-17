#ifndef LINEAR_CUH
#define LINEAR_CUH

#pragma once

#include "Layer.cuh"

namespace cnn
{
    class Linear : public Layer
    {
    private:
        unsigned int in_features_;
        unsigned int out_features_;

        Tensor weights_;      // (1, 1, in_features, out_features)
        Tensor bias_;         // (1, 1, 1, out_features)
        Tensor grad_weights_; // Pre-allocated (1, 1, in_features, out_features)
        Tensor grad_bias_;    // Pre-allocated (1, 1, 1, out_features)

        Tensor input_cache_;
        unsigned int cached_c_ = 0;
        unsigned int cached_h_ = 0;
        unsigned int cached_w_ = 0;

    public:
        Linear(unsigned int in_features, unsigned int out_features, unsigned int seed = 42);

        Tensor forward(const Tensor& input) override;
        Tensor backward(const Tensor& input_gradient, float lr) override;
        bool hasParameters() const override { return true; }
    };
}

#endif // LINEAR_CUH
