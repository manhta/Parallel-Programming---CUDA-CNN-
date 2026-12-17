#ifndef CONV2D_CUH
#define CONV2D_CUH

#pragma once

#include "Layer.cuh"

namespace cnn
{
    class Conv2D : public Layer
    {
    private:
        unsigned int in_channels_;
        unsigned int out_channels_;
        unsigned int kernel_size_;
        unsigned int stride_;
        unsigned int padding_;

        Tensor weights_;      // (out_channels, in_channels, K, K)
        Tensor bias_;         // (1, out_channels, 1, 1)
        Tensor grad_weights_; // Pre-allocated
        Tensor grad_bias_;    // Pre-allocated

        Tensor input_cache_;
        float* d_col_ = nullptr;
        size_t col_capacity_ = 0;
        float* d_ymat_ = nullptr;
        size_t ymat_capacity_ = 0;

        void ensureWorkspace(size_t col_elems, size_t ymat_elems);

    public:
        Conv2D(unsigned int in_channels,
               unsigned int out_channels,
               unsigned int kernel_size,
               unsigned int stride = 1,
               unsigned int padding = 0,
               unsigned int seed = 42);

        ~Conv2D() override;

        Tensor forward(const Tensor& input) override;
        Tensor backward(const Tensor& input_gradient, float lr) override;
        bool hasParameters() const override { return true; }
    };
}

#endif // CONV2D_CUH
