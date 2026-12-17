#ifndef MAXPOOL2D_CUH
#define MAXPOOL2D_CUH

#pragma once

#include "Layer.cuh"

namespace cnn
{
    class MaxPool2D : public Layer
    {
    private:
        unsigned int kernel_size_;
        unsigned int stride_;

        unsigned int in_b_ = 0;
        unsigned int in_c_ = 0;
        unsigned int in_h_ = 0;
        unsigned int in_w_ = 0;

        int* d_max_indices_ = nullptr;
        size_t indices_capacity_ = 0;

        void ensureIndicesBuffer(size_t needed);

    public:
        MaxPool2D(unsigned int kernel_size = 2, unsigned int stride = 2);
        ~MaxPool2D() override;

        Tensor forward(const Tensor& input) override;
        Tensor backward(const Tensor& input_gradient, float lr) override;
    };
}

#endif // MAXPOOL2D_CUH
