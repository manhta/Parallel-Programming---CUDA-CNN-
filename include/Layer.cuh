#ifndef LAYER_CUH
#define LAYER_CUH

#pragma once

#include "Tensor.cuh"
#include <memory>

namespace cnn 
{
    class Layer 
    {
        public:
        virtual ~Layer() = default;
        // Lan truyền tiến trên GPU Tensor
        virtual Tensor forward(const Tensor& input) = 0;
        // Lan truyền ngược trên GPU Tensor (trả về gradient cho lớp trước)
        virtual Tensor backward(const Tensor& input_gradient, float lr) = 0;
        // Kiểm tra xem lớp có chứa tham số cần cập nhật (W, B) hay không
        virtual bool hasParameters() const {return false;}
    };

    using LayerPtr = std::shared_ptr<Layer>;
}
#endif