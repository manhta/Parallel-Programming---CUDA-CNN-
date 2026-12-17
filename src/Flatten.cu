#include "Flatten.cuh"
#include "CudaUtils.cuh"
#include <stdexcept>

namespace cnn
{
    Tensor Flatten::forward(const Tensor& input)
    {
        if (input.totalSize() == 0)
        {
            throw std::invalid_argument("[Flatten]: Empty input tensor.");
        }

        cached_c_ = input.channels();
        cached_h_ = input.height();
        cached_w_ = input.width();

        Tensor out(input.batch(), cached_c_, cached_h_, cached_w_);
        CUDA_CHECK(cudaMemcpy(out.data(),
                              input.data(),
                              input.totalSize() * sizeof(float),
                              cudaMemcpyDeviceToDevice));
        out.flatten();
        return out;
    }

    Tensor Flatten::backward(const Tensor& input_gradient, float /*lr*/)
    {
        Tensor grad(input_gradient.batch(),
                    input_gradient.channels(),
                    input_gradient.height(),
                    input_gradient.width());
        CUDA_CHECK(cudaMemcpy(grad.data(),
                              input_gradient.data(),
                              input_gradient.totalSize() * sizeof(float),
                              cudaMemcpyDeviceToDevice));
        grad.unflatten(cached_c_, cached_h_, cached_w_);
        return grad;
    }
}
