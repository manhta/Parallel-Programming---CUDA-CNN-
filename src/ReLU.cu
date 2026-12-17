#include "ReLU.cuh"
#include "CudaUtils.cuh"
#include <stdexcept>

namespace
{
    __global__ void relu_forward_kernel(const float* __restrict__ in,
                                        float* __restrict__ out,
                                        size_t n)
    {
        size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx < n)
        {
            out[idx] = fmaxf(0.0f, in[idx]);
        }
    }

    __global__ void relu_backward_kernel(const float* __restrict__ grad_out,
                                         const float* __restrict__ input_cache,
                                         float* __restrict__ grad_in,
                                         size_t n)
    {
        size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx < n)
        {
            grad_in[idx] = (input_cache[idx] > 0.0f) ? grad_out[idx] : 0.0f;
        }
    }
}

namespace cnn
{
    Tensor ReLU::forward(const Tensor& input)
    {
        size_t n = input.totalSize();
        if (n == 0)
        {
            throw std::invalid_argument("[ReLU]: Empty input tensor.");
        }

        if (input_cache_.batch() != input.batch() ||
            input_cache_.channels() != input.channels() ||
            input_cache_.height() != input.height() ||
            input_cache_.width() != input.width())
        {
            input_cache_ = Tensor(input.batch(), input.channels(), input.height(), input.width());
        }
        CUDA_CHECK(cudaMemcpy(input_cache_.data(), input.data(), n * sizeof(float), cudaMemcpyDeviceToDevice));

        Tensor output(input.batch(), input.channels(), input.height(), input.width());
        int threads = 256;
        int blocks = static_cast<int>((n + threads - 1) / threads);
        relu_forward_kernel<<<blocks, threads>>>(input.data(), output.data(), n);
        CUDA_CHECK(cudaGetLastError());

        return output;
    }

    Tensor ReLU::backward(const Tensor& input_gradient, float /*lr*/)
    {
        size_t n = input_gradient.totalSize();
        if (n != input_cache_.totalSize())
        {
            throw std::invalid_argument("[ReLU]: Gradient size does not match cached input size.");
        }

        Tensor grad_in(input_gradient.batch(),
                       input_gradient.channels(),
                       input_gradient.height(),
                       input_gradient.width());

        int threads = 256;
        int blocks = static_cast<int>((n + threads - 1) / threads);
        relu_backward_kernel<<<blocks, threads>>>(
            input_gradient.data(), input_cache_.data(), grad_in.data(), n);
        CUDA_CHECK(cudaGetLastError());

        return grad_in;
    }
}
