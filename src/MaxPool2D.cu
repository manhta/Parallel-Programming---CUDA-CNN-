#include "MaxPool2D.cuh"
#include "CudaUtils.cuh"
#include <cmath>
#include <stdexcept>

namespace
{
    __global__ void maxpool2d_forward_kernel(const float* __restrict__ in,
                                             float* __restrict__ out,
                                             int* __restrict__ max_idx,
                                             int B,
                                             int C,
                                             int H_in,
                                             int W_in,
                                             int H_out,
                                             int W_out,
                                             int K,
                                             int S)
    {
        size_t total = static_cast<size_t>(B) * C * H_out * W_out;
        size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total) return;

        int w_out = static_cast<int>(idx % W_out);
        size_t tmp = idx / W_out;
        int h_out = static_cast<int>(tmp % H_out);
        tmp /= H_out;
        int c = static_cast<int>(tmp % C);
        int n = static_cast<int>(tmp / C);

        int h_start = h_out * S;
        int w_start = w_out * S;
        size_t base = (static_cast<size_t>(n) * C + c) * H_in * W_in;

        float best_val = -INFINITY;
        int best_pos = -1;

        for (int u = 0; u < K; ++u)
        {
            for (int v = 0; v < K; ++v)
            {
                int pos = static_cast<int>(base) + (h_start + u) * W_in + (w_start + v);
                float val = in[pos];
                if (val > best_val)
                {
                    best_val = val;
                    best_pos = pos;
                }
            }
        }

        out[idx] = best_val;
        max_idx[idx] = best_pos;
    }

    __global__ void maxpool2d_backward_kernel(const float* __restrict__ grad_out,
                                              const int* __restrict__ max_idx,
                                              float* __restrict__ grad_in,
                                              size_t total_out)
    {
        size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx < total_out)
        {
            int target_pos = max_idx[idx];
            if (target_pos >= 0)
            {
                atomicAdd(&grad_in[target_pos], grad_out[idx]);
            }
        }
    }
}

namespace cnn
{
    MaxPool2D::MaxPool2D(unsigned int kernel_size, unsigned int stride)
        : kernel_size_(kernel_size), stride_(stride)
    {
        if (kernel_size == 0 || stride == 0)
        {
            throw std::invalid_argument("[MaxPool2D]: kernel_size and stride must be > 0.");
        }
    }

    MaxPool2D::~MaxPool2D()
    {
        if (d_max_indices_)
        {
            cudaFree(d_max_indices_);
            d_max_indices_ = nullptr;
        }
    }

    void MaxPool2D::ensureIndicesBuffer(size_t needed)
    {
        if (needed > indices_capacity_)
        {
            if (d_max_indices_) cudaFree(d_max_indices_);
            CUDA_CHECK(cudaMalloc(&d_max_indices_, needed * sizeof(int)));
            indices_capacity_ = needed;
        }
    }

    Tensor MaxPool2D::forward(const Tensor& input)
    {
        in_b_ = input.batch();
        in_c_ = input.channels();
        in_h_ = input.height();
        in_w_ = input.width();

        if (in_h_ < kernel_size_ || in_w_ < kernel_size_)
        {
            throw std::invalid_argument("[MaxPool2D]: Input spatial size smaller than kernel_size.");
        }

        unsigned int H_out = (in_h_ - kernel_size_) / stride_ + 1;
        unsigned int W_out = (in_w_ - kernel_size_) / stride_ + 1;

        Tensor output(in_b_, in_c_, H_out, W_out);
        size_t total_out = output.totalSize();
        ensureIndicesBuffer(total_out);

        int threads = 256;
        int blocks = static_cast<int>((total_out + threads - 1) / threads);
        maxpool2d_forward_kernel<<<blocks, threads>>>(
            input.data(), output.data(), d_max_indices_,
            static_cast<int>(in_b_), static_cast<int>(in_c_),
            static_cast<int>(in_h_), static_cast<int>(in_w_),
            static_cast<int>(H_out), static_cast<int>(W_out),
            static_cast<int>(kernel_size_), static_cast<int>(stride_));
        CUDA_CHECK(cudaGetLastError());

        return output;
    }

    Tensor MaxPool2D::backward(const Tensor& input_gradient, float /*lr*/)
    {
        Tensor grad_in(in_b_, in_c_, in_h_, in_w_); // zero-initialized
        size_t total_out = input_gradient.totalSize();

        int threads = 256;
        int blocks = static_cast<int>((total_out + threads - 1) / threads);
        maxpool2d_backward_kernel<<<blocks, threads>>>(
            input_gradient.data(), d_max_indices_, grad_in.data(), total_out);
        CUDA_CHECK(cudaGetLastError());

        return grad_in;
    }
}
