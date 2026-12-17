#include "Linear.cuh"
#include "CudaUtils.cuh"
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace
{
    __global__ void linear_bias_grad_kernel(const float* __restrict__ grad_out,
                                            float* __restrict__ grad_bias,
                                            int B,
                                            int out_features)
    {
        int col = blockIdx.x * blockDim.x + threadIdx.x;
        if (col < out_features)
        {
            float sum = 0.0f;
            for (int n = 0; n < B; ++n)
            {
                sum += grad_out[static_cast<size_t>(n) * out_features + col];
            }
            grad_bias[col] = sum;
        }
    }
}

namespace cnn
{
    Linear::Linear(unsigned int in_features, unsigned int out_features, unsigned int seed)
        : in_features_(in_features),
          out_features_(out_features),
          weights_(1, 1, in_features, out_features),
          bias_(1, 1, 1, out_features),
          grad_weights_(1, 1, in_features, out_features),
          grad_bias_(1, 1, 1, out_features)
    {
        if (in_features == 0 || out_features == 0)
        {
            throw std::invalid_argument("[Linear]: in_features and out_features must be > 0.");
        }

        // He (Kaiming) Normal initialization: N(0, sqrt(2 / in_features))
        std::mt19937 rng(seed);
        float stddev = std::sqrt(2.0f / static_cast<float>(in_features));
        std::normal_distribution<float> dist(0.0f, stddev);

        std::vector<float> h_weights(static_cast<size_t>(in_features) * out_features);
        for (float& w : h_weights)
        {
            w = dist(rng);
        }
        weights_.copyFromHost(h_weights.data(), h_weights.size());
        bias_.setZero();
    }

    Tensor Linear::forward(const Tensor& input)
    {
        if (input.sampleSize() != in_features_)
        {
            throw std::invalid_argument("[Linear]: Input sample size does not match in_features.");
        }

        unsigned int B = input.batch();
        cached_c_ = input.channels();
        cached_h_ = input.height();
        cached_w_ = input.width();

        if (input_cache_.batch() != B ||
            input_cache_.channels() != cached_c_ ||
            input_cache_.height() != cached_h_ ||
            input_cache_.width() != cached_w_)
        {
            input_cache_ = Tensor(B, cached_c_, cached_h_, cached_w_);
        }
        CUDA_CHECK(cudaMemcpy(input_cache_.data(),
                              input.data(),
                              input.totalSize() * sizeof(float),
                              cudaMemcpyDeviceToDevice));

        Tensor output(B, out_features_, 1, 1);

        // Y (B x out) = X (B x in) * W (in x out) + b
        launchTiledGemm(input.data(),
                        weights_.data(),
                        bias_.data(),
                        output.data(),
                        static_cast<int>(B),
                        static_cast<int>(out_features_),
                        static_cast<int>(in_features_),
                        false,
                        false,
                        false);

        return output;
    }

    Tensor Linear::backward(const Tensor& input_gradient, float lr)
    {
        unsigned int B = input_gradient.batch();
        if (B != input_cache_.batch() || input_gradient.sampleSize() != out_features_)
        {
            throw std::invalid_argument("[Linear]: Gradient shape mismatch in backward.");
        }

        // 1. dX (B x in) = dY (B x out) * W^T (out x in)
        Tensor grad_input(B, cached_c_, cached_h_, cached_w_);
        launchTiledGemm(input_gradient.data(),
                        weights_.data(),
                        nullptr,
                        grad_input.data(),
                        static_cast<int>(B),
                        static_cast<int>(in_features_),
                        static_cast<int>(out_features_),
                        false,
                        true,
                        false);

        // 2. dW (in x out) = X^T (in x B) * dY (B x out)
        launchTiledGemm(input_cache_.data(),
                        input_gradient.data(),
                        nullptr,
                        grad_weights_.data(),
                        static_cast<int>(in_features_),
                        static_cast<int>(out_features_),
                        static_cast<int>(B),
                        true,
                        false,
                        false);

        // 3. db (out) = sum_n dY[n, :]
        int threads = 256;
        int blocks = static_cast<int>((out_features_ + threads - 1) / threads);
        linear_bias_grad_kernel<<<blocks, threads>>>(
            input_gradient.data(), grad_bias_.data(), static_cast<int>(B), static_cast<int>(out_features_));
        CUDA_CHECK(cudaGetLastError());

        // 4. SGD parameter update
        launchSgdUpdate(weights_.data(), grad_weights_.data(), lr, weights_.totalSize());
        launchSgdUpdate(bias_.data(), grad_bias_.data(), lr, bias_.totalSize());

        return grad_input;
    }
}
