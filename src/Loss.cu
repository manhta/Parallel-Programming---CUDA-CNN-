#include "Loss.cuh"
#include "CudaUtils.cuh"
#include <cmath>
#include <stdexcept>

namespace
{
    __global__ void softmax_ce_forward_kernel(const float* __restrict__ logits,
                                              const uint8_t* __restrict__ targets,
                                              float* __restrict__ probs,
                                              float* __restrict__ d_loss_sum,
                                              int B,
                                              int K)
    {
        int n = blockIdx.x;
        if (n >= B) return;

        int tid = threadIdx.x;
        const float* row_in = logits + static_cast<size_t>(n) * K;
        float* row_out = probs + static_cast<size_t>(n) * K;

        float local_max = -INFINITY;
        for (int j = tid; j < K; j += blockDim.x)
        {
            local_max = fmaxf(local_max, row_in[j]);
        }
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, offset));
        }

        float local_sum = 0.0f;
        for (int j = tid; j < K; j += blockDim.x)
        {
            float val = expf(row_in[j] - local_max);
            row_out[j] = val;
            local_sum += val;
        }
        for (int offset = 16; offset > 0; offset >>= 1)
        {
            local_sum += __shfl_xor_sync(0xffffffff, local_sum, offset);
        }

        uint8_t target = targets[n];
        for (int j = tid; j < K; j += blockDim.x)
        {
            float p = row_out[j] / local_sum;
            row_out[j] = p;
            if (j == static_cast<int>(target))
            {
                atomicAdd(d_loss_sum, -logf(fmaxf(p, 1e-7f)));
            }
        }
    }

    __global__ void softmax_ce_backward_kernel(const float* __restrict__ probs,
                                               const uint8_t* __restrict__ targets,
                                               float* __restrict__ grad_logits,
                                               int B,
                                               int K)
    {
        size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        size_t total = static_cast<size_t>(B) * K;
        if (idx < total)
        {
            int n = static_cast<int>(idx / K);
            int j = static_cast<int>(idx % K);
            float indicator = (j == static_cast<int>(targets[n])) ? 1.0f : 0.0f;
            grad_logits[idx] = (probs[idx] - indicator) / static_cast<float>(B);
        }
    }
}

namespace cnn
{
    CrossEntropyLoss::CrossEntropyLoss()
    {
        CUDA_CHECK(cudaMalloc(&d_loss_sum_, sizeof(float)));
    }

    CrossEntropyLoss::~CrossEntropyLoss()
    {
        if (d_targets_)
        {
            cudaFree(d_targets_);
            d_targets_ = nullptr;
        }
        if (d_loss_sum_)
        {
            cudaFree(d_loss_sum_);
            d_loss_sum_ = nullptr;
        }
    }

    void CrossEntropyLoss::ensureTargetBuffer(size_t batch_size)
    {
        if (batch_size > targets_capacity_)
        {
            if (d_targets_) cudaFree(d_targets_);
            CUDA_CHECK(cudaMalloc(&d_targets_, batch_size * sizeof(uint8_t)));
            targets_capacity_ = batch_size;
        }
    }

    float CrossEntropyLoss::forward(const Tensor& logits, const std::vector<uint8_t>& targets)
    {
        unsigned int B = logits.batch();
        unsigned int K = static_cast<unsigned int>(logits.sampleSize());

        if (B == 0 || K == 0 || targets.size() != B)
        {
            throw std::invalid_argument("[CrossEntropyLoss]: Logits batch size or targets size mismatch.");
        }

        if (probs_.batch() != B || probs_.channels() != K ||
            probs_.height() != 1 || probs_.width() != 1)
        {
            probs_ = Tensor(B, K, 1, 1);
        }

        ensureTargetBuffer(B);
        CUDA_CHECK(cudaMemcpy(d_targets_, targets.data(), B * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_loss_sum_, 0, sizeof(float)));

        softmax_ce_forward_kernel<<<B, 32>>>(
            logits.data(), d_targets_, probs_.data(), d_loss_sum_,
            static_cast<int>(B), static_cast<int>(K));
        CUDA_CHECK(cudaGetLastError());

        float h_loss_sum = 0.0f;
        CUDA_CHECK(cudaMemcpy(&h_loss_sum, d_loss_sum_, sizeof(float), cudaMemcpyDeviceToHost));
        return h_loss_sum / static_cast<float>(B);
    }

    Tensor CrossEntropyLoss::backward(const std::vector<uint8_t>& targets)
    {
        unsigned int B = probs_.batch();
        unsigned int K = probs_.channels();

        if (B == 0 || targets.size() != B)
        {
            throw std::invalid_argument("[CrossEntropyLoss]: Must call forward() before backward().");
        }

        Tensor grad_logits(B, K, 1, 1);
        size_t total = static_cast<size_t>(B) * K;
        int threads = 256;
        int blocks = static_cast<int>((total + threads - 1) / threads);

        softmax_ce_backward_kernel<<<blocks, threads>>>(
            probs_.data(), d_targets_, grad_logits.data(),
            static_cast<int>(B), static_cast<int>(K));
        CUDA_CHECK(cudaGetLastError());

        return grad_logits;
    }
}
