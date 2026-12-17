#ifndef LOSS_CUH
#define LOSS_CUH

#pragma once

#include "Tensor.cuh"
#include <cstdint>
#include <vector>

namespace cnn
{
    class CrossEntropyLoss
    {
    private:
        Tensor probs_;
        uint8_t* d_targets_ = nullptr;
        size_t targets_capacity_ = 0;
        float* d_loss_sum_ = nullptr;

        void ensureTargetBuffer(size_t batch_size);

    public:
        CrossEntropyLoss();
        ~CrossEntropyLoss();

        CrossEntropyLoss(const CrossEntropyLoss&) = delete;
        CrossEntropyLoss& operator=(const CrossEntropyLoss&) = delete;

        /**
         * @brief Fused Softmax + Cross-Entropy forward pass.
         * @param logits  GPU Tensor of shape (B, K, 1, 1)
         * @param targets Host vector of ground-truth class indices (size B)
         * @return Mean cross-entropy loss over the batch
         */
        float forward(const Tensor& logits, const std::vector<uint8_t>& targets);

        /**
         * @brief Fused Softmax + Cross-Entropy backward pass.
         * @param targets Host vector of ground-truth class indices (size B)
         * @return Gradient dL/dLogits GPU Tensor of shape (B, K, 1, 1)
         */
        Tensor backward(const std::vector<uint8_t>& targets);
    };
}

#endif // LOSS_CUH
