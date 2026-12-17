#ifndef CUDA_UTILS_CUH
#define CUDA_UTILS_CUH

#pragma once

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            throw std::runtime_error(std::string("[CUDA ERROR] ") +                      \
                                     cudaGetErrorString(err__) + " at " + __FILE__ +     \
                                     ":" + std::to_string(__LINE__));                    \
        }                                                                                \
    } while (0)

namespace cnn
{
    /**
     * @brief Tiled Matrix Multiplication on GPU using Shared Memory:
     *        C = op(A) * op(B) + (accumulate ? C : 0) + (bias ? broadcast(bias) : 0)
     *
     * @param A          Device pointer to matrix A ((M, K) or (K, M) if transA)
     * @param B          Device pointer to matrix B ((K, N) or (N, K) if transB)
     * @param bias       Optional device pointer to bias vector of size N (can be nullptr)
     * @param C          Device pointer to output matrix C (M, N)
     * @param M          Number of rows of op(A) and C
     * @param N          Number of cols of op(B) and C
     * @param K          Inner shared dimension
     * @param transA     Whether A is transposed
     * @param transB     Whether B is transposed
     * @param accumulate Whether to add result to existing C (true) or overwrite C (false)
     */
    void launchTiledGemm(const float* A,
                         const float* B,
                         const float* bias,
                         float* C,
                         int M,
                         int N,
                         int K,
                         bool transA,
                         bool transB,
                         bool accumulate = false);

    /**
     * @brief SGD parameter update on GPU: param[i] -= lr * grad[i]
     */
    void launchSgdUpdate(float* param, const float* grad, float lr, size_t n);
}

#endif // CUDA_UTILS_CUH
