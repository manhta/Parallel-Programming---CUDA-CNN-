#include "CudaUtils.cuh"

namespace
{
    constexpr int TILE_SIZE = 16;

    __global__ void tiled_gemm_kernel(const float* __restrict__ A,
                                      const float* __restrict__ B,
                                      const float* __restrict__ bias,
                                      float* __restrict__ C,
                                      int M,
                                      int N,
                                      int K,
                                      bool transA,
                                      bool transB,
                                      bool accumulate)
    {
        __shared__ float sA[TILE_SIZE][TILE_SIZE];
        __shared__ float sB[TILE_SIZE][TILE_SIZE];

        int row = blockIdx.y * TILE_SIZE + threadIdx.y;
        int col = blockIdx.x * TILE_SIZE + threadIdx.x;

        float sum = 0.0f;
        int num_tiles = (K + TILE_SIZE - 1) / TILE_SIZE;

        for (int t = 0; t < num_tiles; ++t)
        {
            int a_col = t * TILE_SIZE + threadIdx.x;
            int b_row = t * TILE_SIZE + threadIdx.y;

            if (row < M && a_col < K)
            {
                sA[threadIdx.y][threadIdx.x] = transA ? A[static_cast<size_t>(a_col) * M + row]
                                                      : A[static_cast<size_t>(row) * K + a_col];
            }
            else
            {
                sA[threadIdx.y][threadIdx.x] = 0.0f;
            }

            if (b_row < K && col < N)
            {
                sB[threadIdx.y][threadIdx.x] = transB ? B[static_cast<size_t>(col) * K + b_row]
                                                      : B[static_cast<size_t>(b_row) * N + col];
            }
            else
            {
                sB[threadIdx.y][threadIdx.x] = 0.0f;
            }

            __syncthreads();

            #pragma unroll
            for (int k = 0; k < TILE_SIZE; ++k)
            {
                sum += sA[threadIdx.y][k] * sB[k][threadIdx.x];
            }

            __syncthreads();
        }

        if (row < M && col < N)
        {
            size_t out_idx = static_cast<size_t>(row) * N + col;
            if (bias != nullptr)
            {
                sum += bias[col];
            }
            if (accumulate)
            {
                C[out_idx] += sum;
            }
            else
            {
                C[out_idx] = sum;
            }
        }
    }

    __global__ void sgd_update_kernel(float* __restrict__ param,
                                      const float* __restrict__ grad,
                                      float lr,
                                      size_t n)
    {
        size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx < n)
        {
            param[idx] -= lr * grad[idx];
        }
    }
}

namespace cnn
{
    void launchTiledGemm(const float* A,
                         const float* B,
                         const float* bias,
                         float* C,
                         int M,
                         int N,
                         int K,
                         bool transA,
                         bool transB,
                         bool accumulate)
    {
        if (M <= 0 || N <= 0 || K <= 0) return;

        dim3 block(TILE_SIZE, TILE_SIZE);
        dim3 grid((N + TILE_SIZE - 1) / TILE_SIZE, (M + TILE_SIZE - 1) / TILE_SIZE);
        tiled_gemm_kernel<<<grid, block>>>(A, B, bias, C, M, N, K, transA, transB, accumulate);
        CUDA_CHECK(cudaGetLastError());
    }

    void launchSgdUpdate(float* param, const float* grad, float lr, size_t n)
    {
        if (n == 0) return;
        int threads = 256;
        int blocks = static_cast<int>((n + threads - 1) / threads);
        sgd_update_kernel<<<blocks, threads>>>(param, grad, lr, n);
        CUDA_CHECK(cudaGetLastError());
    }
}
