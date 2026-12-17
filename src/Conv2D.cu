#include "Conv2D.cuh"
#include "CudaUtils.cuh"
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace
{
    // Batched im2col: X (B, C_in, H_in, W_in) -> X_col (C_in * K * K, B * H_out * W_out)
    __global__ void im2col_batched_kernel(const float* __restrict__ data_im,
                                          float* __restrict__ data_col,
                                          int B,
                                          int C_in,
                                          int H_in,
                                          int W_in,
                                          int K,
                                          int stride,
                                          int pad,
                                          int H_out,
                                          int W_out)
    {
        size_t spatial_out = static_cast<size_t>(H_out) * W_out;
        size_t N_col = static_cast<size_t>(B) * spatial_out;
        size_t total = static_cast<size_t>(B) * C_in * spatial_out;
        size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total) return;

        int hw = static_cast<int>(idx % spatial_out);
        size_t tmp = idx / spatial_out;
        int c_in = static_cast<int>(tmp % C_in);
        int n = static_cast<int>(tmp / C_in);

        int h_out = hw / W_out;
        int w_out = hw % W_out;
        int h_in_start = h_out * stride - pad;
        int w_in_start = w_out * stride - pad;

        size_t col_idx = static_cast<size_t>(n) * spatial_out + hw;
        const float* im_ptr = data_im + (static_cast<size_t>(n) * C_in + c_in) * H_in * W_in;

        for (int u = 0; u < K; ++u)
        {
            int h_in = h_in_start + u;
            for (int v = 0; v < K; ++v)
            {
                int w_in = w_in_start + v;
                int row_idx = (c_in * K + u) * K + v;
                float val = 0.0f;
                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in)
                {
                    val = im_ptr[h_in * W_in + w_in];
                }
                data_col[static_cast<size_t>(row_idx) * N_col + col_idx] = val;
            }
        }
    }

    // Batched col2im: dX_col (C_in * K * K, B * H_out * W_out) -> dX (B, C_in, H_in, W_in)
    __global__ void col2im_batched_kernel(const float* __restrict__ data_col,
                                          float* __restrict__ data_im,
                                          int B,
                                          int C_in,
                                          int H_in,
                                          int W_in,
                                          int K,
                                          int stride,
                                          int pad,
                                          int H_out,
                                          int W_out)
    {
        size_t spatial_out = static_cast<size_t>(H_out) * W_out;
        size_t N_col = static_cast<size_t>(B) * spatial_out;
        size_t K_col = static_cast<size_t>(C_in) * K * K;
        size_t total = K_col * N_col;
        size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total) return;

        size_t col_idx = idx % N_col;
        size_t row_idx = idx / N_col;

        int n = static_cast<int>(col_idx / spatial_out);
        int hw = static_cast<int>(col_idx % spatial_out);
        int h_out = hw / W_out;
        int w_out = hw % W_out;

        int v = static_cast<int>(row_idx % K);
        int u = static_cast<int>((row_idx / K) % K);
        int c_in = static_cast<int>(row_idx / (static_cast<size_t>(K) * K));

        int h_in = h_out * stride - pad + u;
        int w_in = w_out * stride - pad + v;

        if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in)
        {
            size_t im_idx = ((static_cast<size_t>(n) * C_in + c_in) * H_in + h_in) * W_in + w_in;
            atomicAdd(&data_im[im_idx], data_col[idx]);
        }
    }

    // Convert Y_mat (C_out, B * spatial_out) -> Y_nchw (B, C_out, spatial_out) + bias
    __global__ void ymat_to_nchw_bias_kernel(const float* __restrict__ ymat,
                                             const float* __restrict__ bias,
                                             float* __restrict__ y_nchw,
                                             int B,
                                             int C_out,
                                             int spatial_out)
    {
        size_t total = static_cast<size_t>(B) * C_out * spatial_out;
        size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total) return;

        int hw = static_cast<int>(idx % spatial_out);
        size_t tmp = idx / spatial_out;
        int c = static_cast<int>(tmp % C_out);
        int n = static_cast<int>(tmp / C_out);

        size_t ymat_idx = (static_cast<size_t>(c) * B + n) * spatial_out + hw;
        y_nchw[idx] = ymat[ymat_idx] + bias[c];
    }

    // Convert dY_nchw (B, C_out, spatial_out) -> dY_mat (C_out, B * spatial_out)
    __global__ void nchw_to_ymat_kernel(const float* __restrict__ dy_nchw,
                                        float* __restrict__ dy_mat,
                                        int B,
                                        int C_out,
                                        int spatial_out)
    {
        size_t total = static_cast<size_t>(B) * C_out * spatial_out;
        size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= total) return;

        int hw = static_cast<int>(idx % spatial_out);
        size_t tmp = idx / spatial_out;
        int c = static_cast<int>(tmp % C_out);
        int n = static_cast<int>(tmp / C_out);

        size_t ymat_idx = (static_cast<size_t>(c) * B + n) * spatial_out + hw;
        dy_mat[ymat_idx] = dy_nchw[idx];
    }

    // Compute db[c] = sum_{n, hw} dY_mat[c, n * spatial_out + hw]
    __global__ void conv_bias_grad_kernel(const float* __restrict__ dy_mat,
                                          float* __restrict__ grad_bias,
                                          int C_out,
                                          int N_col)
    {
        int c = blockIdx.x;
        if (c >= C_out) return;

        const float* row = dy_mat + static_cast<size_t>(c) * N_col;
        float local_sum = 0.0f;
        for (int i = threadIdx.x; i < N_col; i += blockDim.x)
        {
            local_sum += row[i];
        }

        __shared__ float sdata[256];
        sdata[threadIdx.x] = local_sum;
        __syncthreads();

        for (int s = blockDim.x / 2; s > 0; s >>= 1)
        {
            if (threadIdx.x < s)
            {
                sdata[threadIdx.x] += sdata[threadIdx.x + s];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0)
        {
            grad_bias[c] = sdata[0];
        }
    }
}

namespace cnn
{
    Conv2D::Conv2D(unsigned int in_channels,
                   unsigned int out_channels,
                   unsigned int kernel_size,
                   unsigned int stride,
                   unsigned int padding,
                   unsigned int seed)
        : in_channels_(in_channels),
          out_channels_(out_channels),
          kernel_size_(kernel_size),
          stride_(stride),
          padding_(padding),
          weights_(out_channels, in_channels, kernel_size, kernel_size),
          bias_(1, out_channels, 1, 1),
          grad_weights_(out_channels, in_channels, kernel_size, kernel_size),
          grad_bias_(1, out_channels, 1, 1)
    {
        if (in_channels == 0 || out_channels == 0 || kernel_size == 0 || stride == 0)
        {
            throw std::invalid_argument("[Conv2D]: Invalid convolution hyperparameters.");
        }

        unsigned int fan_in = in_channels * kernel_size * kernel_size;
        std::mt19937 rng(seed);
        float stddev = std::sqrt(2.0f / static_cast<float>(fan_in));
        std::normal_distribution<float> dist(0.0f, stddev);

        std::vector<float> h_weights(weights_.totalSize());
        for (float& w : h_weights)
        {
            w = dist(rng);
        }
        weights_.copyFromHost(h_weights.data(), h_weights.size());
        bias_.setZero();
    }

    Conv2D::~Conv2D()
    {
        if (d_col_)
        {
            cudaFree(d_col_);
            d_col_ = nullptr;
        }
        if (d_ymat_)
        {
            cudaFree(d_ymat_);
            d_ymat_ = nullptr;
        }
    }

    void Conv2D::ensureWorkspace(size_t col_elems, size_t ymat_elems)
    {
        if (col_elems > col_capacity_)
        {
            if (d_col_) cudaFree(d_col_);
            CUDA_CHECK(cudaMalloc(&d_col_, col_elems * sizeof(float)));
            col_capacity_ = col_elems;
        }
        if (ymat_elems > ymat_capacity_)
        {
            if (d_ymat_) cudaFree(d_ymat_);
            CUDA_CHECK(cudaMalloc(&d_ymat_, ymat_elems * sizeof(float)));
            ymat_capacity_ = ymat_elems;
        }
    }

    Tensor Conv2D::forward(const Tensor& input)
    {
        if (input.channels() != in_channels_)
        {
            throw std::invalid_argument("[Conv2D]: Input channel count mismatch.");
        }

        unsigned int B = input.batch();
        unsigned int H_in = input.height();
        unsigned int W_in = input.width();

        int H_out_i = (static_cast<int>(H_in) + 2 * static_cast<int>(padding_) - static_cast<int>(kernel_size_)) /
                          static_cast<int>(stride_) +
                      1;
        int W_out_i = (static_cast<int>(W_in) + 2 * static_cast<int>(padding_) - static_cast<int>(kernel_size_)) /
                          static_cast<int>(stride_) +
                      1;
        if (H_out_i <= 0 || W_out_i <= 0)
        {
            throw std::invalid_argument("[Conv2D]: Output spatial dimensions must be > 0.");
        }

        unsigned int H_out = static_cast<unsigned int>(H_out_i);
        unsigned int W_out = static_cast<unsigned int>(W_out_i);

        if (input_cache_.batch() != B || input_cache_.channels() != in_channels_ ||
            input_cache_.height() != H_in || input_cache_.width() != W_in)
        {
            input_cache_ = Tensor(B, in_channels_, H_in, W_in);
        }
        CUDA_CHECK(cudaMemcpy(input_cache_.data(),
                              input.data(),
                              input.totalSize() * sizeof(float),
                              cudaMemcpyDeviceToDevice));

        size_t K_col = static_cast<size_t>(in_channels_) * kernel_size_ * kernel_size_;
        size_t spatial_out = static_cast<size_t>(H_out) * W_out;
        size_t N_col = static_cast<size_t>(B) * spatial_out;
        ensureWorkspace(K_col * N_col, static_cast<size_t>(out_channels_) * N_col);

        int threads = 256;
        size_t im2col_threads = static_cast<size_t>(B) * in_channels_ * spatial_out;
        im2col_batched_kernel<<<static_cast<int>((im2col_threads + threads - 1) / threads), threads>>>(
            input.data(), d_col_,
            static_cast<int>(B), static_cast<int>(in_channels_),
            static_cast<int>(H_in), static_cast<int>(W_in),
            static_cast<int>(kernel_size_), static_cast<int>(stride_), static_cast<int>(padding_),
            static_cast<int>(H_out), static_cast<int>(W_out));
        CUDA_CHECK(cudaGetLastError());

        // Y_mat (C_out x N_col) = W (C_out x K_col) * X_col (K_col x N_col)
        launchTiledGemm(weights_.data(),
                        d_col_,
                        nullptr,
                        d_ymat_,
                        static_cast<int>(out_channels_),
                        static_cast<int>(N_col),
                        static_cast<int>(K_col),
                        false,
                        false,
                        false);

        Tensor output(B, out_channels_, H_out, W_out);
        size_t total_out = output.totalSize();
        ymat_to_nchw_bias_kernel<<<static_cast<int>((total_out + threads - 1) / threads), threads>>>(
            d_ymat_, bias_.data(), output.data(),
            static_cast<int>(B), static_cast<int>(out_channels_), static_cast<int>(spatial_out));
        CUDA_CHECK(cudaGetLastError());

        return output;
    }

    Tensor Conv2D::backward(const Tensor& input_gradient, float lr)
    {
        unsigned int B = input_cache_.batch();
        unsigned int H_in = input_cache_.height();
        unsigned int W_in = input_cache_.width();
        unsigned int H_out = input_gradient.height();
        unsigned int W_out = input_gradient.width();

        size_t K_col = static_cast<size_t>(in_channels_) * kernel_size_ * kernel_size_;
        size_t spatial_out = static_cast<size_t>(H_out) * W_out;
        size_t N_col = static_cast<size_t>(B) * spatial_out;
        ensureWorkspace(K_col * N_col, static_cast<size_t>(out_channels_) * N_col);

        int threads = 256;
        size_t total_out = input_gradient.totalSize();

        // 1. Convert dY (B, C_out, H_out, W_out) -> dY_mat (C_out, B * H_out * W_out)
        nchw_to_ymat_kernel<<<static_cast<int>((total_out + threads - 1) / threads), threads>>>(
            input_gradient.data(), d_ymat_,
            static_cast<int>(B), static_cast<int>(out_channels_), static_cast<int>(spatial_out));
        CUDA_CHECK(cudaGetLastError());

        // 2. Recompute X_col from input_cache_ (saves keeping X_col across forward/backward for multiple layers)
        size_t im2col_threads = static_cast<size_t>(B) * in_channels_ * spatial_out;
        im2col_batched_kernel<<<static_cast<int>((im2col_threads + threads - 1) / threads), threads>>>(
            input_cache_.data(), d_col_,
            static_cast<int>(B), static_cast<int>(in_channels_),
            static_cast<int>(H_in), static_cast<int>(W_in),
            static_cast<int>(kernel_size_), static_cast<int>(stride_), static_cast<int>(padding_),
            static_cast<int>(H_out), static_cast<int>(W_out));
        CUDA_CHECK(cudaGetLastError());

        // 3. dW (C_out x K_col) = dY_mat (C_out x N_col) * X_col^T (N_col x K_col)
        launchTiledGemm(d_ymat_,
                        d_col_,
                        nullptr,
                        grad_weights_.data(),
                        static_cast<int>(out_channels_),
                        static_cast<int>(K_col),
                        static_cast<int>(N_col),
                        false,
                        true,
                        false);

        // 4. db (C_out)
        conv_bias_grad_kernel<<<out_channels_, 256>>>(
            d_ymat_, grad_bias_.data(), static_cast<int>(out_channels_), static_cast<int>(N_col));
        CUDA_CHECK(cudaGetLastError());

        // 5. dX_col (K_col x N_col) = W^T (K_col x C_out) * dY_mat (C_out x N_col)
        launchTiledGemm(weights_.data(),
                        d_ymat_,
                        nullptr,
                        d_col_,
                        static_cast<int>(K_col),
                        static_cast<int>(N_col),
                        static_cast<int>(out_channels_),
                        true,
                        false,
                        false);

        // 6. col2im: dX_col -> grad_input (B, C_in, H_in, W_in)
        Tensor grad_input(B, in_channels_, H_in, W_in); // zero-initialized by constructor
        size_t total_col = K_col * N_col;
        col2im_batched_kernel<<<static_cast<int>((total_col + threads - 1) / threads), threads>>>(
            d_col_, grad_input.data(),
            static_cast<int>(B), static_cast<int>(in_channels_),
            static_cast<int>(H_in), static_cast<int>(W_in),
            static_cast<int>(kernel_size_), static_cast<int>(stride_), static_cast<int>(padding_),
            static_cast<int>(H_out), static_cast<int>(W_out));
        CUDA_CHECK(cudaGetLastError());

        // 7. SGD parameter update
        launchSgdUpdate(weights_.data(), grad_weights_.data(), lr, weights_.totalSize());
        launchSgdUpdate(bias_.data(), grad_bias_.data(), lr, bias_.totalSize());

        return grad_input;
    }
}
