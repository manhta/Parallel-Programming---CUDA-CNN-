#include "Sequential.cuh"
#include "CudaUtils.cuh"
#include <stdexcept>
#include <utility>

namespace cnn
{
    void Sequential::add(LayerPtr layer, const std::string& name)
    {
        if (!layer)
        {
            throw std::invalid_argument("[Sequential]: Cannot add null layer.");
        }
        layers_.push_back(std::move(layer));
        if (name.empty())
        {
            layer_names_.push_back("Layer_" + std::to_string(layers_.size() - 1));
        }
        else
        {
            layer_names_.push_back(name);
        }
    }

    Tensor Sequential::forward(const Tensor& input)
    {
        if (layers_.empty())
        {
            throw std::runtime_error("[Sequential]: Model has no layers.");
        }

        Tensor current = layers_[0]->forward(input);
        for (size_t i = 1; i < layers_.size(); ++i)
        {
            current = layers_[i]->forward(current);
        }
        return current;
    }

    Tensor Sequential::backward(const Tensor& grad_output, float lr)
    {
        if (layers_.empty())
        {
            throw std::runtime_error("[Sequential]: Model has no layers.");
        }

        Tensor grad = layers_.back()->backward(grad_output, lr);
        for (int i = static_cast<int>(layers_.size()) - 2; i >= 0; --i)
        {
            grad = layers_[i]->backward(grad, lr);
        }
        return grad;
    }

    Tensor Sequential::forwardProfiled(const Tensor& input, std::vector<double>& layer_times_ms)
    {
        if (layers_.empty())
        {
            throw std::runtime_error("[Sequential]: Model has no layers.");
        }
        if (layer_times_ms.size() != layers_.size())
        {
            layer_times_ms.assign(layers_.size(), 0.0);
        }

        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        auto run_layer = [&](size_t idx, const Tensor& in) -> Tensor {
            CUDA_CHECK(cudaEventRecord(start));
            Tensor out = layers_[idx]->forward(in);
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            layer_times_ms[idx] += static_cast<double>(ms);
            return out;
        };

        Tensor current = run_layer(0, input);
        for (size_t i = 1; i < layers_.size(); ++i)
        {
            current = run_layer(i, current);
        }

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        return current;
    }

    Tensor Sequential::backwardProfiled(const Tensor& grad_output,
                                        float lr,
                                        std::vector<double>& layer_times_ms)
    {
        if (layers_.empty())
        {
            throw std::runtime_error("[Sequential]: Model has no layers.");
        }
        if (layer_times_ms.size() != layers_.size())
        {
            layer_times_ms.assign(layers_.size(), 0.0);
        }

        cudaEvent_t start, stop;
        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        auto run_layer = [&](size_t idx, const Tensor& grad_in) -> Tensor {
            CUDA_CHECK(cudaEventRecord(start));
            Tensor out = layers_[idx]->backward(grad_in, lr);
            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            layer_times_ms[idx] += static_cast<double>(ms);
            return out;
        };

        size_t last = layers_.size() - 1;
        Tensor grad = run_layer(last, grad_output);
        for (int i = static_cast<int>(last) - 1; i >= 0; --i)
        {
            grad = run_layer(static_cast<size_t>(i), grad);
        }

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
        return grad;
    }
}
