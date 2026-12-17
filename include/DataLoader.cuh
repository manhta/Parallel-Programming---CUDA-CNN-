#ifndef DATALOADER_CUH
#define DATALOADER_CUH

#pragma once

#include "Mnist.cuh"
#include "Tensor.cuh"

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

namespace cnn
{
    struct Batch
    {
        Tensor images;               // Shape: (B, 1, H, W) trên GPU
        std::vector<uint8_t> labels; // Nhãn tương ứng trên CPU (kích thước B)
    };

    class DataLoader
    {
    private:
        const MNISTDataset& dataset_;
        size_t batch_size_;
        bool shuffle_;
        bool drop_last_;
        size_t cursor_ = 0;
        size_t sample_size_ = 0;

        std::vector<size_t> indices_;
        std::vector<float> host_buffer_;
        std::mt19937 rng_;

    public:
        DataLoader(const MNISTDataset& dataset,
                   size_t batch_size,
                   bool shuffle = true,
                   bool drop_last = false,
                   unsigned int seed = std::random_device{}());
        void reset();
        bool hasNext() const;
        Batch nextBatch();

        size_t numBatches() const;
        size_t batchSize() const;
        size_t datasetSize() const;
    };
}

#endif // DATALOADER_CUH
