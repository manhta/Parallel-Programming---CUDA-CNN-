#include "DataLoader.cuh"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace cnn
{
    DataLoader::DataLoader(const MNISTDataset& dataset,
                           size_t batch_size,
                           bool shuffle,
                           bool drop_last,
                           unsigned int seed)
        : dataset_(dataset),
          batch_size_(batch_size),
          shuffle_(shuffle),
          drop_last_(drop_last),
          rng_(seed)
    {
        if (batch_size_ == 0)
        {
            throw std::invalid_argument("[DATALOADER]: batch_size must be greater than 0.");
        }

        sample_size_ = static_cast<size_t>(dataset_.height) * static_cast<size_t>(dataset_.width);

        if (dataset_.num_images == 0 || sample_size_ == 0 ||
            dataset_.image.size() != static_cast<size_t>(dataset_.num_images) * sample_size_ ||
            dataset_.labels.size() != static_cast<size_t>(dataset_.num_images))
        {
            throw std::invalid_argument("[DATALOADER]: Invalid or empty MNIST dataset.");
        }
        
        indices_.resize(dataset_.num_images);
        std::iota(indices_.begin(), indices_.end(), 0);

        host_buffer_.resize(batch_size_ * sample_size_);

        reset();
    }

    void DataLoader::reset()
    {
        cursor_ = 0;
        if (shuffle_)
        {
            std::shuffle(indices_.begin(), indices_.end(), rng_);
        }
    }

    bool DataLoader::hasNext() const
    {
        if (drop_last_)
        {
            return cursor_ + batch_size_ <= indices_.size();
        }
        return cursor_ < indices_.size();
    }

    Batch DataLoader::nextBatch()
    {
        if (!hasNext())
        {
            throw std::out_of_range("[DATALOADER]: no more batches available in current epoch.");
        }

        const size_t remaining = indices_.size() - cursor_;
        const size_t cur_bs = std::min(batch_size_, remaining);

        std::vector<uint8_t> batch_labels(cur_bs);

        for (size_t i = 0; i < cur_bs; ++i)
        {
            const size_t idx = indices_[cursor_ + i];
            const float* src = dataset_.image.data() + idx * sample_size_;
            float* dst = host_buffer_.data() + i * sample_size_;
            std::memcpy(dst, src, sample_size_ * sizeof(float));
            batch_labels[i] = dataset_.labels[idx];
        }

        Tensor images(static_cast<unsigned int>(cur_bs), 1, dataset_.height, dataset_.width);
        images.copyFromHost(host_buffer_.data(), cur_bs * sample_size_);

        cursor_ += cur_bs;

        return Batch{std::move(images), std::move(batch_labels)};
    }

    size_t DataLoader::numBatches() const
    {
        if (drop_last_)
        {
            return indices_.size() / batch_size_;
        }
        return (indices_.size() + batch_size_ - 1) / batch_size_;
    }

    size_t DataLoader::batchSize() const
    {
        return batch_size_;
    }

    size_t DataLoader::datasetSize() const
    {
        return indices_.size();
    }
}
